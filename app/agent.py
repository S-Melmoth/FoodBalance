"""Run the conversation loop and publish a completed turn atomically."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import NotRequired, TypedDict

from .drafts import Draft, draft_reply, format_pending_summary
from .gemma import request_agent_step, request_json
from .guardrails import GuardResult, check_input, check_output
from .history import (
    DB_PATH,
    append_chat_message,
    get_chat_summary,
    get_pending_action,
    get_unsummarized_chat_messages,
    last_dialog_message_id,
    save_chat_summary,
    set_pending_action,
    transaction,
)
from .prompts import AGENT_SYSTEM_PROMPT, AGENT_TOOLS, SUMMARY_PROMPT, SUMMARY_SCHEMA
from .tools import ToolContext, execute_tool
from .workouts import parse_workout

MAX_STEPS = 5
HISTORY_LIMIT = 100
SUMMARY_BATCH_SIZE = 20
LONG_CHAT_KEEP_MESSAGES = 20
SUMMARY_MAX_CHARS = 24_000
RECENT_TAIL_CHARS = 12_000
MAX_SUMMARY_INPUT_CHARS = 32_000
MAX_TOOL_RESULT_CHARS = 6000


class ToolRequest(TypedDict):
    id: str
    name: str
    arguments: NotRequired[object]
    error: NotRequired[str]


class ToolCall(TypedDict):
    id: str
    tool: str
    args: dict
    result: dict
    ok: bool


class ChatResult(TypedDict):
    reply: str
    status: str
    tool_calls: list[ToolCall]
    pending_action: Draft | None
    guard_events: list[str]


def _compact_json(value: object, *, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= limit:
        return text
    # Preserve totals and targets even when the itemized diary is very long.
    if isinstance(value, dict) and "today" in value:
        today = value["today"]
        summary = {k: v for k, v in today.items() if k not in {"entries", "workouts"}}
        summary["omitted"] = {k: len(today[k]) for k in ("entries", "workouts")}
        return json.dumps({**value, "today": summary}, ensure_ascii=False, separators=(",", ":"))
    return json.dumps({"truncated": True, "preview": text[:limit]}, ensure_ascii=False)


@dataclass(frozen=True)
class ChatHistory:
    summary: str
    messages: list[dict]
    last_id: str | None
    summarize_through: int | None = None


def _recent_keep_count(messages: list[dict], max_count: int, max_chars: int) -> int:
    """Keep as many recent messages as fit within both message and character budgets."""
    total = 0
    keep = 0
    for msg in reversed(messages):
        if keep >= max_count:
            break
        size = len(msg["content"])
        if keep > 0 and total + size > max_chars:
            break
        total += size
        keep += 1
    return keep


def _summarize_history(summary: str, messages: list[dict]) -> str | None:
    transcript = "\n".join(
        f"{'Пользователь' if msg['role'] == 'user' else 'Ассистент'}: {msg['content']}" for msg in messages
    )
    if len(transcript) > MAX_SUMMARY_INPUT_CHARS:
        transcript = transcript[-MAX_SUMMARY_INPUT_CHARS:]
    prompt = SUMMARY_PROMPT
    if summary:
        prompt += "\n\nПредыдущая сводка:\n" + summary
    prompt += "\n\nСледующая часть диалога:\n" + transcript
    try:
        result = request_json(
            prompt,
            operation="chat_summary",
            response_schema=SUMMARY_SCHEMA,
            max_tokens=800,
        )
    except (RuntimeError, ValueError, OSError):
        return None

    text = result.get("summary") if isinstance(result, dict) else None
    if not isinstance(text, str) or not text.strip():
        return None
    return text.strip()[:2000]


def _prepare_history(user_id: str, session_id: str, db_path: str | Path, *, summarize: bool = True) -> ChatHistory:
    """Summarize older messages in batches by count or total character budget."""
    if not summarize:
        return ChatHistory("", [], last_dialog_message_id(db_path, user_id, session_id))
    summary, through_rowid = get_chat_summary(user_id, session_id=session_id, db_path=db_path)
    unsummarized = get_unsummarized_chat_messages(
        user_id, session_id=session_id, after_rowid=through_rowid, db_path=db_path
    )
    last_id = unsummarized[-1]["message_id"] if unsummarized else None
    window = HISTORY_LIMIT + SUMMARY_BATCH_SIZE
    total_chars = sum(len(msg["content"]) for msg in unsummarized)
    if len(unsummarized) <= window and total_chars <= SUMMARY_MAX_CHARS:
        return ChatHistory(summary, unsummarized, last_id)

    keep_limit = HISTORY_LIMIT if len(unsummarized) > window else LONG_CHAT_KEEP_MESSAGES
    keep = _recent_keep_count(unsummarized, keep_limit, RECENT_TAIL_CHARS)
    if len(unsummarized) <= keep:
        return ChatHistory(summary, unsummarized, last_id)
    older = unsummarized[:-keep]
    updated = _summarize_history(summary, older)
    if updated is None:
        # Keep the old summary and a bounded tail, then retry on the next conversational turn.
        fallback_keep = _recent_keep_count(unsummarized, window, SUMMARY_MAX_CHARS)
        return ChatHistory(summary, unsummarized[-fallback_keep:], last_id)
    return ChatHistory(updated, unsummarized[-keep:], last_id, older[-1]["rowid"])


def _build_messages(history: list[dict], text: str, ctx: ToolContext) -> tuple[list[dict], str]:
    """Keep image paths out of the transcript."""
    messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in history
        if msg["role"] in ("user", "assistant")
    ]
    user_line = text or "(без текста)"
    saved_text = text
    if ctx.image_path is not None:
        kind = "этикетки" if ctx.image_kind == "label" else "блюда"
        mass = f", известная масса: {ctx.grams:g} г" if ctx.grams is not None else ""
        user_line += f"\n[К сообщению приложено фото {kind}{mass}]"
        saved_text = f"[Фото {kind}] {text}".strip()
    messages.append({"role": "user", "content": user_line})
    return messages, saved_text


def _system_prompt(summary: str, pending: Draft | None) -> str:
    prompt = AGENT_SYSTEM_PROMPT
    if summary:
        prompt += "\n\nКраткая сводка более ранних сообщений диалога:\n" + summary
    if pending is not None:
        title = "Черновик этикетки" if pending.get("is_label") else "Текущий черновик"
        prompt += f"\n\n{title}: " + format_pending_summary(pending)
    return prompt


def _call_tool(call: ToolRequest, ctx: ToolContext, pending: Draft | None) -> tuple[ToolCall, Draft | None]:
    name = call["name"]
    args = call.get("arguments")
    try:
        if call.get("error"):
            raise ValueError(call["error"])
        if not isinstance(args, dict):
            raise TypeError("Аргументы инструмента должны быть JSON-объектом.")
        result, draft = execute_tool(name, args, ctx, pending)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
        result, draft = {"error": str(error)}, None
    trace: ToolCall = {
        "id": call["id"],
        "tool": name,
        "args": args if isinstance(args, dict) else {},
        "result": result,
        "ok": "error" not in result,
    }
    return trace, draft


def _direct_call(text: str, pending: Draft | None, ctx: ToolContext) -> ToolRequest | None:
    text = text.strip()
    if ctx.image_path is not None:
        if ctx.image_kind in ("label", "photo") and not text:
            return {"id": ctx.image_kind, "name": "preview_meal", "arguments": {"kind": ctx.image_kind}}
        return None
    if pending and pending.get("is_label"):
        field, separator, value = text.partition(":")
        key = {"название": "product", "на 100 г": "values"}.get(field.strip().lower())
        if separator and key:
            return {"id": "local_label", "name": "correct_label", "arguments": {key: value.strip()}}
    if pending and pending["kind"] == "meal":
        mass = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(г|гр|грамм(?:а|ов)?|кг)\.?", text.lower())
        if mass:
            grams = float(mass[1].replace(",", "."))
            if mass[2] == "кг":
                grams *= 1000
            return {"id": "local_mass", "name": "update_meal_mass", "arguments": {"grams": grams}}
    if pending and pending["kind"] == "workout":
        duration = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(?:мин|минут[аыу]?)\.?", text.lower())
        if duration:
            minutes = float(duration[1].replace(",", "."))
            return {
                "id": "local_duration",
                "name": "update_workout_duration",
                "arguments": {"duration_min": minutes},
            }
    workout = parse_workout(text)
    if workout:
        return {"id": "local_workout", "name": "draft_workout", "arguments": workout}
    return None


def _draft_batch(drafts: list[Draft], errors: list[str]) -> tuple[str, Draft]:
    first, *queue = drafts
    reply = draft_reply(first)
    if queue:
        first = first.copy()
        first["queue"] = queue
        reply += " Далее: " + "; ".join(format_pending_summary(d) for d in queue) + "."
    if errors:
        reply += " " + " ".join(errors)
    return reply, first


def _parse_step(step: object, offset: int) -> tuple[str, list[ToolRequest]]:
    if not isinstance(step, dict):
        raise RuntimeError("Агент вернул некорректный ответ.")
    calls = step.get("tool_calls") or []
    if not isinstance(calls, list):
        raise RuntimeError("Агент вернул некорректные вызовы инструментов.")
    for index, call in enumerate(calls, offset):
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            raise RuntimeError("Агент вернул некорректный вызов инструмента.")
        if not call.get("id"):
            call["id"] = f"call_{index}"
    return str(step.get("content") or "").strip(), calls


def _tool_message(item: ToolCall) -> dict:
    return {
        "role": "tool",
        "tool_call_id": item["id"],
        "name": item["tool"],
        "content": _compact_json(item["result"]),
    }


def _finish_with_read(
    follow_up: Callable[[list[dict]], object],
    messages: list[dict],
    pending_items: list[ToolCall],
    reply: str,
    offset: int,
) -> str:
    # Keep protocol order by attaching tool responses for the created/updated drafts too.
    for item in pending_items:
        messages.append(_tool_message(item))
    try:
        answer, _ = _parse_step(follow_up(messages), offset)
    except (RuntimeError, ValueError, OSError):
        # Never discard a valid draft because the optional follow-up text call failed.
        return reply
    return f"{answer}\n\n{reply}" if answer else reply


def _run_agent(
    messages: list[dict],
    respond: Callable[[list[dict]], object],
    ctx: ToolContext,
    pending: Draft | None,
    trace: list[ToolCall],
    events: list[str],
    *,
    follow_up: Callable[[list[dict]], object] | None = None,
) -> tuple[str, Draft | None]:
    reply_without_tools = follow_up or respond
    seen = set()
    has_read_ok = False
    for _ in range(MAX_STEPS):
        content, calls = _parse_step(respond(messages), len(trace))
        if not calls:
            return content, pending

        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        drafts: list[Draft] = []
        draft_items: list[ToolCall] = []
        revised_items: list[ToolCall] = []
        revised_pending = False
        errors = []
        menu_failed = False
        for call in calls:
            name = call["name"]
            signature = (name, json.dumps(call.get("arguments"), ensure_ascii=False, sort_keys=True))
            if signature in seen:
                events.append("duplicate_tool_call_stopped")
                if drafts or revised_pending:
                    continue
                if pending:
                    return "Проверь черновик и подтверди или отмени сохранение.", pending
                return "Повторный вызов остановлен. Уточни запрос.", pending
            seen.add(signature)
            item, draft = _call_tool(call, ctx, pending)
            trace.append(item)
            if item["result"].get("code") == "pending_draft":
                return (
                    f"Сейчас можно подтвердить только один черновик. {format_pending_summary(pending)}. "
                    "Подтверди или отмени его, затем отправь следующий запрос."
                ), pending
            if draft and pending:
                pending = draft
                revised_pending = True
                revised_items.append(item)
                continue
            if draft:
                drafts.append(draft)
                drafts.extend(draft.get("queue", []))
                draft_items.append(item)
                continue
            if not item["ok"]:
                errors.append(item["result"]["error"])
                if name == "draft_week_plan":
                    menu_failed = True
            else:
                has_read_ok = True
            messages.append(_tool_message(item))

        if revised_pending:
            reply = draft_reply(pending)
            if errors:
                reply += " " + " ".join(errors)
            if has_read_ok:
                reply = _finish_with_read(reply_without_tools, messages, revised_items, reply, len(trace))
            return reply, pending
        if drafts:
            batch_reply, first = _draft_batch(drafts, errors)
            if has_read_ok:
                batch_reply = _finish_with_read(reply_without_tools, messages, draft_items, batch_reply, len(trace))
            return batch_reply, first
        if menu_failed:
            return "Черновик меню не создан. " + " ".join(errors), pending

    events.append("max_steps_reached")
    return "Достигнут лимит шагов. Проверь черновик или уточни запрос.", pending


def _save_turn(
    ctx: ToolContext,
    session_id: str,
    user_text: str,
    previous: Draft | None,
    history: ChatHistory,
    result: ChatResult,
) -> None:
    with transaction(ctx.db_path) as db:
        current = get_pending_action(ctx.user_id, session_id=session_id, db_path=db)
        if current != previous:
            raise ValueError("Черновик изменился во время запроса. Проверь текущий черновик.")
        if last_dialog_message_id(db, ctx.user_id, session_id) != history.last_id:
            raise ValueError("История чата изменилась во время запроса. Повтори сообщение.")
        if history.summarize_through is not None:
            save_chat_summary(
                ctx.user_id, history.summary, history.summarize_through, session_id=session_id, db_path=db
            )
        if result["pending_action"] != previous:
            set_pending_action(ctx.user_id, result["pending_action"], session_id=session_id, db_path=db)
        append_chat_message(ctx.user_id, "user", user_text, session_id=session_id, db_path=db)
        tools = [item["tool"] for item in result["tool_calls"]]
        append_chat_message(
            ctx.user_id,
            "assistant",
            result["reply"],
            session_id=session_id,
            db_path=db,
            meta={"status": result["status"], "tool_calls": tools} if tools else None,
        )


def _blocked_turn(
    ctx: ToolContext, session_id: str, checked_in: GuardResult, guard_events: list[str]
) -> ChatResult:
    uid, db_path = ctx.user_id, ctx.db_path
    guard_events.append(f"input_blocked:{checked_in.reason}")
    with transaction(db_path) as db:
        if checked_in.reason != "input_too_long":
            append_chat_message(uid, "user", "[Сообщение заблокировано]", session_id=session_id, db_path=db)
        append_chat_message(uid, "assistant", checked_in.text, session_id=session_id, db_path=db)
    return {
        "reply": checked_in.text,
        "status": "blocked",
        "tool_calls": [],
        "pending_action": get_pending_action(uid, session_id=session_id, db_path=db_path),
        "guard_events": guard_events,
    }


def chat_turn(
    user_id: int | str,
    message: str,
    *,
    session_id: str = "default",
    image_path: str | Path | None = None,
    image_kind: str | None = None,
    grams: float | None = None,
    db_path: str | Path = DB_PATH,
    respond: Callable[[list[dict]], object] | None = None,
) -> ChatResult:
    uid = str(user_id)
    guard_events: list[str] = []
    if image_kind is not None and image_kind not in {"photo", "label"}:
        raise ValueError("image_kind должен быть 'photo' или 'label'.")

    raw_text = message or ""
    if not raw_text.strip() and image_path is None:
        raise ValueError("Напиши сообщение или приложи фото.")

    checked_in = check_input(raw_text)
    if checked_in.redacted_types:
        guard_events.append("pii_masked:" + ",".join(sorted(set(checked_in.redacted_types))))

    ctx = ToolContext(uid, db_path, image_path, image_kind, grams)
    if not checked_in.allowed:
        return _blocked_turn(ctx, session_id, checked_in, guard_events)

    user_text = checked_in.text
    pending_action = get_pending_action(uid, session_id=session_id, db_path=db_path)
    call = _direct_call(user_text, pending_action, ctx)
    history = _prepare_history(uid, session_id, db_path, summarize=call is None)
    messages, saved_user_text = _build_messages(history.messages, user_text, ctx)
    tool_trace: list[ToolCall] = []
    if call:
        item, draft = _call_tool(call, ctx, pending_action)
        tool_trace.append(item)
        reply = draft_reply(draft) if draft else item["result"]["error"]
        if draft is None:
            draft = pending_action
    else:
        follow_up = None
        if respond is None:
            prompt = _system_prompt(history.summary, pending_action)
            respond = partial(request_agent_step, tools=AGENT_TOOLS, system_instruction=prompt)
            follow_up = partial(
                request_agent_step, tools=AGENT_TOOLS, system_instruction=prompt, allow_tools=False
            )
        reply, draft = _run_agent(
            messages, respond, ctx, pending_action, tool_trace, guard_events, follow_up=follow_up
        )
        if not reply:
            reply = draft_reply(draft) if draft else "Уточни запрос."

    checked_out = check_output(reply)
    if not checked_out.allowed:
        guard_events.append(f"output_blocked:{checked_out.reason}")
    elif checked_out.redacted_types:
        guard_events.append("output_masked:" + ",".join(sorted(set(checked_out.redacted_types))))

    result: ChatResult = {
        "reply": checked_out.text,
        "status": "reply",
        "tool_calls": tool_trace,
        "pending_action": draft,
        "guard_events": guard_events,
    }
    _save_turn(ctx, session_id, saved_user_text, pending_action, history, result)
    return result
