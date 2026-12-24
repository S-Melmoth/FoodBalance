"""Run the conversation loop and publish a completed turn atomically."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from .drafts import Draft, format_pending_summary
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
MAX_TOOL_RESULT_CHARS = 6000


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
    summarize_through: int | None = None


def _summarize_history(summary: str, messages: list[dict]) -> str | None:
    transcript = "\n".join(
        f"{'Пользователь' if msg['role'] == 'user' else 'Ассистент'}: {msg['content']}" for msg in messages
    )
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
    """Keep the latest HISTORY_LIMIT messages verbatim and fold older ones into a summary."""
    summary, through_rowid = get_chat_summary(user_id, session_id=session_id, db_path=db_path)
    unsummarized = get_unsummarized_chat_messages(
        user_id, session_id=session_id, after_rowid=through_rowid, db_path=db_path
    )
    if not summarize:
        # A local workout only needs the last message ID to detect concurrent edits.
        return ChatHistory(summary, unsummarized[-1:])
    window = HISTORY_LIMIT + SUMMARY_BATCH_SIZE
    if len(unsummarized) <= window:
        return ChatHistory(summary, unsummarized)

    older = unsummarized[:-HISTORY_LIMIT]
    updated = _summarize_history(summary, older)
    if updated is None:
        # Keep the old summary and retry on the next conversational turn.
        return ChatHistory(summary, unsummarized[-window:])
    return ChatHistory(updated, unsummarized[-HISTORY_LIMIT:], older[-1]["rowid"])


def _build_messages(history: list[dict], text: str, ctx: ToolContext) -> tuple[list[dict], str]:
    """The model needs the attachment details. The transcript keeps just a short label."""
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
        prompt += "\n\nТекущий неподтверждённый черновик: " + format_pending_summary(pending)
    return prompt


def _call_tool(call: dict, ctx: ToolContext, pending: Draft | None) -> tuple[ToolCall, Draft | None]:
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


def _draft_reply(draft: Draft) -> str:
    data = draft["payload"]
    if draft["kind"] == "meal" and data["mass_g"] is None:
        return f"Уточни массу в граммах для записи «{data['product']}»."
    return f"{format_pending_summary(draft)}. Подтвердить сохранение?"


def _run_agent(
    messages: list[dict],
    respond: Callable[[list[dict]], object],
    ctx: ToolContext,
    pending: Draft | None,
    trace: list[ToolCall],
    events: list[str],
) -> tuple[str, Draft | None]:
    seen = set()
    for _ in range(MAX_STEPS):
        step = respond(messages)
        if not isinstance(step, dict):
            raise RuntimeError("Агент вернул некорректный ответ.")
        calls = step.get("tool_calls") or []
        if not isinstance(calls, list):
            raise RuntimeError("Агент вернул некорректные вызовы инструментов.")
        content = str(step.get("content") or "").strip()
        if not calls:
            return content, pending

        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for index, call in enumerate(calls):
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                raise RuntimeError("Агент вернул некорректный вызов инструмента.")
            if not call.get("id"):
                call["id"] = f"call_{len(trace)}"
            name = call["name"]
            signature = (name, json.dumps(call.get("arguments"), ensure_ascii=False, sort_keys=True))
            if signature in seen:
                events.append("duplicate_tool_call_stopped")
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
            if draft:
                reply = _draft_reply(draft)
                if index + 1 < len(calls):
                    reply += " Подготовлен один черновик. Остальные действия запроси отдельно."
                return reply, draft
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["id"],
                    "name": name,
                    "content": _compact_json(item["result"]),
                }
            )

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
        previous_id = history.messages[-1]["message_id"] if history.messages else None
        if last_dialog_message_id(db, ctx.user_id, session_id) != previous_id:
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
    """Run one conversational turn with native tool calling and optional pending draft."""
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
    workout = parse_workout(user_text) if image_path is None else None
    history = _prepare_history(uid, session_id, db_path, summarize=workout is None)
    pending_action = get_pending_action(uid, session_id=session_id, db_path=db_path)
    tool_trace: list[ToolCall] = []

    if workout:
        saved_user_text = user_text
        call = {"id": "local_workout", "name": "draft_workout", "arguments": workout}
        item, draft = _call_tool(call, ctx, pending_action)
        tool_trace.append(item)
        if draft:
            reply = _draft_reply(draft)
        else:
            draft = pending_action
            reply = item["result"]["error"]
    else:
        messages, saved_user_text = _build_messages(history.messages, user_text, ctx)
        system_prompt = _system_prompt(history.summary, pending_action)

        def model_step(messages: list[dict]) -> dict:
            return request_agent_step(messages, AGENT_TOOLS, system_instruction=system_prompt)

        reply, draft = _run_agent(messages, respond or model_step, ctx, pending_action, tool_trace, guard_events)
        if not reply:
            reply = _draft_reply(draft) if draft else "Уточни запрос."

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
