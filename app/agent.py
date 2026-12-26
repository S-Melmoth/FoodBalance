"""Run the conversation loop and publish a completed turn atomically."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import NotRequired, TypedDict

from .display import format_remaining
from .drafts import Draft, draft_reply, format_pending_summary
from .gemma import ModelResponseError, ProviderError, request_agent_step, request_json
from .guardrails import GuardResult, check_input, check_output
from .history import (
    DB_PATH,
    OnSaved,
    append_chat_message,
    get_chat_summary,
    get_profile,
    get_pending_action,
    get_unsummarized_chat_messages,
    last_dialog_message_id,
    parse_entry_date,
    save_chat_summary,
    set_pending_action,
    transaction,
)
from .prompts import AGENT_SYSTEM_PROMPT, AGENT_TOOLS, SUMMARY_PROMPT, SUMMARY_SCHEMA
from .portions import estimate, weight_arguments
from .tools import DuplicatePositionError, ToolContext, execute_tool
from .telemetry import trace_agent_turn, traced_tool_call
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


def _system_prompt(summary: str, pending: Draft | None, profile: object | None = None) -> str:
    prompt = AGENT_SYSTEM_PROMPT + "\nСегодня " + parse_entry_date(None)
    prompt += (
        "\n\nИстория чата содержит просьбы, отменённые черновики и возможные ошибки ответов. "
        "Для текущих значений дневника и профиля всегда вызывай get_user_state в этом ходе. "
        "При расхождении с историей используй только данные инструмента."
    )
    if profile is not None:
        prompt += "\n\nАнкета текущего пользователя (актуальные данные):\n" + _compact_json(asdict(profile))
        prompt += "\nУчитывай эти ограничения и предпочтения в рекомендациях. Не проси повторно данные, которые уже есть в анкете."
    if summary:
        prompt += "\n\nКраткая сводка более ранних сообщений диалога:\n" + summary
    if pending is not None:
        title = "Черновик этикетки" if pending.get("is_label") else "Текущий черновик"
        prompt += f"\n\n{title}: " + format_pending_summary(pending)
        if pending["kind"] == "meal" and not pending.get("is_label"):
            prompt += "\nСостав и предыдущие уточнения (данные): " + _compact_json({
                "ingredients": [item["name"] for item in pending.get("ingredients", [])],
                "revisions": pending.get("revisions", [])[-3:],
                "queue": [format_pending_summary(d) for d in pending.get("queue", [])],
            })
            prompt += (
                "\nЕсли пользователь уточняет название, состав или дополняет этот приём пищи, "
                "вызови revise_meal один раз с полным текстом уточнения. "
                "Считай новое описание блюда поправкой к этому черновику."
            )
    else:
        prompt += "\n\nАктивного черновика нет. Упоминания черновиков в истории относятся к прошлым ходам."
    return prompt


def _revision_error(error: Exception) -> str:
    if isinstance(error, DuplicatePositionError):
        return str(error)
    if isinstance(error, ProviderError):
        status = error.status_code
        logging.warning("Meal revision failed: provider status=%s retryable=%s", status, error.retryable)
        if status == 429:
            return "Сервис модели ограничил число запросов. Попробуй чуть позже."
        if status:
            return f"Сервис модели вернул ошибку HTTP {status}. Попробуй ещё раз."
        if error.retryable:
            return "Сервис модели временно недоступен. Попробуй чуть позже."
    if isinstance(error, ModelResponseError):
        logging.warning("Meal revision failed: invalid model response")
        return "Модель вернула неполные или некорректные данные. Попробуй ещё раз."
    return "Проверь состав или попробуй ещё раз."


def _call_tool(call: ToolRequest, ctx: ToolContext, pending: Draft | None) -> tuple[ToolCall, Draft | None]:
    name = call["name"]
    args = call.get("arguments")
    try:
        if call.get("error"):
            raise ValueError(call["error"])
        if not isinstance(args, dict):
            raise TypeError("Аргументы инструмента должны быть JSON-объектом.")
        result, draft = traced_tool_call(name, args, lambda: execute_tool(name, args, ctx, pending))
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
        result, draft = {"error": str(error)}, None
        if name == "revise_meal":
            result["error"] = "Не удалось пересчитать блюдо. " + _revision_error(error)
    trace: ToolCall = {
        "id": call["id"],
        "tool": name,
        "args": args if isinstance(args, dict) else {},
        "result": result,
        "ok": "error" not in result,
    }
    return trace, draft


def _balance_fields(text: str) -> tuple[str, ...] | None:
    """Only route standalone balance questions. Leave mixed requests to the agent."""
    words = text.lower().strip(" ?!.,")
    if not re.search(r"\b(?:осталось|остались|остаток|баланс)\b", words):
        return None
    fields = {
        "калорий": "calories_kcal", "калории": "calories_kcal", "ккал": "calories_kcal",
        "белка": "protein_g", "белков": "protein_g", "белки": "protein_g",
        "жира": "fat_g", "жиров": "fat_g", "жиры": "fat_g",
        "углеводов": "carbs_g", "углеводы": "carbs_g",
    }
    tokens = re.split(r"[\s,]+", words)
    allowed = {"сколько", "у", "меня", "мне", "мой", "на", "до", "сегодня", "день", "цели",
               "ещё", "еще", "и", "осталось", "остались", "остаток", "баланс", "кбжу", "бжу", "по"}
    if any(word not in allowed and word not in fields for word in tokens):
        return None
    requested = tuple(fields[word] for word in tokens if word in fields)
    if requested or {"сколько", "остаток", "кбжу", "бжу"}.intersection(tokens):
        return requested
    return None


def _meal_description(text: str) -> str | None:
    """Recognize a reported meal, leaving questions and mixed requests to the dialog agent."""
    match = re.fullmatch(
        r"(?:на (?:завтрак|обед|ужин|перекус) (?:был[аио]?|(?:я )?съел[а]?|(?:я )?ел[а]?)"
        r"|(?:я )?(?:съел[а]?|ел[а]?|выпил[а]?))\s+([^?\n]+)",
        text, re.IGNORECASE,
    )
    if not match or re.search(
        r"\b(?:вчера|позавчера|завтра|сколько|подскажи|добавь|удали|измени|запиши|тренировк\w*|"
        r"бегал[а]?|плавал[а]?|бег|минут\w*)\b", text, re.IGNORECASE,
    ):
        return None
    return match[1].strip()


def _preference_request(text: str) -> dict[str, str] | None:
    """Parse clear profile statements, keeping dislikes separate from restrictions."""
    text = re.sub(r"^кстати[,:]?\s+", "", text.strip(), flags=re.I).rstrip(".!")
    clauses = re.split(r"(?:\s*[,;]\s*|\s+и\s+)(?=(?:я |мне |у меня )?(?:не люблю|нельзя|аллергия|люблю))",
                       text, flags=re.I)
    preferences = []
    exclusions = []
    for clause in clauses:
        match = re.fullmatch(
            r"(?:я |мне |у меня )?(нельзя(?: есть)?|аллергия на|не люблю|люблю) ([а-яёa-z][а-яёa-z ,\-]*)",
            clause, re.I,
        )
        if not match or re.search(r"\b(?:сегодня|завтра|меню|запиши|добавь|составь|удали|временно)\b", clause, re.I):
            return None
        condition, food = match.groups()
        if condition.lower() in ("люблю", "не люблю"):
            preferences.append(f"{condition.lower()} {food.strip()}")
        else:
            exclusions.append(food.strip())
    return {"add_preferences": ", ".join(preferences), "add_exclusions": ", ".join(exclusions)}


def week_menu_request(text: str) -> ToolRequest | None:
    """Use the same planner for the menu button and explicit weekly menu requests."""
    normalized = " ".join(text.lower().split()).rstrip("?.!")
    match = re.fullmatch(
        r"(?:(?:можешь|можете|можно) )?(?:состав(?:ь|ить)|сдела(?:й|ть)|подбери|подобрать|"
        r"сгенерируй|планируй) (?:мне )?(?:меню|меня|рацион|план питания) на (?:неделю|7 дней)"
        r"(?:[, ]+(?:дополнительно )?(?:исключи|без) ([а-яёa-z ,\-]+)"
        r"|,? учти,? что я (не люблю [а-яёa-z \-]+))?",
        normalized,
    )
    if not match:
        return None
    args = {"food_exclusions": match[1].strip()} if match[1] else {}
    if match[2]:
        args["add_preferences"] = match[2]
    return {"id": "menu", "name": "draft_week_plan", "arguments": args}


def _replacement_description(text: str) -> str | None:
    """Extract a fully corrected dish name from an explicit replacement statement."""
    text = " ".join(text.strip().split()).rstrip(".!?")
    patterns = (
        r"^(?:это )?не .+?,?\s+а\s+(.+)$",
        r"^.+?\s+а это\s+(.+)$",
        r"^(?:(?:нет|неверно),?\s*)?(?:это|на самом деле(?: это)?)\s+(.+)$",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, text, re.IGNORECASE)
        if match:
            return match[1].strip()
    return None


def revise_meal_request(text: str, *, call_id: str = "correction") -> ToolRequest:
    """Build the shared tool call used when a user corrects a pending meal draft."""
    replacement = _replacement_description(text)
    arguments: dict[str, object] = {"description": replacement or text.strip()}
    if replacement:
        arguments["replace"] = True
    return {"id": call_id, "name": "revise_meal", "arguments": arguments}


def pending_action_from_text(text: str) -> str | None:
    """Return the shared confirm/cancel action for an explicit draft response."""
    normalized = text.lower().rstrip(".!")
    if normalized in {
        "да, сохраняй", "да сохраняй", "сохрани", "сохраняй", "запиши", "да, запиши",
        "всё верно", "все верно", "да", "подтверждаю", "/confirm",
    }:
        return "save"
    if normalized in {"не сохраняй", "отмени запись", "нет", "отмена", "отмени", "/cancel"}:
        return "cancel"
    return None


def _direct_call(text: str, pending: Draft | None, ctx: ToolContext) -> ToolRequest | None:
    text = text.strip()
    if ctx.image_path is not None:
        if ctx.image_kind == "label" and pending and pending.get("is_label"):
            return {"id": "label", "name": "refresh_label", "arguments": {}}
        if ctx.image_kind in ("label", "photo") and not text:
            return {"id": ctx.image_kind, "name": "preview_meal", "arguments": {"kind": ctx.image_kind}}
        return None
    measurement = re.fullmatch(
        r"(?:запиши|зафиксируй) (?:мой )?вес\s*[:—-]?\s*(\d+(?:[.,]\d+)?)\s*(?:кг)?[.!]?", text, re.I,
    )
    if measurement:
        return {"id": "weight", "name": "log_weight",
                "arguments": {"weight_kg": float(measurement[1].replace(",", "."))}}
    fields = _balance_fields(text)
    if fields is not None:
        return {"id": "local_balance", "name": "get_user_state", "arguments": {"fields": fields}}
    preferences = _preference_request(text)
    if preferences:
        return {"id": "local_preferences", "name": "update_food_preferences", "arguments": preferences}
    menu = week_menu_request(text)
    if menu:
        return menu
    description = _meal_description(text)
    if description and pending and pending["kind"] == "meal" and not pending.get("is_label"):
        return {"id": "extra", "name": "revise_meal", "arguments": {"description": text}}
    if description:
        return {"id": "reported_meal", "name": "preview_meal", "arguments": {"description": description}}
    if pending and pending.get("is_label"):
        field, separator, value = text.partition(":")
        key = {"название": "product", "на 100 г": "values"}.get(field.strip().lower())
        if separator and key:
            return {"id": "local_label", "name": "correct_label", "arguments": {key: value.strip()}}
    if pending and pending["kind"] == "meal":
        weight = weight_arguments(text, pending["payload"]["product"] or "")
        if weight:
            return {"id": "local_mass", "name": "update_meal_mass", "arguments": weight}
        if not pending.get("is_label") and _replacement_description(text):
            return revise_meal_request(text, call_id="replacement")
        if not pending.get("is_label"):
            if "?" not in text and re.match(
                r"^(?:(?:и )?без|(?:там |и )?ещ[её]|добавь|убери|замени|вместо|на самом деле|вообще это|это|там был[аио]?)\s+",
                text, re.IGNORECASE,
            ) and not re.search(r"\b(?:тренировк\w*|дневник\w*|профил\w*|меню|вчера)\b", text, re.I):
                return revise_meal_request(text)
    if not pending and estimate(text):
        return {"id": "household", "name": "preview_meal", "arguments": {"description": text}}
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
    if re.search(r"\b(?:сохранил|записал|удалил|обновил|изменил|добавил)а?\b", answer, re.I):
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
    user_text = messages[-1]["content"]
    seen = set()
    has_read_ok = False
    for _ in range(MAX_STEPS):
        content, calls = _parse_step(respond(messages), len(trace))
        if not calls:
            if re.search(
                r"\b(?:подтвердить|подтверди|запомнил[а]?|сохранил[а]?|записал[а]?|обновил[а]?|"
                r"изменил[а]?|измен[её]н[ао]?|исправил[а]?|исправлен[ао]?|удалил[а]?|удален[ао]?|"
                r"создал[а]? черновик|пересчитал[а]?|заменил[а]?|добавил[а]?|убрал[а]?)\b", content, re.I,
            ):
                if "action_retry" not in events and not trace:
                    events.append("action_retry")
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": (
                        "Приложение не получило вызов инструмента. Проверь исходное сообщение. "
                        "Если данных хватает, вызови нужный инструмент. Иначе задай уточняющий вопрос."
                    )})
                    continue
                events.append("unverified_action")
                if pending:
                    return "Изменения пока не применены. Уточни, что поменять в черновике.", pending
                return "Не удалось создать черновик. Уточни, что нужно записать или изменить.", None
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
            if (
                name == "preview_meal" and pending and pending["kind"] == "meal"
                and not pending.get("is_label") and ctx.image_path is None
                and isinstance(call.get("arguments"), dict)
                and call["arguments"].get("kind", "text") == "text"
                and not call.get("error")
            ):
                # A model can interpret a correction as a new text description.
                # Pass the user's full wording, including quantities and substitutions.
                name = "revise_meal"
                call.update(name=name, arguments={"description": user_text})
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
            reply, pending = _draft_batch([pending, *pending.get("queue", [])], [])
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
    on_saved: OnSaved | None,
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
        if on_saved:
            on_saved(db, result["reply"])


def _blocked_turn(
    ctx: ToolContext, session_id: str, checked_in: GuardResult, guard_events: list[str],
    on_saved: OnSaved | None,
) -> ChatResult:
    uid, db_path = ctx.user_id, ctx.db_path
    guard_events.append(f"input_blocked:{checked_in.reason}")
    with transaction(db_path) as db:
        if checked_in.reason != "input_too_long":
            append_chat_message(uid, "user", "[Сообщение заблокировано]", session_id=session_id, db_path=db)
        append_chat_message(uid, "assistant", checked_in.text, session_id=session_id, db_path=db)
        if on_saved:
            on_saved(db, checked_in.text)
    return {
        "reply": checked_in.text,
        "status": "blocked",
        "tool_calls": [],
        "pending_action": get_pending_action(uid, session_id=session_id, db_path=db_path),
        "guard_events": guard_events,
    }


@trace_agent_turn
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
    on_saved: OnSaved | None = None,
    direct_tool: ToolRequest | None = None,
    expected_draft_id: str | None = None,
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
        return _blocked_turn(ctx, session_id, checked_in, guard_events, on_saved)

    user_text = checked_in.text
    pending_action = get_pending_action(uid, session_id=session_id, db_path=db_path)
    if expected_draft_id and (not pending_action or pending_action.get("draft_id") != expected_draft_id):
        raise ValueError("Черновик изменился. Открой актуальный черновик.")
    call = direct_tool or _direct_call(user_text, pending_action, ctx)
    history = _prepare_history(uid, session_id, db_path, summarize=call is None)
    messages, saved_user_text = _build_messages(history.messages, user_text, ctx)
    tool_trace: list[ToolCall] = []
    if call:
        item, draft = _call_tool(call, ctx, pending_action)
        tool_trace.append(item)
        if call["name"] == "get_user_state" and item["ok"]:
            reply = format_remaining(item["result"]["today"], item["args"].get("fields") or None)
        elif draft and draft.get("queue"):
            reply, draft = _draft_batch([draft, *draft["queue"]], [])
        else:
            reply = draft_reply(draft) if draft else item["result"]["error"]
        if draft is None:
            draft = pending_action
    else:
        follow_up = None
        if respond is None:
            prompt = _system_prompt(history.summary, pending_action, get_profile(uid, db_path=db_path))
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
    _save_turn(ctx, session_id, saved_user_text, pending_action, history, result, on_saved)
    return result
