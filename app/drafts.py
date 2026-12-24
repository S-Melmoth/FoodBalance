"""Review and commit one draft per chat session."""

import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from .history import (
    DB_PATH,
    append_chat_message,
    get_pending_action,
    get_profile,
    get_saved_targets,
    save_plan,
    save_prediction,
    save_profile,
    save_workout,
    set_pending_action,
    transaction,
)
from .nutrition import NUTRIENTS, Questionnaire, daily_targets
from .planning import merge_exclusions
from .recognition import MealDraft, NutritionBasis
from .workouts import WORKOUT_KINDS


class Draft(TypedDict):
    kind: Literal["meal", "targets", "week_plan", "workout"]
    payload: dict
    notes: list[str]
    draft_id: NotRequired[str]
    source: NotRequired[str | None]
    bases: NotRequired[list[dict]]
    from_text: NotRequired[bool]


def restore_meal(action: Draft) -> MealDraft:
    data = action["payload"]
    bases = tuple(NutritionBasis(**item) for item in action.get("bases", []))
    if not bases and data.get("mass_g"):
        # Older drafts stored only the calculated portion.
        bases = (NutritionBasis(data["mass_g"], {k: data[k] for k in NUTRIENTS}),)
    return MealDraft(data, action.get("source"), bases, action.get("from_text", False))


def format_pending_summary(action: Draft | None) -> str:
    if not action:
        return ""
    kind = action.get("kind")
    data = action.get("payload") or {}
    if kind == "meal":
        name = data.get("product") or "Без названия"
        mass = f"{data['mass_g']:g} г" if data.get("mass_g") is not None else "масса не указана"
        kcal = f"{round(data['calories_kcal'])} ккал" if data.get("calories_kcal") is not None else "ккал —"
        summary = f"Запись в дневник: {name} ({mass}, {kcal})"
        macros = [data.get(key) for key in ("protein_g", "fat_g", "carbs_g")]
        if any(value is not None for value in macros):
            summary += ". Б/Ж/У, г: " + " / ".join(f"{value:g}" if value is not None else "—" for value in macros)
        return summary
    if kind == "targets":
        targets = data.get("daily_targets") or {}
        profile = data.get("profile", {})
        return (
            f"Профиль и дневные цели: {targets.get('calories_kcal', '—')} ккал "
            f"(Б {targets.get('protein_g', '—')} / Ж {targets.get('fat_g', '—')} / У {targets.get('carbs_g', '—')} г). "
            f"Предпочтения: {profile.get('food_preferences') or 'нет'}. "
            f"Исключения: {profile.get('food_exclusions') or 'нет'}"
        )
    if kind == "week_plan":
        targets = data.get("daily_targets") or {}
        return f"Меню на 7 дней (цель {targets.get('calories_kcal', '—')} ккал/день)"
    if kind == "workout":
        kind_label = WORKOUT_KINDS.get(str(data.get("kind")), str(data.get("kind")))
        return (
            f"Тренировка ({kind_label}): {data.get('activity_name')} · "
            f"{data.get('duration_min'):g} мин · ~{round(float(data.get('estimated_kcal', 0)))} ккал"
        )
    return str(kind)


def save_targets(
    db: sqlite3.Connection,
    user_id: str,
    answers: Questionnaire,
    *,
    update_preferences: bool = False,
    update_exclusions: bool = False,
) -> str:
    """Apply only the profile changes explicitly requested by the user."""
    existing = get_profile(user_id, db_path=db)
    if existing:
        answers = replace(
            answers,
            food_preferences=answers.food_preferences if update_preferences else existing.food_preferences,
            food_exclusions=answers.food_exclusions if update_exclusions else existing.food_exclusions,
        )
    targets = daily_targets(answers)
    save_profile(user_id, answers, db_path=db)
    return save_plan(user_id, "targets", {"daily_targets": targets}, db_path=db)


def save_week(db: sqlite3.Connection, user_id: str, plan: dict, *, first_week: bool = False) -> str:
    # The CLI can collect the first questionnaire and menu in a single transaction.
    if not isinstance(plan.get("daily_targets"), dict):
        raise ValueError("В меню отсутствуют дневные цели.")
    expected_targets = None if first_week else plan["daily_targets"]
    if get_saved_targets(user_id, db_path=db) != expected_targets:
        raise ValueError("Цели изменились. Составь меню заново.")
    profile = get_profile(user_id, db_path=db)
    exclusions = merge_exclusions(plan.get("food_exclusions", ""), "")
    if profile and merge_exclusions(exclusions, profile.food_exclusions) != exclusions:
        raise ValueError("Исключения профиля изменились. Отмени черновик и составь меню заново.")
    return save_plan(user_id, "week", plan, db_path=db)


def _save_draft(uid: str, pending: Draft, edits: dict | None, db_path: sqlite3.Connection) -> dict:
    kind = pending.get("kind")
    payload = pending["payload"]

    if kind == "meal":
        cleaned = restore_meal(pending).corrected(edits or {}).prediction
        if cleaned["mass_g"] is None or cleaned["calories_kcal"] is None:
            raise ValueError("Уточни массу и калорийность блюда перед сохранением.")
        saved_id = save_prediction(uid, cleaned, db_path=db_path)
        summary = f"Сохранил в дневник: {cleaned['product']}."
    elif kind == "targets":
        answers = Questionnaire(**payload["profile"])
        saved_id = save_targets(
            db_path,
            uid,
            answers,
            update_preferences=payload.get("prefs_provided", bool(answers.food_preferences)),
            update_exclusions=payload.get("excl_provided", bool(answers.food_exclusions)),
        )
        summary = f"Сохранил профиль и дневные цели: {payload['daily_targets']['calories_kcal']} ккал."
    elif kind == "week_plan":
        saved_id = save_week(db_path, uid, payload)
        summary = "Сохранил недельное меню."
    elif kind == "workout":
        saved_id = save_workout(uid, payload, db_path=db_path)
        summary = (
            f"Сохранил тренировку: {payload['activity_name']} ({payload['duration_min']:g} мин, "
            f"~{round(float(payload['estimated_kcal']))} ккал)."
        )
    else:
        raise ValueError(f"Неизвестный тип черновика: {kind}.")

    return {"ok": True, "kind": kind, "saved_id": saved_id, "summary": summary}


def _finish_draft(
    user_id: int | str,
    session_id: str,
    draft_id: str | None,
    db_path: str | Path,
    *,
    cancel: bool,
    edits: dict | None = None,
) -> dict:
    uid = str(user_id)
    with transaction(db_path) as db:
        pending = get_pending_action(uid, session_id=session_id, db_path=db)
        if pending is None:
            if cancel:
                return {"ok": True, "cancelled": False, "summary": "Нет активного черновика."}
            raise ValueError("Нет черновика, ожидающего подтверждения.")
        if draft_id is not None and pending.get("draft_id") != draft_id:
            raise ValueError("Черновик изменился. Проверь актуальный вариант.")
        if cancel:
            result = {"ok": True, "cancelled": True, "summary": "Сохранение отменено."}
        else:
            if edits and pending["kind"] != "meal":
                raise ValueError("Исправления доступны только для блюда.")
            result = _save_draft(uid, pending, edits, db)
        set_pending_action(uid, None, session_id=session_id, db_path=db)
        append_chat_message(uid, "assistant", result["summary"], session_id=session_id, db_path=db)
        return result


def confirm_pending_action(
    user_id: int | str,
    *,
    session_id: str = "default",
    draft_id: str | None = None,
    edits: dict | None = None,
    db_path: str | Path = DB_PATH,
) -> dict:
    """Pass the displayed draft_id to reject stale confirmations."""
    return _finish_draft(user_id, session_id, draft_id, db_path, cancel=False, edits=edits)


def cancel_pending_action(
    user_id: int | str,
    *,
    session_id: str = "default",
    draft_id: str | None = None,
    db_path: str | Path = DB_PATH,
) -> dict:
    return _finish_draft(user_id, session_id, draft_id, db_path, cancel=True)
