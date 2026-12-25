"""Review and commit one draft per chat session."""

import math
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

from .history import (
    DB_PATH,
    OnSaved,
    append_chat_message,
    apply_entry_change,
    diary_bases,
    diary_entry,
    get_pending_action,
    get_profile,
    get_saved_targets,
    save_plan,
    save_prediction,
    save_profile,
    save_workout,
    save_weight,
    weight_on_day,
    set_pending_action,
    transaction,
)
from .nutrition import NUTRIENTS, Questionnaire, daily_targets, is_finite_number
from .planning import merge_exclusions
from .recognition import MealDraft, NutritionBasis, pick_basis
from .records import (
    Draft, DraftResult, EntryChange, PendingChange, PendingMeal,
    PendingPreferences, Preferences, WeekPlan,
)
from .workouts import WORKOUT_KINDS


def entry_change(user_id: str, kind: str, entry_id: str, action: str, amount=None, *, db_path) -> PendingChange:
    before = diary_entry(user_id, kind, entry_id, db_path=db_path)
    if action not in ("edit", "delete"):
        raise ValueError("Нужно действие edit или delete.")
    bases = diary_bases(user_id, entry_id, db_path=db_path) if kind == "meal" and action == "edit" else []
    after = rescale_entry(kind, before, amount, bases=bases) if action == "edit" else None
    payload: EntryChange = {"kind": kind, "entry_id": entry_id, "before": before, "after": after}
    return {"kind": "change", "payload": payload, "notes": []}


def rescale_workout(before: Mapping, minutes: float) -> float:
    if not is_finite_number(minutes) or not 1 <= minutes <= 600:
        raise ValueError("Длительность тренировки должна быть от 1 до 600 минут.")
    if not before["duration_min"]:
        raise ValueError("Исходная длительность неизвестна. Нужна новая запись.")
    kcal = round(before["estimated_kcal"] * minutes / before["duration_min"], 1)
    if not math.isfinite(kcal):
        raise ValueError("Слишком большое значение.")
    return kcal


def rescale_entry(
    kind: str, before: Mapping, amount: float, *, bases: list[dict] | None = None
) -> dict[str, float | None]:
    if kind == "workout":
        return {"duration_min": amount, "estimated_kcal": rescale_workout(before, amount)}
    if not is_finite_number(amount) or amount <= 0:
        raise ValueError("Нужна положительная масса.")
    parsed_bases = tuple(NutritionBasis(**item) for item in bases) if bases else ()
    basis = pick_basis(parsed_bases, amount)
    after: dict[str, float | None] = {"mass_g": amount}
    if basis is not None and basis.mass_g:
        for key in NUTRIENTS:
            value = basis.nutrients.get(key)
            scaled = None if value is None else round(value * amount / basis.mass_g, 3)
            if scaled is not None and not math.isfinite(scaled):
                raise ValueError("Слишком большое значение.")
            after[key] = scaled
        return after
    if not before["mass_g"]:
        raise ValueError("Исходная масса неизвестна. Нужна новая запись.")
    for key in NUTRIENTS:
        value = before[key]
        scaled = None if value is None else round(value * amount / before["mass_g"], 3)
        if scaled is not None and not math.isfinite(scaled):
            raise ValueError("Слишком большое значение.")
        after[key] = scaled
    return after


def restore_meal(action: PendingMeal) -> MealDraft:
    data = action["payload"]
    bases = tuple(NutritionBasis(**item) for item in action.get("bases", []))
    return MealDraft(data, action.get("source"), bases, action.get("from_text", False))


def format_pending_summary(action: Draft | None) -> str:
    if not action:
        return ""
    if action["kind"] == "weight":
        data = action["payload"]
        old = f"{data['before']:g} → " if data["before"] is not None else ""
        return f"Вес за {data['entry_date']} · {old}{data['weight_kg']:g} кг"
    if action["kind"] == "change":
        change = action["payload"]
        before, after = change["before"], change["after"]
        name = before.get("product") or before.get("activity_name")
        field, unit = ("mass_g", "г") if change["kind"] == "meal" else ("duration_min", "мин")
        current = f"{name} ({before[field]:g} {unit})" if before[field] else name
        if after is None:
            return f"Удалить запись «{current}»"
        if "product" in after:
            return f"Изменить «{current}» на «{after['product']}» · {after['mass_g']:g} г · {round(after['calories_kcal'])} ккал"
        return f"Изменить «{current}» на {after[field]:g} {unit}"
    if action["kind"] == "meal":
        meal = action["payload"]
        name = meal.get("product") or "Без названия"
        grams, calories = meal.get("mass_g"), meal.get("calories_kcal")
        mass = f"{grams:g} г" if grams is not None else "масса не указана"
        kcal = f"{round(calories)} ккал" if calories is not None else "ккал —"
        summary = f"Запись в дневник: {name} ({mass}, {kcal})"
        macros = (meal.get("protein_g"), meal.get("fat_g"), meal.get("carbs_g"))
        if any(value is not None for value in macros):
            values = [f"{round(value, 1):g}" if value is not None else "—" for value in macros]
            summary += ". Б/Ж/У, г: " + " / ".join(values)
        return summary
    if action["kind"] == "preferences":
        preferences = action["payload"]
        return (
            f"Предпочтения: {preferences['food_preferences'] or 'нет'}. "
            f"Постоянные исключения: {preferences['food_exclusions'] or 'нет'}. Цели останутся прежними"
        )
    if action["kind"] == "targets":
        targets = action["payload"].get("daily_targets") or {}
        profile = action["payload"].get("profile", {})
        return (
            f"Профиль и дневные цели: {targets.get('calories_kcal', '—')} ккал "
            f"(Б {targets.get('protein_g', '—')} / Ж {targets.get('fat_g', '—')} / У {targets.get('carbs_g', '—')} г). "
            f"Предпочтения: {profile.get('food_preferences') or 'нет'}. "
            f"Исключения: {profile.get('food_exclusions') or 'нет'}"
        )
    if action["kind"] == "week_plan":
        targets = action["payload"].get("daily_targets") or {}
        return f"Меню на 7 дней (цель {targets.get('calories_kcal', '—')} ккал/день)"
    if action["kind"] == "workout":
        workout = action["payload"]
        kind_label = WORKOUT_KINDS.get(workout["kind"], workout["kind"])
        return (
            f"Тренировка ({kind_label}): {workout['activity_name']} · "
            f"{workout['duration_min']:g} мин · ~{round(workout['estimated_kcal'])} ккал"
        )
    return str(action["kind"])


def missing_meal_info(draft: Draft) -> str:
    if draft["kind"] != "meal":
        return ""
    data = draft["payload"]
    if not data["product"]:
        return "Напиши название с упаковки, например «Название: Хлопья»."
    if data["mass_g"] is None:
        return f"Уточни массу в граммах для записи «{data['product']}», например «150 г»."
    if data["calories_kcal"] is None:
        return "Укажи ккал, белки, жиры и углеводы с упаковки, например «На 100 г: 350 12 6 62»."
    return ""


def draft_reply(draft: Draft) -> str:
    summary = format_pending_summary(draft)
    question = missing_meal_info(draft)
    if question:
        return f"{summary}. {question}"
    if draft["kind"] == "meal" and draft.get("is_label") and any(draft["payload"][key] is None for key in NUTRIENTS):
        summary += ". БЖУ прочитаны не полностью. Можно уточнить их в формате «На 100 г: 350 12 6 62»"
    if draft["kind"] == "meal" and draft["notes"]:
        summary += ". " + " ".join(draft["notes"])
    return summary.rstrip(".") + ". Подтвердить?"


def preference_change(profile: Questionnaire, preferences: str, exclusions: str) -> PendingPreferences:
    payload: Preferences = {
        "before": [profile.food_preferences, profile.food_exclusions],
        "food_preferences": preferences,
        "food_exclusions": exclusions,
    }
    return {"kind": "preferences", "payload": payload, "notes": []}


def save_preferences(db: sqlite3.Connection, user_id: str, changes: Preferences) -> None:
    profile = get_profile(user_id, db_path=db)
    if not profile or [profile.food_preferences, profile.food_exclusions] != changes["before"]:
        raise ValueError("Настройки изменились. Проверь их еще раз.")
    updated = replace(
        profile,
        food_preferences=changes["food_preferences"],
        food_exclusions=changes["food_exclusions"],
    )
    save_profile(user_id, updated, db_path=db)


def save_targets(
    db: sqlite3.Connection,
    user_id: str,
    answers: Questionnaire,
    *,
    update_preferences: bool = False,
    update_exclusions: bool = False,
) -> str:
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


def save_week(db: sqlite3.Connection, user_id: str, plan: WeekPlan) -> str:
    if not isinstance(plan.get("daily_targets"), dict):
        raise ValueError("В меню отсутствуют дневные цели.")
    if get_saved_targets(user_id, db_path=db) != plan["daily_targets"]:
        raise ValueError("Цели изменились. Составь меню заново.")
    profile = get_profile(user_id, db_path=db)
    exclusions = merge_exclusions(plan.get("food_exclusions", ""), "")
    if profile and merge_exclusions(exclusions, profile.food_exclusions) != exclusions:
        raise ValueError("Исключения профиля изменились. Отмени черновик и составь меню заново.")
    return save_plan(user_id, "week", plan, db_path=db)


def _save_draft(uid: str, pending: Draft, edits: dict | None, db_path: sqlite3.Connection) -> DraftResult:
    kind = pending["kind"]

    if pending["kind"] == "weight":
        data = pending["payload"]
        if weight_on_day(uid, data["entry_date"], db_path=db_path) != data["before"]:
            raise ValueError("Вес за этот день уже изменился. Проверь измерения.")
        save_weight(uid, data["weight_kg"], entry_date=data["entry_date"], db_path=db_path)
        return {"kind": kind, "ok": True, "summary": f"Записал вес {data['weight_kg']:g} кг за {data['entry_date']}."}
    if pending["kind"] == "change":
        payload = pending["payload"]
        apply_entry_change(db_path, uid, payload)
        saved_id = payload["entry_id"]
        summary = "Запись удалена." if payload["after"] is None else "Запись изменена."
    elif pending["kind"] == "meal":
        draft = restore_meal(pending).corrected(edits or {})
        cleaned = draft.prediction
        if not cleaned["product"]:
            raise ValueError("Уточни название продукта перед сохранением.")
        if cleaned["mass_g"] is None or cleaned["calories_kcal"] is None:
            raise ValueError("Уточни массу и калорийность блюда перед сохранением.")
        saved_id = save_prediction(
            uid,
            cleaned,
            entry_id=pending.get("draft_id"),
            bases=[asdict(basis) for basis in draft.bases] or None,
            db_path=db_path,
        )
        summary = f"Сохранил в дневник: {cleaned['product']}."
    elif pending["kind"] == "preferences":
        save_preferences(db_path, uid, pending["payload"])
        return {"ok": True, "kind": kind, "summary": "Настройки питания сохранены."}
    elif pending["kind"] == "targets":
        profile = pending["payload"]
        answers = Questionnaire(**profile["profile"])
        saved_id = save_targets(
            db_path,
            uid,
            answers,
            update_preferences=profile.get("prefs_provided", bool(answers.food_preferences)),
            update_exclusions=profile.get("excl_provided", bool(answers.food_exclusions)),
        )
        summary = f"Сохранил профиль и дневные цели: {profile['daily_targets']['calories_kcal']} ккал."
    elif pending["kind"] == "week_plan":
        saved_id = save_week(db_path, uid, pending["payload"])
        summary = "Сохранил недельное меню."
    elif pending["kind"] == "workout":
        workout = pending["payload"]
        saved_id = save_workout(uid, workout, workout_id=pending.get("draft_id"), db_path=db_path)
        summary = (
            f"Сохранил тренировку: {workout['activity_name']} ({workout['duration_min']:g} мин, "
            f"~{round(float(workout['estimated_kcal']))} ккал)."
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
    on_saved: OnSaved | None,
    edits: dict | None = None,
) -> DraftResult:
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
            result: DraftResult = {"ok": True, "cancelled": True, "summary": "Сохранение отменено."}
        else:
            if edits and pending["kind"] != "meal":
                raise ValueError("Исправления доступны только для блюда.")
            result = _save_draft(uid, pending, edits, db)
        queue = pending.get("queue", [])
        following = None
        if queue:
            following = queue[0].copy()
            following["queue"] = queue[1:]
            result["summary"] += " Далее: " + draft_reply(following)
            result["pending_action"] = following
        set_pending_action(uid, following, session_id=session_id, db_path=db)
        append_chat_message(uid, "assistant", result["summary"], session_id=session_id, db_path=db)
        if on_saved:
            on_saved(db, result["summary"])
        return result


def confirm_pending_action(
    user_id: int | str,
    *,
    session_id: str = "default",
    draft_id: str | None = None,
    edits: dict | None = None,
    db_path: str | Path = DB_PATH,
    on_saved: OnSaved | None = None,
) -> DraftResult:
    """Pass the displayed draft_id to reject stale confirmations."""
    return _finish_draft(user_id, session_id, draft_id, db_path, cancel=False, edits=edits, on_saved=on_saved)


def cancel_pending_action(
    user_id: int | str,
    *,
    session_id: str = "default",
    draft_id: str | None = None,
    db_path: str | Path = DB_PATH,
    on_saved: OnSaved | None = None,
) -> DraftResult:
    return _finish_draft(user_id, session_id, draft_id, db_path, cancel=True, on_saved=on_saved)
