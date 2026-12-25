"""Match workout descriptions and estimate energy expenditure from MET values."""

from __future__ import annotations

import json
import re

from .gemma import request_json
from .guardrails import check_input
from .nutrition import is_finite_number
from .records import Workout
from .prompts import WORKOUT_MET_PROMPT, WORKOUT_MET_SCHEMA
from .references import WORKOUT_ACTIVITIES

WORKOUT_KINDS = {"cardio": "Кардио", "strength": "Силовая"}


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split()).strip(" .,!")


_ACTIVITY_NAMES = {
    _normalize(name): key
    for key, activity in WORKOUT_ACTIVITIES.items()
    for name in [activity["label"], *activity["aliases"]]
}


def find_activity(description: str) -> str | None:
    return _ACTIVITY_NAMES.get(_normalize(description))


def requested_activity(text: str) -> str | None:
    """Recognize a catalog activity with or without a logging verb, including a missed letter."""
    description = re.sub(
        r"^(?:(?:запи[шс]?и|добавь) )?(?:тренировк[ау][,:]? )?",
        "", _normalize(text),
    )
    return find_activity(description)


def _duration_minutes(amount: str, unit: str) -> float:
    return float(amount.replace(",", ".")) * (60 if unit.startswith("ч") else 1)


def gym_session(text: str) -> tuple[float, str | None] | None:
    """Handle a reported gym visit even when the activity comes in a later reply."""
    match = re.fullmatch(
        r"(?:хорошо,? )?(?:я )?(?:сейчас |сегодня )?(?:был[а]?|занимал(?:ся|ась)|тренировал(?:ся|ась)) "
        r"в зале (\d+(?:[.,]\d+)?) ?(мин|минут[аыу]?|ч|час|часа|часов)(?:,? (.+))?",
        _normalize(text),
    )
    if not match:
        return None
    activity = requested_activity(match[3]) if match[3] else None
    if match[3] and not activity:
        return None
    return _duration_minutes(match[1], match[2]), activity


def parse_workout(text: str) -> dict | None:
    """Only match a whole, unambiguous entry. Leave questions and mixed requests to the agent."""
    match = re.fullmatch(
        r"(.+?) "
        r"(\d+(?:[.,]\d+)?) ?(мин|минут[аыу]?|ч|час|часа|часов)",
        _normalize(text),
    )
    if not match:
        return None
    description, amount, unit = match.groups()
    activity_id = requested_activity(description)
    if not activity_id:
        return None
    duration = _duration_minutes(amount, unit)
    return {"activity_id": activity_id, "duration_min": duration}


def _validate_workout(duration_min: float, weight_kg: float) -> None:
    if not is_finite_number(duration_min) or not 1 <= duration_min <= 600:
        raise ValueError("Длительность тренировки должна быть от 1 до 600 минут.")
    if not is_finite_number(weight_kg) or weight_kg <= 0:
        raise ValueError("Для расчёта расхода калорий нужен корректный вес из профиля.")


def _estimate_intensity(description: str, duration_min: float) -> tuple[str, float]:
    checked = check_input(description)
    if not checked.allowed:
        raise ValueError(checked.text)
    result = request_json(
        json.dumps({"description": checked.text, "duration_min": duration_min}, ensure_ascii=False),
        system_instruction=WORKOUT_MET_PROMPT,
        response_schema=WORKOUT_MET_SCHEMA,
        operation="workout_estimation",
        max_tokens=128,
    )
    if isinstance(result, dict):
        kind, met = result.get("kind"), result.get("met")
        if kind == "unknown":
            raise ValueError("Уточни, чем занимался и в каком темпе.")
        if kind in ("cardio", "strength") and is_finite_number(met) and 1.0 < met <= 30:
            return kind, float(met)
    raise RuntimeError("Не удалось оценить нагрузку. Уточни описание и попробуй еще раз.")


def calculate_workout_kcal(activity_id: str, duration_min: float, weight_kg: float) -> float:
    _validate_workout(duration_min, weight_kg)
    if activity_id not in WORKOUT_ACTIVITIES:
        raise ValueError(f"Неизвестный тип тренировки: {activity_id}.")
    return _calories(WORKOUT_ACTIVITIES[activity_id]["met"], duration_min, weight_kg)


def _calories(met: float, duration_min: float, weight_kg: float) -> float:
    """Use Net MET (MET - 1) because resting metabolism (1 MET) is already in BMR targets."""
    return round(max(met - 1.0, 0.0) * weight_kg * (duration_min / 60.0), 1)


def build_workout_entry(
    activity_id: str, duration_min: float, weight_kg: float, *, description: str = ""
) -> Workout:
    if not isinstance(description, str) or len(description) > 200:
        raise ValueError("Описание тренировки должно быть текстом до 200 символов.")
    description = description.strip()
    matched = find_activity(description)
    if activity_id and matched and activity_id != matched:
        raise ValueError("Описание тренировки не соответствует выбранному виду нагрузки.")
    activity_id = activity_id or matched or ""
    if activity_id:
        kcal = calculate_workout_kcal(activity_id, duration_min, weight_kg)
        item = WORKOUT_ACTIVITIES[activity_id]
        kind = item["kind"]
        met = float(item["met"])
        name = description or item["label"]
    elif description:
        _validate_workout(duration_min, weight_kg)
        kind, met = _estimate_intensity(description, duration_min)
        kcal = _calories(met, duration_min, weight_kg)
        activity_id = "custom"
        name = description
    else:
        raise ValueError("Введи описание тренировки.")

    return {
        "kind": kind,
        "activity_id": activity_id,
        "activity_name": name,
        "duration_min": round(float(duration_min), 1),
        "estimated_kcal": kcal,
        "met": round(met, 2),
    }
