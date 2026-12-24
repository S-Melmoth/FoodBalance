"""Workout catalog (Compendium of Physical Activities MET values) and calorie math."""

from __future__ import annotations

import math
from typing import Literal

WorkoutKind = Literal["cardio", "strength"]

# Source: Compendium of Physical Activities (https://pacompendium.com/)
# Formula: kcal = MET * weight_kg * (duration_min / 60)
WORKOUT_ACTIVITIES: dict[str, dict[str, object]] = {
    # Cardio
    "brisk_walk": {"kind": "cardio", "label": "Ходьба быстрая", "met": 4.3},
    "jogging": {"kind": "cardio", "label": "Бег трусцой", "met": 8.0},
    "running_10kmh": {"kind": "cardio", "label": "Бег (~10 км/ч)", "met": 9.8},
    "cycling": {"kind": "cardio", "label": "Велосипед", "met": 8.0},
    "stationary_bike": {"kind": "cardio", "label": "Велотренажёр", "met": 7.0},
    "swimming": {"kind": "cardio", "label": "Плавание (умеренно)", "met": 7.0},
    "general_cardio": {"kind": "cardio", "label": "Общее кардио", "met": 7.0},
    # Strength
    "bodyweight": {"kind": "strength", "label": "Упражнения с весом тела", "met": 3.0},
    "general_resistance": {"kind": "strength", "label": "Обычная силовая (8–15 повт.)", "met": 3.5},
    "vigorous_weights": {"kind": "strength", "label": "Интенсивная / свободные веса", "met": 6.0},
    "circuit_moderate": {"kind": "strength", "label": "Круговая (умеренная)", "met": 4.3},
    "circuit_vigorous": {"kind": "strength", "label": "Круговая (интенсивная)", "met": 8.0},
    "general_strength": {"kind": "strength", "label": "Общая силовая", "met": 5.0},
}

WORKOUT_KINDS = {"cardio": "Кардио", "strength": "Силовая"}


def list_workout_activities() -> list[dict[str, object]]:
    return [
        {"id": activity_id, **data}
        for activity_id, data in WORKOUT_ACTIVITIES.items()
    ]


def calculate_workout_kcal(activity_id: str, duration_min: float, weight_kg: float) -> float:
    if activity_id not in WORKOUT_ACTIVITIES:
        raise ValueError(f"Неизвестный тип тренировки: {activity_id}.")
    if type(duration_min) not in (int, float) or not math.isfinite(duration_min) or not 1 <= duration_min <= 600:
        raise ValueError("Длительность тренировки должна быть от 1 до 600 минут.")
    if type(weight_kg) not in (int, float) or not math.isfinite(weight_kg) or weight_kg <= 0:
        raise ValueError("Для расчёта расхода калорий нужен корректный вес из профиля.")
    met = float(WORKOUT_ACTIVITIES[activity_id]["met"])
    return round(met * weight_kg * (duration_min / 60.0), 1)


def build_workout_entry(
    activity_id: str, duration_min: float, weight_kg: float, *, notes: str = ""
) -> dict[str, object]:
    if activity_id not in WORKOUT_ACTIVITIES:
        raise ValueError(f"Неизвестный тип тренировки: {activity_id}.")
    item = WORKOUT_ACTIVITIES[activity_id]
    kcal = calculate_workout_kcal(activity_id, duration_min, weight_kg)
    return {
        "kind": item["kind"],
        "activity_id": activity_id,
        "activity_name": item["label"],
        "duration_min": round(float(duration_min), 1),
        "estimated_kcal": kcal,
        "notes": notes.strip()[:200],
    }
