"""Questionnaire and daily nutrition target calculations."""

from dataclasses import dataclass
import math
from typing import Literal


NUTRIENTS = ("calories_kcal", "protein_g", "fat_g", "carbs_g")
ACTIVITY_FACTORS = {"low": 1.2, "light": 1.375, "moderate": 1.55, "high": 1.725}
GOAL_OFFSETS = {"lose": -250, "maintain": 0, "gain": 250}
MIN_DAILY_CALORIES = 1000
Sex = Literal["female", "male"]
Goal = Literal["lose", "maintain", "gain"]
Activity = Literal["low", "light", "moderate", "high"]


@dataclass(frozen=True)
class Questionnaire:
    age_years: int
    sex: Sex
    height_cm: float
    weight_kg: float
    goal: Goal
    activity: Activity
    preferred_food_ids: tuple[str, ...] = ()
    excluded_food_ids: tuple[str, ...] = ()
    food_preferences: str = ""
    food_exclusions: str = ""


def daily_targets(answers: Questionnaire) -> dict[str, int]:
    """Estimate targets using Mifflin–St Jeor and prototype settings."""
    if type(answers.age_years) is not int or not 19 <= answers.age_years <= 78:
        raise ValueError("Для этого расчета укажи возраст от 19 до 78 лет.")
    for label, value in (("Рост", answers.height_cm), ("Вес", answers.weight_kg)):
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} должен быть положительным числом.")
    if answers.sex not in ("female", "male"):
        raise ValueError("Для расчета выбери female или male.")
    if answers.goal not in GOAL_OFFSETS or answers.activity not in ACTIVITY_FACTORS:
        raise ValueError("Проверь цель и уровень активности.")
    if answers.goal == "lose" and answers.weight_kg < 18.5 * (answers.height_cm / 100) ** 2:
        raise ValueError("Для выбранного веса и роста цель снижения веса недоступна.")

    offset = 5 if answers.sex == "male" else -161
    resting = 10 * answers.weight_kg + 6.25 * answers.height_cm - 5 * answers.age_years + offset
    calories = round(resting * ACTIVITY_FACTORS[answers.activity] + GOAL_OFFSETS[answers.goal])
    if calories < MIN_DAILY_CALORIES:
        raise ValueError("Расчетная калорийность слишком мала для генерации меню.")
    return {
        "calories_kcal": calories,
        "protein_g": round(calories * 0.20 / 4),
        "fat_g": round(calories * 0.30 / 9),
        "carbs_g": round(calories * 0.50 / 4),
    }
