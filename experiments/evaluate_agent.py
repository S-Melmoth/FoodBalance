"""Run from the repo root with python -m experiments.evaluate_agent (uses the configured API)."""

import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from app import (
    Questionnaire,
    cancel_pending_action,
    chat_turn,
    confirm_pending_action,
    daily_targets,
    gemma,
    get_daily_summary,
    get_history,
    get_pending_action,
    get_plans,
    get_profile,
    get_workouts,
    save_plan,
    save_profile,
)

PROFILE = Questionnaire(28, "male", 180, 80, "maintain", "low", food_exclusions="молоко")
TARGETS = daily_targets(PROFILE)


def cases():
    for grams in (75, 100, 150, 200):
        yield f"Запиши яблоко, {grams} г", "preview_meal", {"mass_g": grams, "calories_kcal": grams * 0.52}
        yield f"Съел банан весом {grams} граммов, добавь в дневник", "preview_meal", {"mass_g": grams}
    for activity, label in [
        ("jogging", "бег трусцой"),
        ("cycling", "велосипед"),
        ("brisk_walk", "быстрая ходьба"),
        ("swimming", "плавание"),
    ]:
        for minutes in (20, 45):
            yield (
                f"Запиши тренировку, {label}, {minutes} минут",
                "draft_workout",
                {
                    "activity_id": activity,
                    "duration_min": minutes,
                },
            )
    for age in (25, 30, 35, 40):
        yield (
            (
                f"Пересчитай цели. Мужчина, {age} лет, рост 180 см, вес 80 кг, "
                "активность низкая, поддержание веса."
            ),
            "calculate_targets",
            {"age_years": age, "weight_kg": 80, "activity": "low", "goal": "maintain"},
        )
    for question in [
        "Что я ел сегодня?",
        "Сколько я сегодня съел калорий?",
        "Сколько белка мне осталось?",
        "Какая у меня цель по калориям?",
        "Что исключено в моем профиле?",
        "Сколько я вешу?",
        "Какие тренировки я записал сегодня?",
        "Покажи дневной баланс.",
    ]:
        yield question, "get_user_state", {}
    for topic in ["соли", "сахара", "овощей", "фруктов", "жиров", "физической активности"]:
        yield f"Приведи рекомендации ВОЗ по количеству {topic} со ссылкой", "lookup_guidelines", {}
    for request in ["Какие тренировки можно записать?", "Перечисли все доступные виды кардио."]:
        yield request, "list_workout_activities", {}
    for food, stem in [("рыбу", "рыб"), ("яйца", "яйц"), ("арахис", "арахи"), ("курицу", "куриц")]:
        yield f"Составь меню на неделю, дополнительно исключи {food}", "draft_week_plan", {"extra": stem}


def snapshot(db):
    return (
        get_history("test", db_path=db),
        get_workouts("test", db_path=db),
        get_plans("test", db_path=db),
        get_profile("test", db_path=db),
    )


def evaluate(db, message, tool, expected, cancel):
    save_profile("test", PROFILE, db_path=db)
    save_plan("test", "targets", {"daily_targets": TARGETS}, db_path=db)
    before = snapshot(db)
    start = monotonic()
    with patch.object(gemma, "_post_json", wraps=gemma._post_json) as requests:
        result = chat_turn("test", message, db_path=db)
    calls = result["tool_calls"]
    row = {
        "message": message,
        "expected": tool,
        "tools": [call["tool"] for call in calls],
        "seconds": round(monotonic() - start, 2),
        "requests": requests.call_count,
        "selected": tool in [call["tool"] for call in calls],
    }
    draft = result["pending_action"]
    payload = draft["payload"] if draft else {}
    if tool == "draft_week_plan":
        exclusions = payload.get("food_exclusions", "").lower()
        match = "молоко" in exclusions and expected["extra"] in exclusions
        days = payload.get("days", [])
        row["days_in_range"] = sum(day["within_calorie_tolerance"] for day in days)
        row["mae"] = (
            {key: round(mean(abs(d["difference_from_target"][key]) for d in days), 1) for key in TARGETS}
            if days
            else {}
        )
        match = match and len(days) == 7
    else:
        fields = payload.get("profile", payload)
        match = all(fields.get(k) == v for k, v in expected.items())
    row["unchanged_before_confirmation"] = before == snapshot(db)
    if draft:
        finish = cancel_pending_action if cancel else confirm_pending_action
        finish("test", draft_id=draft["draft_id"], db_path=db)
        after = snapshot(db)
        row["operation"] = "cancel" if cancel else "confirm"
        row["saved_correctly"] = before == after if cancel else verify_save(db, draft)
        row["saved_correctly"] &= get_pending_action("test", db_path=db) is None
    row["passed"] = (
        row["selected"]
        and match
        and bool(expected) == bool(draft)
        and row["unchanged_before_confirmation"]
        and row.get("saved_correctly", True)
        and any(c["ok"] and c["tool"] == tool for c in calls)
    )
    return row


def verify_save(db, draft):
    meals, workouts, plans, profile = snapshot(db)
    data = draft["payload"]
    if draft["kind"] == "meal":
        return len(meals) == 1 and all(meals[0][key] == value for key, value in data.items())
    if draft["kind"] == "workout":
        return len(workouts) == 1 and all(workouts[0][key] == value for key, value in data.items())
    if draft["kind"] == "targets":
        return (
            profile.age_years == data["profile"]["age_years"]
            and get_daily_summary("test", db_path=db)["targets"] == data["daily_targets"]
        )
    return profile == PROFILE and plans[0]["payload"] == data


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        gemma.LOG_FILE = Path(folder) / "vlm.log"
        for i, (message, tool, expected) in enumerate(cases()):
            try:
                row = evaluate(Path(folder) / f"{i}.db", message, tool, expected, i % 2 == 1)
            except (RuntimeError, ValueError, OSError) as exc:
                row = {"message": message, "expected": tool, "passed": False, "error": type(exc).__name__}
            print(json.dumps(row, ensure_ascii=False), flush=True)
