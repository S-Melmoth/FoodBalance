"""Plain-text views shared by the terminal and Telegram."""

from collections.abc import Mapping
from datetime import date, datetime

from .history import local_timezone
from .planning import WEEKDAYS
from .records import DailySummary, PeriodStats, Prediction, WeekPlan
from .workouts import WORKOUT_KINDS

MEALS = {"breakfast": "Завтрак", "lunch": "Обед", "dinner": "Ужин"}
WEEKDAY_NAMES = dict(zip(WEEKDAYS, (
    "Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье",
), strict=True))
FIELDS = {
    "mass_g": ("Масса", "г"),
    "calories_kcal": ("Энергия", "ккал"),
    "protein_g": ("Белки", "г"),
    "fat_g": ("Жиры", "г"),
    "carbs_g": ("Углеводы", "г"),
}


def _number(value: float | None, unit: str) -> str:
    if value is None:
        return "—"
    formatted = f"{round(value)}" if unit == "ккал" else f"{round(value, 1):g}"
    return f"{formatted} {unit}"


def format_nutrition(values: Mapping, fields: tuple[str, ...] | None = None) -> str:
    return " · ".join(
        f"{label} {_number(values.get(field), unit)}"
        for field, (label, unit) in FIELDS.items()
        if field != "mass_g" and (fields is None or field in fields)
    )


def format_moscow_time(iso_timestamp: str) -> str:
    timestamp = datetime.fromisoformat(iso_timestamp).astimezone(local_timezone())
    return timestamp.strftime("%d.%m.%Y в %H:%M МСК")


def format_meal(prediction: Prediction) -> str:
    lines = []
    lines.append(f"{prediction['product'] or 'Продукт не распознан'} · {_number(prediction['mass_g'], 'г')}")
    lines.append(format_nutrition(prediction))
    return "\n".join(lines)


def _plural(n: int, one: str, few: str, many: str) -> str:
    if 11 <= abs(n) % 100 <= 14:
        return many
    last_digit = abs(n) % 10
    if last_digit == 1:
        return one
    if 2 <= last_digit <= 4:
        return few
    return many


def _missing_warning(missing_counts: dict | None) -> str:
    if not missing_counts:
        return ""
    labels = {"calories_kcal": "калории", "protein_g": "белки", "fat_g": "жиры", "carbs_g": "углеводы"}
    parts = [f"{label} ({missing_counts[key]})" for key, label in labels.items() if missing_counts.get(key)]
    if not parts:
        return ""
    return "Внимание: не во всех блюдах указаны " + ", ".join(parts) + ". Итоги и остаток могут быть неточными."


def format_remaining(summary: DailySummary, fields: tuple[str, ...] | None = None) -> str:
    if summary["remaining"] is None:
        return "Сначала заполни анкету в разделе «Профиль», чтобы рассчитать дневные цели."
    label = "Остаток на сегодня"
    if summary["workouts"]:
        label += " с учётом дополнительных тренировок"
    text = label + " · " + format_nutrition(summary["remaining"], fields)
    warning = _missing_warning(summary["missing_counts"])
    return f"{text}\n{warning}" if warning else text


def format_daily_summary(summary: DailySummary) -> str:
    lines = []
    day_label = date.fromisoformat(summary["date"]).strftime("%d.%m.%Y")
    count = len(summary["entries"])
    lines.append(f"\nИтого за {day_label} ({count} {_plural(count, 'блюдо', 'блюда', 'блюд')}) · {format_nutrition(summary['totals'])}")
    warning = _missing_warning(summary.get("missing_counts"))
    if warning:
        lines.append(warning)
    workouts = summary.get("workouts") or []
    burned = float(summary.get("burned_kcal") or 0.0)
    if workouts:
        count = len(workouts)
        label = _plural(count, "тренировка", "тренировки", "тренировок")
        lines.append(f"Тренировки ({count} {label}) · сожжено ~{round(burned)} ккал")
    if summary["targets"] is not None and summary["remaining"] is not None:
        lines.append(f"Дневная цель · {format_nutrition(summary['targets'])}")
        if workouts:
            lines.append(f"Остаток к цели (с учетом дополнительных тренировок) · {format_nutrition(summary['remaining'])}")
        else:
            lines.append(f"Остаток к цели · {format_nutrition(summary['remaining'])}")
    return "\n".join(lines)


def format_week(plan: WeekPlan) -> str:
    lines = []
    lines.append("Дневные ориентиры · " + format_nutrition(plan["daily_targets"]))
    if plan.get("excluded_foods"):
        lines.append("Исключено · " + ", ".join(plan["excluded_foods"]))
    elif plan.get("excluded_notes"):
        lines.append("Исключения из анкеты · " + plan["excluded_notes"])

    for fallback, day in zip(WEEKDAYS, plan["days"], strict=False):
        lines.append(f"\n{WEEKDAY_NAMES[day.get('weekday', fallback)]}")
        for meal, label in MEALS.items():
            portions = ", ".join(f"{item['name']} ({item['mass_g']:g} г)" for item in day["meals"][meal])
            lines.append(f"  {label} · {portions}")
            meal_totals = day.get("meal_totals", {}).get(meal)
            if meal_totals is not None:
                lines.append(f"    {format_nutrition(meal_totals)}")
        difference = round(day["difference_from_target"]["calories_kcal"])
        lines.append(f"  Итого за день · {format_nutrition(day['totals'])} · {difference:+d} ккал к цели")
        if day.get("within_calorie_tolerance") is False:
            lines.append("  Калорийность вне целевого диапазона. Проверь порции.")
    return "\n".join(lines)


def format_today(summary: DailySummary, *, show_ids: bool = True) -> str:
    lines = []
    workouts = summary.get("workouts") or []
    if not summary["entries"] and not workouts:
        day_label = date.fromisoformat(summary["date"]).strftime("%d.%m.%Y")
        lines.append(f"За {day_label} записей пока нет.")
        if summary["targets"] is not None:
            lines.append("Дневная цель · " + format_nutrition(summary["targets"]))
        return "\n".join(lines)
    for entry in summary["entries"]:
        lines.append(format_moscow_time(entry["created_at"]))
        lines.append(format_meal(entry))
        if show_ids and "entry_id" in entry:
            lines.append("ID: " + entry["entry_id"])
    for workout in workouts:
        if show_ids:
            lines.append("ID: " + workout["workout_id"])
        kind_label = WORKOUT_KINDS.get(workout["kind"], workout["kind"])
        lines.append(
            f"{format_moscow_time(workout['created_at'])} · {kind_label}: "
            f"{workout['activity_name']} · {workout['duration_min']:g} мин · ~{round(workout['estimated_kcal'])} ккал"
        )
    lines.append(format_daily_summary(summary))
    return "\n".join(lines)


def format_stats(stats: PeriodStats) -> str:
    lines = []
    start_label = date.fromisoformat(stats["start_date"]).strftime("%d.%m.%Y")
    end_label = date.fromisoformat(stats["end_date"]).strftime("%d.%m.%Y")
    lines.append(f"Статистика за {stats['days_count']} дн. ({start_label} — {end_label})")
    lines.append(
        f"Дней с записями: {stats['logged_days']} из {stats['days_count']} · "
        f"Тренировок: {stats['total_workouts']} · Сожжено: ~{round(stats['total_burned_kcal'])} ккал"
    )
    lines.append("Среднее в день (по заполненным дням) · " + format_nutrition(stats["averages"]))
    if stats["targets"] is not None:
        lines.append("Дневная цель · " + format_nutrition(stats["targets"]))
    for day in reversed(stats["days"]):
        if not day["entries_count"] and not day["workouts_count"]:
            continue
        day_label = date.fromisoformat(day["date"]).strftime("%d.%m")
        kcal = f"{round(day['totals']['calories_kcal'])} ккал" if day["entries_count"] else "—"
        miss = " *" if day["missing_counts"]["calories_kcal"] else ""
        wk = f" · тренировки −{round(day['burned_kcal'])} ккал" if day["burned_kcal"] else ""
        lines.append(f"  {day_label} · {kcal}{miss}{wk}")
    if any(d["missing_counts"]["calories_kcal"] for d in stats["days"]):
        lines.append("* В этот день есть блюда без указанной калорийности.")
    return "\n".join(lines)
