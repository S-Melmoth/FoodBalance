"""Terminal interface for FoodBalance."""

import argparse
from dataclasses import replace
from datetime import date, datetime
import math
import os
from pathlib import Path
import shlex
import sqlite3
import sys
from tempfile import TemporaryDirectory
from typing import cast

from app import (
    Questionnaire,
    daily_targets,
    describe_meal,
    get_daily_summary,
    get_history,
    get_plans,
    get_profile,
    plan_week,
    read_label,
    save_plan,
    save_prediction,
    save_profile,
)
from app.history import DB_PATH, get_saved_targets, local_timezone, update_profile_preferences
from app.nutrition import Activity, Goal, Sex
from app.planning import WEEKDAYS, plan_week_from_targets
from app.recognition import MealDraft, draft_from_label, estimate_photo, validate_prediction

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


def _nutrition(values: dict) -> str:
    return " · ".join(
        f"{label} {_number(values.get(field), unit)}"
        for field, (label, unit) in FIELDS.items()
        if field != "mass_g"
    )


def _format_moscow_time(iso_timestamp: str) -> str:
    timestamp = datetime.fromisoformat(iso_timestamp).astimezone(local_timezone())
    return timestamp.strftime("%d.%m.%Y в %H:%M МСК")


def _show_meal(prediction: dict) -> None:
    print(f"{prediction['product'] or 'Продукт не распознан'} · {_number(prediction['mass_g'], 'г')}")
    print(_nutrition(prediction))


def _show_daily_summary(summary: dict) -> None:
    day_label = date.fromisoformat(summary["date"]).strftime("%d.%m.%Y")
    print(f"\nИтого за {day_label} ({len(summary['entries'])} зап.) · {_nutrition(summary['totals'])}")
    if summary["targets"] is not None:
        print(f"Дневная цель · {_nutrition(summary['targets'])}")
        print(f"Остаток к цели · {_nutrition(summary['remaining'])}")


def _show_week(plan: dict) -> None:
    print("Дневные ориентиры · " + _nutrition(plan["daily_targets"]))
    if plan.get("excluded_foods"):
        print("Исключено по ответу · " + ", ".join(plan["excluded_foods"]))
    elif plan.get("excluded_notes"):
        print("Исключения из анкеты · " + plan["excluded_notes"])

    for fallback, day in zip(WEEKDAYS, plan["days"]):
        print(f"\n{WEEKDAY_NAMES[day.get('weekday', fallback)]}")
        for meal, label in MEALS.items():
            portions = ", ".join(f"{item['name']} ({item['mass_g']:g} г)" for item in day["meals"][meal])
            print(f"  {label} · {portions}")
            meal_totals = day.get("meal_totals", {}).get(meal)
            if meal_totals is not None:
                print(f"    {_nutrition(meal_totals)}")
        difference = round(day["difference_from_target"]["calories_kcal"])
        cal_status = "в пределах 10%" if day["within_calorie_tolerance"] else "вне допуска"
        print(f"  Итого за день · {_nutrition(day['totals'])} · {difference:+d} ккал к цели ({cal_status})")


def _select(title: str, options: dict[str, str]) -> str:
    print(title)
    for number, label in enumerate(options.values(), 1):
        print(f"  {number}. {label}")
    choices = {str(number): value for number, value in enumerate(options, 1)}
    while True:
        choice = input("Номер варианта > ").strip()
        if choice in choices:
            return choices[choice]
        print("Выбери номер из списка.")


def _read_int(prompt: str, *, min_value: int, max_value: int) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
        except ValueError:
            print(f"Введи целое число от {min_value} до {max_value}.")
            continue
        if min_value <= value <= max_value:
            return value
        print(f"Для расчета нужно значение от {min_value} до {max_value}.")


def _read_positive_float(prompt: str, label: str) -> float:
    while True:
        raw = input(prompt).strip().replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            print(f"{label} должен быть положительным числом.")
            continue
        if math.isfinite(value) and value > 0:
            return value
        print(f"{label} должен быть положительным числом.")


def _questionnaire() -> tuple[Questionnaire, dict[str, int]]:
    while True:
        age = _read_int("Возраст (лет) > ", min_value=19, max_value=78)
        height = _read_positive_float("Рост (см) > ", "Рост")
        weight = _read_positive_float("Вес (кг) > ", "Вес")
        sex = _select("Пол для расчета обмена", {"female": "Женский", "male": "Мужской"})
        goal = _select("Цель", {"lose": "Снизить вес", "maintain": "Поддерживать вес", "gain": "Набрать вес"})
        activity = _select("Общая активность с учетом тренировок", {
            "low": "В основном сидячий день",
            "light": "Легкая активность",
            "moderate": "Умеренные тренировки или активная работа",
            "high": "Высокая нагрузка",
        })
        answers = Questionnaire(
            age_years=age,
            sex=cast(Sex, sex),
            height_cm=height,
            weight_kg=weight,
            goal=cast(Goal, goal),
            activity=cast(Activity, activity),
        )
        try:
            return answers, daily_targets(answers)
        except ValueError as error:
            print(f"{error} Попробуй заполнить анкету заново.")


def _confirm(prompt: str) -> bool:
    return input(f"{prompt} [д/Н] > ").strip().lower() in {"д", "да", "y", "yes"}


def _prompt_with_default(prompt: str, saved: str) -> str:
    if not saved:
        return input(prompt).strip()
    raw = input(f"{prompt[:-2]} [сейчас: {saved}; Enter — оставить, - — очистить] > ").strip()
    if raw == "-":
        return ""
    return raw or saved


def _review_meal(draft: MealDraft, args: argparse.Namespace) -> None:
    while True:
        _show_meal(draft.prediction)
        has_name = draft.prediction["product"] is not None
        prompt = "[с]охранить, [и]справить, [Enter] завершить > " if has_name else "[и]справить, [Enter] завершить > "
        choice = input(prompt).strip().lower()
        if choice == "с":
            if not has_name:
                print("Сначала укажи название продукта через [и]справить.")
                continue
            save_prediction(args.user, draft.prediction, db_path=args.db)
            print("Прием пищи сохранен.")
            return
        if not choice:
            return
        if choice != "и":
            print("Выбери с, и или Enter." if has_name else "Выбери и или Enter.")
            continue

        edits: dict[str, str | float | None] = {}
        name = input("Название (Enter оставляет текущее) > ").strip()
        if name:
            edits["product"] = name
        try:
            for field, (label, unit) in FIELDS.items():
                value = input(f"{label}, {unit} (Enter оставить, - очистить) > ").strip()
                if value:
                    edits[field] = None if value == "-" else float(value.replace(",", "."))
            draft = draft.corrected(edits)
        except (ValueError, OverflowError) as error:
            print(f"Исправление не применено. {error}")


def _positive_grams(value: str) -> float:
    grams = float(value.replace(",", "."))
    if not math.isfinite(grams) or grams <= 0:
        raise ValueError("Введите положительную массу в граммах.")
    return grams


def _optional_grams(prompt: str) -> float | None:
    while True:
        value = input(prompt).strip()
        if not value:
            return None
        try:
            return _positive_grams(value)
        except ValueError:
            print("Введите положительную массу в граммах.")


def _parse_user_path(raw: str) -> Path:
    text = raw.strip()
    if os.name == "nt":
        text = text.strip("\"'")
    else:
        try:
            parts = shlex.split(text)
            if len(parts) == 1:
                text = parts[0]
        except ValueError:
            text = text.strip("\"'")
    if not text:
        raise ValueError("Укажи путь к файлу.")
    return Path(text)


def _run_add(args: argparse.Namespace) -> None:
    if args.photo is not None:
        kind, image, interactive = "photo", args.photo, False
    elif args.label is not None:
        kind, image, interactive = "label", args.label, False
    elif args.text is not None:
        kind, image, interactive = "text", None, False
    else:
        kind = _select("Как добавить блюдо?", {
            "photo": "По фото блюда",
            "label": "По фото этикетки",
            "text": "Текстом",
            "cancel": "Отмена",
        })
        image, interactive = None, True

    if kind == "cancel":
        return

    if kind == "text":
        description = args.text if args.text is not None else input("Что и сколько ты съел? > ")
        draft = describe_meal(description)
        if args.grams is not None:
            draft = draft.corrected({"mass_g": args.grams})
    else:
        if image is None:
            value = input("Путь к JPEG или PNG (Enter для отмены) > ").strip()
            if not value:
                return
            image = _parse_user_path(value)
        if kind == "photo":
            grams = _optional_grams("Масса блюда, г (Enter — если неизвестна) > ") if interactive and args.grams is None else args.grams
            draft = estimate_photo(image, mass_g=grams)
        else:
            label = read_label(image)
            for title, basis in (("На 100 г", label.per_100g), ("На порцию", label.per_serving)):
                if basis is not None:
                    mass = f" ({basis.mass_g:g} г)" if title == "На порцию" and basis.mass_g is not None else ""
                    print(f"{title}{mass} · {_nutrition(basis.nutrients)}")
            grams = args.grams
            if grams is None:
                grams = _optional_grams("Сколько съедено, г (Enter — оставить пустым) > ")
            draft, estimated_nutrients, _ = draft_from_label(label, grams)
            if estimated_nutrients:
                print("Приблизительная оценка по названию на 100 г · " + _nutrition(estimated_nutrients))
            print("Проверьте рассчитанные значения КБЖУ перед сохранением.")
    _review_meal(draft, args)


def _run_plan(args: argparse.Namespace) -> None:
    answers: Questionnaire | None = None
    if args.command == "week":
        profile = get_profile(args.user, db_path=args.db)
        targets = get_saved_targets(args.user, db_path=args.db)
        if targets is None:
            print("Сначала рассчитаем дневные цели КБЖУ.")
            answers, targets = _questionnaire()
        else:
            print("Используем сохраненные дневные цели · " + _nutrition(targets))

        saved_prefs = profile.food_preferences if profile else ""
        saved_excl = profile.food_exclusions if profile else ""
        preferences = _prompt_with_default(
            "Есть ли предпочтения в еде? Например, рыба и гречка (Enter — пропустить) > ",
            saved_prefs,
        )
        exclusions = _prompt_with_default(
            "Какие продукты исключить? Например, арахис (Enter — пропустить) > ",
            saved_excl,
        )
        payload = plan_week_from_targets(targets, food_preferences=preferences, food_exclusions=exclusions)
        _show_week(payload)
        if _confirm("Сохранить результат"):
            save_plan(args.user, "week", payload, db_path=args.db)
            if answers is not None:
                save_profile(args.user, replace(answers, food_preferences=preferences, food_exclusions=exclusions), db_path=args.db)
            elif profile is not None:
                update_profile_preferences(args.user, preferences, exclusions, db_path=args.db)
            print("Результат сохранен.")
    else:
        answers, targets = _questionnaire()
        payload = {"daily_targets": targets}
        print("Дневные ориентиры · " + _nutrition(targets))
        if _confirm("Сохранить результат"):
            save_plan(args.user, "targets", payload, db_path=args.db)
            existing = get_profile(args.user, db_path=args.db)
            if existing is not None:
                answers = replace(
                    answers,
                    food_preferences=existing.food_preferences,
                    food_exclusions=existing.food_exclusions,
                )
            save_profile(args.user, answers, db_path=args.db)
            print("Результат сохранен.")


def _run_today(args: argparse.Namespace) -> None:
    target_date = None
    if args.date:
        try:
            target_date = date.fromisoformat(args.date)
        except ValueError:
            raise ValueError("Укажи дату в формате ГГГГ-ММ-ДД, например 2026-12-03.") from None
    summary = get_daily_summary(args.user, target_date=target_date, db_path=args.db)
    if not summary["entries"]:
        day_label = date.fromisoformat(summary["date"]).strftime("%d.%m.%Y")
        print(f"За {day_label} записей пока нет.")
        if summary["targets"] is not None:
            print("Дневная цель · " + _nutrition(summary["targets"]))
        return
    for entry in summary["entries"]:
        print(_format_moscow_time(entry["created_at"]))
        _show_meal(entry)
    _show_daily_summary(summary)


def _run_plans(args: argparse.Namespace) -> None:
    plans = get_plans(args.user, db_path=args.db)
    if not plans:
        print("Сохраненных планов пока нет.")
        return

    summary = get_daily_summary(args.user, db_path=args.db)
    latest_target_plan = next((p for p in plans if p["kind"] == "targets"), None) or plans[0]
    if summary["targets"] is not None:
        print(f"{_format_moscow_time(latest_target_plan['created_at'])} · Текущие дневные цели")
        print(f"Цель на день · {_nutrition(summary['targets'])}")
        print(f"Съедено сегодня · {_nutrition(summary['totals'])}")
        print(f"Остаток к цели · {_nutrition(summary['remaining'])}")

    for plan in plans:
        if plan["kind"] == "week":
            print(f"\n{_format_moscow_time(plan['created_at'])} · Недельное меню")
            _show_week(plan["payload"])


def _demo() -> None:
    print("Демонстрация · тестовые данные, история временная.\n")
    prediction = validate_prediction({
        "product": "Гречка с курицей", "mass_g": 300, "calories_kcal": 375,
        "protein_g": 31, "fat_g": None, "carbs_g": 34,
    })
    with TemporaryDirectory() as folder:
        db = Path(folder) / "demo.sqlite3"
        save_prediction("demo", prediction, db_path=db)
        receipt, = get_history("demo", db_path=db)
        print("Пример записи в дневнике")
        _show_meal(receipt)

    answers = Questionnaire(30, "female", 168, 68, "maintain", "moderate", excluded_food_ids=("walnuts",))
    first_day = {
        "breakfast": [["oatmeal", 400], ["yogurt", 300], ["apple", 200]],
        "lunch": [["turkey_bulgur_bowl", 650]],
        "dinner": [["salmon_quinoa", 600], ["lentils", 150]],
    }
    second_day = {
        "breakfast": [["banana_peanut_oats", 410], ["cottage_cheese", 150]],
        "lunch": [["buckwheat_chicken_bowl", 550], ["beet_feta_salad", 150]],
        "dinner": [["tuna_pasta", 550], ["broccoli", 100]],
    }
    print("\nПример недельного меню")
    _show_week(plan_week(answers, respond=lambda _: {"days": [first_day, second_day] * 3 + [first_day]}))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FoodBalance · дневник питания и недельное меню")
    parser.add_argument("--user", default="local", help="профиль истории, по умолчанию local")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="путь к базе данных")
    commands = parser.add_subparsers(dest="command", metavar="команда")

    add = commands.add_parser("add", help="добавить блюдо по фото, этикетке или тексту")
    mode = add.add_mutually_exclusive_group()
    mode.add_argument("--photo", type=_parse_user_path, metavar="ФАЙЛ", help="оценить блюдо по фото (JPEG/PNG)")
    mode.add_argument("--label", type=_parse_user_path, metavar="ФАЙЛ", help="прочитать пищевую ценность с этикетки")
    mode.add_argument("--text", metavar="ОПИСАНИЕ", help="добавить блюдо по текстовому описанию")
    add.add_argument("--grams", type=_positive_grams, help="известная масса в граммах")

    today = commands.add_parser("today", help="показать записи и баланс КБЖУ за день")
    today.add_argument("--date", help="дата в формате ГГГГ-ММ-ДД (по умолчанию сегодня)")

    commands.add_parser("targets", help="пройти анкету и рассчитать дневные цели")
    commands.add_parser("week", help="составить меню на неделю по целям и предпочтениям")
    commands.add_parser("plans", help="показать сохраненные цели и меню")
    commands.add_parser("demo", help="посмотреть пример дневника и меню без API")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "add":
            _run_add(args)
        elif args.command == "today":
            _run_today(args)
        elif args.command in {"targets", "week"}:
            _run_plan(args)
        elif args.command == "plans":
            _run_plans(args)
        elif args.command == "demo":
            _demo()
        else:
            parser.print_help()
    except (KeyboardInterrupt, EOFError):
        print("\nДействие завершено.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        print(f"FoodBalance · {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
