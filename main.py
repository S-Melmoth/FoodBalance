"""Terminal interface for FoodBalance."""

import argparse
import math
import os
import shlex
import sqlite3
import sys
from collections.abc import Mapping
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from app import (
    Questionnaire,
    cancel_pending_action,
    chat_turn,
    clear_chat_session,
    confirm_pending_action,
    daily_targets,
    delete_plan,
    delete_weight,
    describe_meal,
    format_pending_summary,
    get_daily_summary,
    get_history,
    get_pending_action,
    get_period_stats,
    get_plans,
    get_profile,
    get_weight_history,
    plan_week,
    read_label,
    save_prediction,
    save_weight,
)
from app.drafts import (
    Draft,
    entry_change,
    missing_meal_info,
    preference_change,
    save_preferences,
    save_targets,
    save_week,
)
from app.history import DB_PATH, apply_entry_change, get_saved_targets, local_timezone, transaction
from app.nutrition import Activity, Goal, Sex
from app.planning import WEEKDAYS, merge_exclusions, plan_week_from_targets
from app.recognition import (
    MealDraft,
    draft_from_label,
    estimate_photo,
    validate_prediction,
)
from app.records import DailySummary, Prediction, WeekPlan
from app.workouts import WORKOUT_KINDS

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


def _nutrition(values: Mapping) -> str:
    return " · ".join(
        f"{label} {_number(values.get(field), unit)}"
        for field, (label, unit) in FIELDS.items()
        if field != "mass_g"
    )


def _format_moscow_time(iso_timestamp: str) -> str:
    timestamp = datetime.fromisoformat(iso_timestamp).astimezone(local_timezone())
    return timestamp.strftime("%d.%m.%Y в %H:%M МСК")


def _show_meal(prediction: Prediction) -> None:
    print(f"{prediction['product'] or 'Продукт не распознан'} · {_number(prediction['mass_g'], 'г')}")
    print(_nutrition(prediction))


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


def _show_daily_summary(summary: DailySummary) -> None:
    day_label = date.fromisoformat(summary["date"]).strftime("%d.%m.%Y")
    count = len(summary["entries"])
    print(f"\nИтого за {day_label} ({count} {_plural(count, 'блюдо', 'блюда', 'блюд')}) · {_nutrition(summary['totals'])}")
    warning = _missing_warning(summary.get("missing_counts"))
    if warning:
        print(warning)
    workouts = summary.get("workouts") or []
    burned = float(summary.get("burned_kcal") or 0.0)
    if workouts:
        count = len(workouts)
        label = _plural(count, "тренировка", "тренировки", "тренировок")
        print(f"Тренировки ({count} {label}) · сожжено ~{round(burned)} ккал")
    if summary["targets"] is not None and summary["remaining"] is not None:
        print(f"Дневная цель · {_nutrition(summary['targets'])}")
        if workouts:
            print(f"Остаток к цели (с учетом дополнительных тренировок) · {_nutrition(summary['remaining'])}")
        else:
            print(f"Остаток к цели · {_nutrition(summary['remaining'])}")


def _show_week(plan: WeekPlan) -> None:
    print("Дневные ориентиры · " + _nutrition(plan["daily_targets"]))
    if plan.get("excluded_foods"):
        print("Исключено · " + ", ".join(plan["excluded_foods"]))
    elif plan.get("excluded_notes"):
        print("Исключения из анкеты · " + plan["excluded_notes"])

    for fallback, day in zip(WEEKDAYS, plan["days"], strict=False):
        print(f"\n{WEEKDAY_NAMES[day.get('weekday', fallback)]}")
        for meal, label in MEALS.items():
            portions = ", ".join(f"{item['name']} ({item['mass_g']:g} г)" for item in day["meals"][meal])
            print(f"  {label} · {portions}")
            meal_totals = day.get("meal_totals", {}).get(meal)
            if meal_totals is not None:
                print(f"    {_nutrition(meal_totals)}")
        difference = round(day["difference_from_target"]["calories_kcal"])
        print(f"  Итого за день · {_nutrition(day['totals'])} · {difference:+d} ккал к цели")
        if day.get("within_calorie_tolerance") is False:
            print("  Калорийность вне целевого диапазона. Проверь порции.")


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
        age = _read_int("Возраст (лет) > ", min_value=18, max_value=78)
        height = _read_positive_float("Рост (см) > ", "Рост")
        weight = _read_positive_float("Вес (кг) > ", "Вес")
        sex = _select("Пол для расчета обмена", {"female": "Женский", "male": "Мужской"})
        goal = _select("Цель", {"lose": "Снизить вес", "maintain": "Поддерживать вес", "gain": "Набрать вес"})
        activity = _select("Обычная активность с привычными тренировками. В дневник добавляй только нагрузку сверх привычной", {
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
    if saved:
        prompt = f"{prompt} [сейчас: {saved}, Enter — оставить, - — очистить]"
    raw = input(f"{prompt} > ").strip()
    if raw == "-":
        return ""
    return raw or saved


def _review_meal(draft: MealDraft, args: argparse.Namespace, *, more: bool = False) -> None:
    while True:
        _show_meal(draft.prediction)
        has_name = draft.prediction["product"] is not None
        enter = "пропустить" if more else "завершить"
        prompt = f"[и]справить, [Enter] {enter} > "
        if has_name:
            prompt = "[с]охранить, " + prompt
        choice = input(prompt).strip().lower()
        if choice == "с":
            if not has_name:
                print("Сначала укажи название продукта через [и]справить.")
                continue
            if draft.prediction["mass_g"] is None and draft.prediction["calories_kcal"] is None:
                grams = _optional_grams("Укажи массу для расчета, г (Enter — вернуться) > ")
                if grams is not None:
                    draft = draft.corrected({"mass_g": grams})
                continue
            bases = [asdict(basis) for basis in draft.bases] if draft.bases else None
            save_prediction(args.user, draft.prediction, bases=bases, db_path=args.db)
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


def _positive_float(value: str, message: str = "Введи положительное число.") -> float:
    number = float(value.replace(",", "."))
    if not math.isfinite(number) or number <= 0:
        raise ValueError(message)
    return number


def _positive_grams(value: str) -> float:
    return _positive_float(value, "Введи положительную массу в граммах.")


def _optional_grams(prompt: str) -> float | None:
    while True:
        value = input(prompt).strip()
        if not value:
            return None
        try:
            return _positive_grams(value)
        except ValueError:
            print("Введи положительную массу в граммах.")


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


def _label_draft(image: Path, grams: float | None, note: str) -> MealDraft:
    label = read_label(image, note=note) if note else read_label(image)
    if label.per_100g:
        print("На 100 г · " + _nutrition(label.per_100g.nutrients))
    if label.per_serving:
        mass = label.per_serving.mass_g
        portion = f" ({mass:g} г)" if mass is not None else ""
        print(f"На порцию{portion} · " + _nutrition(label.per_serving.nutrients))
    if grams is None:
        grams = _optional_grams("Сколько съедено, г (Enter — использовать порцию с этикетки, если есть) > ")
    draft, estimate, _ = draft_from_label(label, grams)
    if estimate:
        print("По названию (ориентировочно) на 100 г · " + _nutrition(estimate))
    if not draft.notes:
        print("Проверь рассчитанные значения КБЖУ перед сохранением.")
    return draft


def _read_meal(args: argparse.Namespace) -> MealDraft | None:
    if args.photo is not None:
        kind = "photo"
    elif args.label is not None:
        kind = "label"
    elif args.text is not None:
        kind = "text"
    else:
        kind = _select("Как добавить блюдо?", {
            "photo": "По фото блюда",
            "label": "По фото этикетки",
            "text": "Текстом",
            "cancel": "Отмена",
        })
    if kind == "cancel":
        return None
    if kind == "text":
        description = args.text if args.text is not None else input("Что и сколько ты съел? > ")
        return describe_meal(description).with_portion_mass(args.grams)

    image = args.photo or args.label
    if image is None:
        value = input("Путь к JPEG или PNG (Enter для отмены) > ").strip()
        if not value:
            return None
        image = _parse_user_path(value)
    if kind == "label":
        return _label_draft(image, args.grams, args.note)
    grams = args.grams
    if args.photo is None and grams is None:
        grams = _optional_grams("Масса блюда, г (Enter — если неизвестна) > ")
    extra = {"note": args.note} if args.note else {}
    return estimate_photo(image, mass_g=grams, **extra)


def _run_add(args: argparse.Namespace) -> None:
    draft = _read_meal(args)
    if draft is None:
        return
    for index, item in enumerate((draft, *draft.additional), 1):
        if draft.additional:
            print(f"Позиция {index} из {1 + len(draft.additional)}")
        for note in item.notes:
            print(note)
        _review_meal(item, args, more=index <= len(draft.additional))


def _run_targets(args: argparse.Namespace) -> None:
    answers, targets = _questionnaire()
    print("Дневные ориентиры · " + _nutrition(targets))
    if _confirm("Сохранить результат"):
        with transaction(args.db) as db:
            save_targets(db, args.user, answers)
        print("Результат сохранен.")


def _run_preferences(args: argparse.Namespace) -> None:
    profile = get_profile(args.user, db_path=args.db)
    if not profile:
        raise ValueError("Сначала заполни анкету командой python main.py targets.")
    preferences = _prompt_with_default("Предпочтения в еде", profile.food_preferences)
    exclusions = _prompt_with_default("Постоянные исключения", profile.food_exclusions)
    if (preferences, exclusions) == (profile.food_preferences, profile.food_exclusions):
        print("Настройки не изменились.")
        return
    draft = preference_change(profile, preferences, exclusions)
    print(format_pending_summary(draft))
    if not _confirm("Использовать для следующих меню"):
        return
    with transaction(args.db) as db:
        save_preferences(db, args.user, draft["payload"])
    print("Настройки сохранены.")


def _run_week(args: argparse.Namespace) -> None:
    answers = None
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
        "Есть ли предпочтения в еде? Например, рыба и гречка",
        saved_prefs,
    )
    if saved_excl:
        print(f"Исключения профиля: {saved_excl}")
    extra = input("Что дополнительно исключить на эту неделю? (Enter — пропустить) > ")
    exclusions = merge_exclusions(saved_excl, extra)
    payload = plan_week_from_targets(targets, food_preferences=preferences, food_exclusions=exclusions)
    _show_week(payload)
    if not _confirm("Сохранить меню и анкету" if answers else "Сохранить меню"):
        return
    plan: WeekPlan = {**payload, "food_preferences": preferences, "food_exclusions": exclusions}
    with transaction(args.db) as db:
        if answers is not None:
            if get_saved_targets(args.user, db_path=db) is not None:
                raise ValueError("Цели изменились. Составь меню заново.")
            save_targets(db, args.user, answers)
        save_week(db, args.user, plan)
    print("Результат сохранен.")


def _run_today(args: argparse.Namespace) -> None:
    target_date = None
    if args.date:
        try:
            target_date = date.fromisoformat(args.date)
        except ValueError:
            raise ValueError("Укажи дату в формате ГГГГ-ММ-ДД, например 2026-12-03.") from None
    summary = get_daily_summary(args.user, target_date=target_date, db_path=args.db)
    workouts = summary.get("workouts") or []
    if not summary["entries"] and not workouts:
        day_label = date.fromisoformat(summary["date"]).strftime("%d.%m.%Y")
        print(f"За {day_label} записей пока нет.")
        if summary["targets"] is not None:
            print("Дневная цель · " + _nutrition(summary["targets"]))
        return
    for entry in summary["entries"]:
        print(_format_moscow_time(entry["created_at"]))
        _show_meal(entry)
        if "entry_id" in entry:
            print("ID:", entry["entry_id"])
    for workout in workouts:
        print("ID:", workout["workout_id"])
        kind_label = WORKOUT_KINDS.get(workout["kind"], workout["kind"])
        print(
            f"{_format_moscow_time(workout['created_at'])} · {kind_label}: "
            f"{workout['activity_name']} · {workout['duration_min']:g} мин · ~{round(workout['estimated_kcal'])} ккал"
        )
    _show_daily_summary(summary)


def _run_weight(args: argparse.Namespace) -> None:
    if args.delete:
        if args.kg is not None:
            raise ValueError("Укажи либо новый вес, либо --delete.")
        if not delete_weight(args.user, args.delete, db_path=args.db):
            raise ValueError("Запись веса за эту дату не найдена.")
        day_label = date.fromisoformat(args.delete).strftime("%d.%m.%Y")
        print(f"Запись веса за {day_label} удалена.")
        return
    if args.kg is not None:
        entry = save_weight(args.user, args.kg, entry_date=args.date, db_path=args.db)
        day_label = date.fromisoformat(entry["entry_date"]).strftime("%d.%m.%Y")
        print(f"Вес за {day_label} сохранен: {entry['weight_kg']:g} кг.")
        print("Вес в анкете и дневные цели не изменились. Обновить их можно командой targets.")
        return
    rows = get_weight_history(args.user, limit=30, db_path=args.db)
    if not rows:
        print("Записей веса пока нет.")
        return
    for row in rows:
        day_label = date.fromisoformat(row["entry_date"]).strftime("%d.%m.%Y")
        print(f"{day_label} · {row['weight_kg']:g} кг")


def _run_stats(args: argparse.Namespace) -> None:
    stats = get_period_stats(args.user, days=args.days, db_path=args.db)
    start_label = date.fromisoformat(stats["start_date"]).strftime("%d.%m.%Y")
    end_label = date.fromisoformat(stats["end_date"]).strftime("%d.%m.%Y")
    print(f"Статистика за {stats['days_count']} дн. ({start_label} — {end_label})")
    print(
        f"Дней с записями: {stats['logged_days']} из {stats['days_count']} · "
        f"Тренировок: {stats['total_workouts']} · Сожжено: ~{round(stats['total_burned_kcal'])} ккал"
    )
    print("Среднее в день (по заполненным дням) · " + _nutrition(stats["averages"]))
    if stats["targets"] is not None:
        print("Дневная цель · " + _nutrition(stats["targets"]))
    for day in reversed(stats["days"]):
        if not day["entries_count"] and not day["workouts_count"]:
            continue
        day_label = date.fromisoformat(day["date"]).strftime("%d.%m")
        kcal = f"{round(day['totals']['calories_kcal'])} ккал" if day["entries_count"] else "—"
        miss = " *" if day["missing_counts"]["calories_kcal"] else ""
        wk = f" · тренировки −{round(day['burned_kcal'])} ккал" if day["burned_kcal"] else ""
        print(f"  {day_label} · {kcal}{miss}{wk}")
    if any(d["missing_counts"]["calories_kcal"] for d in stats["days"]):
        print("* В этот день есть блюда без указанной калорийности.")


def _parse_chat_attachment(raw: str) -> tuple[str, Path, float | None, str]:
    tokens = shlex.split(raw) if os.name != "nt" else raw.split()
    cmd = tokens[0].lower()
    image_kind = "photo" if cmd == "/photo" else "label"
    if len(tokens) < 2:
        raise ValueError(f"Укажи путь к файлу: {cmd} <путь> [граммы]")
    image_path = _parse_user_path(tokens[1])
    words = tokens[2:]
    grams = None
    if words:
        try:
            float(words[0].replace(",", "."))
        except ValueError:
            pass  # A caption can start immediately after the path.
        else:
            grams = _positive_grams(words.pop(0))
    return image_kind, image_path, grams, " ".join(words)


def _show_pending(pending: Draft | None, reply: str = "") -> None:
    if not pending:
        return
    summary = format_pending_summary(pending)
    if summary not in reply:
        print("Черновик: " + summary)
    if pending["kind"] == "week_plan":
        _show_week(pending["payload"])
    question = missing_meal_info(pending)
    if question:
        if question not in reply:
            print(question)
        print("Чтобы пропустить запись, введи /cancel.")
    else:
        print("Подтверди командой /confirm (или «да») или отмени командой /cancel.")


def _run_chat(args: argparse.Namespace) -> None:
    session_id = args.session
    print("FoodBalance · Помогу с дневником, меню и тренировками")
    print("Команды: /photo <путь> [г] [комментарий], /label <путь> [г] [комментарий], /confirm, /cancel, /clear, /exit")
    pending = get_pending_action(args.user, session_id=session_id, db_path=args.db)
    _show_pending(pending)

    while True:
        try:
            raw = input("Ты > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nЧат завершен.")
            return
        if not raw:
            continue
        cmd = raw.split()[0].lower()
        if cmd in {"/exit", "/quit", "выход"}:
            return
        if cmd == "/clear":
            pending = None
            clear_chat_session(args.user, session_id=session_id, db_path=args.db)
            print("История чата очищена.")
            continue
        if cmd in {"/confirm", "/cancel", "отмена"} or (pending and raw.lower() in {"да", "подтверждаю"}):
            if not pending:
                print("Бот > Нет активного черновика.")
                continue
            finish = cancel_pending_action if cmd in {"/cancel", "отмена"} else confirm_pending_action
            try:
                res = finish(args.user, session_id=session_id, draft_id=pending["draft_id"], db_path=args.db)
                pending = res.get("pending_action")
                print(f"Бот > {res['summary']}")
                _show_pending(pending, res["summary"])
            except ValueError as error:
                print(f"FoodBalance · {error}")
                pending = get_pending_action(args.user, session_id=session_id, db_path=args.db)
                _show_pending(pending)
            continue

        try:
            text = raw
            kind = path = grams = None
            if cmd in {"/photo", "/label"}:
                kind, path, grams, text = _parse_chat_attachment(raw)
            result = chat_turn(
                args.user, text, session_id=session_id, db_path=args.db,
                image_kind=kind, image_path=path, grams=grams,
            )
        except (RuntimeError, ValueError, OSError) as error:
            print(f"FoodBalance · {error}")
            pending = get_pending_action(args.user, session_id=session_id, db_path=args.db)
            _show_pending(pending)
            continue
        print(f"Бот > {result['reply']}")
        pending = result["pending_action"]
        _show_pending(pending, result["reply"])


def _run_plans(args: argparse.Namespace) -> None:
    plans = get_plans(args.user, db_path=args.db)
    if not plans:
        print("Сохраненных планов пока нет.")
        return

    summary = get_daily_summary(args.user, db_path=args.db)
    latest_target_plan = next((p for p in plans if p["kind"] == "targets"), None) or plans[0]
    if summary["targets"] is not None and summary["remaining"] is not None:
        print(f"{_format_moscow_time(latest_target_plan['created_at'])} · Текущие дневные цели")
        print(f"Цель на день · {_nutrition(summary['targets'])}")
        print(f"Съедено сегодня · {_nutrition(summary['totals'])}")
        if summary["burned_kcal"]:
            print(f"Остаток к цели (с учётом тренировок) · {_nutrition(summary['remaining'])}")
        else:
            print(f"Остаток к цели · {_nutrition(summary['remaining'])}")

    for plan in plans:
        if plan["kind"] == "week":
            print(f"\n{_format_moscow_time(plan['created_at'])} · Недельное меню")
            if "plan_id" in plan:
                print("ID:", plan["plan_id"])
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
    add.add_argument("--note", default="", help="дополнительное уточнение к фото или этикетке")

    for action in ("edit", "delete"):
        command = commands.add_parser(action, help="изменить количество" if action == "edit" else "удалить запись")
        choices = ("meal", "workout") if action == "edit" else ("meal", "workout", "plan")
        command.add_argument("kind", choices=choices)
        command.add_argument("entry_id")
        if action == "edit":
            command.add_argument("amount", type=_positive_float, help="новая масса в граммах или время в минутах")

    today = commands.add_parser("today", help="показать записи и баланс КБЖУ за день")
    today.add_argument("--date", help="дата в формате ГГГГ-ММ-ДД (по умолчанию сегодня)")

    stats = commands.add_parser("stats", help="показать статистику питания и тренировок за период")
    stats.add_argument("--days", type=int, choices=(7, 30), default=7, help="период: 7 или 30 дней")

    weight = commands.add_parser("weight", help="записать, удалить или посмотреть динамику веса")
    weight.add_argument("kg", nargs="?", type=_positive_float, help="вес в кг (если не указан — показать историю)")
    weight.add_argument("--date", help="дата в формате ГГГГ-ММ-ДД (по умолчанию сегодня)")
    weight.add_argument("--delete", metavar="ДАТА", help="удалить запись веса за дату ГГГГ-ММ-ДД")

    chat = commands.add_parser("chat", help="диалог с агентом по питанию и тренировкам")
    chat.add_argument("--session", default="default", help="идентификатор сессии чата")
    commands.add_parser("targets", help="пройти анкету и рассчитать дневные цели")
    commands.add_parser("preferences", help="изменить предпочтения и постоянные исключения профиля")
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
        elif args.command == "delete" and args.kind == "plan":
            plan = next((p for p in get_plans(args.user, db_path=args.db) if p["plan_id"] == args.entry_id and p["kind"] == "week"), None)
            if plan is None:
                raise ValueError("Недельное меню не найдено.")
            kcal = plan["payload"].get("daily_targets", {}).get("calories_kcal", "—")
            if _confirm(f"Удалить недельное меню (цель {kcal} ккал/день)?"):
                delete_plan(args.user, args.entry_id, db_path=args.db)
                print("Готово.")
        elif args.command in ("edit", "delete"):
            change = entry_change(args.user, args.kind, args.entry_id, args.command,
                                  getattr(args, "amount", None), db_path=args.db)
            if _confirm(format_pending_summary(change)):
                with transaction(args.db) as db:
                    apply_entry_change(db, args.user, change["payload"])
                print("Готово.")
        elif args.command == "today":
            _run_today(args)
        elif args.command == "stats":
            _run_stats(args)
        elif args.command == "weight":
            _run_weight(args)
        elif args.command == "chat":
            _run_chat(args)
        elif args.command == "targets":
            _run_targets(args)
        elif args.command == "preferences":
            _run_preferences(args)
        elif args.command == "week":
            _run_week(args)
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
