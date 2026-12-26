"""Telegram keyboards and review cards. Callback payloads refer to a single draft version."""

from datetime import date

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, KeyboardButton, ReplyKeyboardMarkup

from app.display import MEALS, WEEKDAY_NAMES, format_nutrition, format_today
from app.drafts import draft_reply, format_pending_summary, missing_meal_info
from app.nutrition import NUTRIENTS
from app.portions import APPLE_SIZES, measures_for, product_id
from app.recognition import ESTIMATED_MASS_NOTE
from app.records import DailySummary, PendingMeal, WeekPlan

NAVIGATION = [["📔 Дневник", "📊 Прогресс"], ["🍽 Меню", "👤 Профиль"]]
HOME = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text=title) for title in row] for row in NAVIGATION],
    resize_keyboard=True, is_persistent=False, input_field_placeholder="Расскажи, что ты ел или как тренировался",
)
HELP = """Привет! Я FoodBalance 👋

Пришли фото еды или этикетки, расскажи о тренировке или спроси, сколько калорий осталось на сегодня.

Чтобы рассчитать цели, напиши о себе одним сообщением или открой «Профиль». Например, «Мне 28 лет, мужчина, 183 см, 85 кг. Хочу поддерживать вес, активность умеренная. Не люблю рыбу, аллергия на арахис»."""
PROFILE_STEPS = [
    ("Сколько тебе лет? Введи число от 18 до 78 или расскажи о себе одним сообщением.", ()),
    ("Выбери пол для расчёта обмена веществ.", ("Ж", "М")),
    ("Укажи рост в сантиметрах.", ()),
    ("Укажи вес в килограммах.", ()),
    ("Какая у тебя цель?", ("Снижение", "Поддержание", "Набор")),
    ("Какая у тебя обычная активность с учётом привычных тренировок?",
     ("Низкая", "Лёгкая", "Умеренная", "Высокая")),
    ("Что ты любишь или не любишь? Напиши, например, «люблю гречку, не люблю говядину».", ()),
    ("Какие продукты исключить из меню? Укажи аллергены и другие ограничения через запятую. "
     "Например, «арахис, молоко».", ()),
]


def buttons(*rows: list[tuple[str, str]]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=label, callback_data=data) for label, data in row] for row in rows
    ])


def profile_step(values: list[str], saved: str = "") -> tuple[str, InlineKeyboardMarkup]:
    step = len(values)
    prompt, choices = PROFILE_STEPS[step]
    if step >= 6:
        if saved:
            prompt += f"\n\nСейчас · {saved}\nНапиши новый список целиком или оставь прежний."
            choices = ("Оставить как есть", "Очистить")
        else:
            choices = ("Пропустить",)
    rows = [[(choice, f"step:{step}:{index}") for index, choice in enumerate(choices)]] if choices else []
    return f"Шаг {step + 1} из {len(PROFILE_STEPS)}\n{prompt}", buttons(*rows, [("Прервать анкету", "nav:home")])


def label_lines(draft: PendingMeal) -> list[str]:
    columns = draft.get("label_columns", {})
    if not columns:
        for basis in draft.get("bases", []):
            columns["per_100g" if basis["mass_g"] == 100 else "per_serving"] = basis
    lines = []
    for key, title in (("per_100g", "На 100 г"), ("per_serving", "На порцию")):
        column = columns.get(key)
        if column:
            if key == "per_serving" and column["mass_g"]:
                title += f" ({column['mass_g']:g} г)"
            lines.append(title + " · " + format_nutrition(column["nutrients"]))
    return lines


def label_prompt(draft: PendingMeal) -> str:
    column = draft.get("label_columns", {}).get("per_100g")
    if column:
        missing = [field for field in NUTRIENTS if column["nutrients"][field] is None]
        if len(missing) == 1:
            names = {"calories_kcal": "калории", "protein_g": "белки", "fat_g": "жиры", "carbs_g": "углеводы"}
            return f"Введи пропущенное значение на 100 г ({names[missing[0]]}) или все четыре числа."
    return "Введи четыре числа на 100 г в порядке ккал, белки, жиры, углеводы. Например, «350 12 6 62»."


def assumed_ingredient(draft: PendingMeal) -> dict | None:
    assumed = [item for item in draft.get("ingredients", []) if item.get("evidence") == "assumed"]
    return max(assumed, key=lambda value: value.get("calories_kcal") or 0, default=None)


def question(draft: PendingMeal) -> tuple[str, list[tuple[str, str]]] | None:
    if draft.get("clarified") or draft.get("is_label") or not draft.get("ingredients"):
        return None
    product = draft["payload"]["product"] or ""
    name = product.lower()
    other = draft.get("alternative")
    if "alternative" not in draft:
        # Older drafts kept the model's alternative in the uncertainty notes.
        other = next((n.partition(":")[2].strip().rstrip(".") for n in draft["notes"]
                      if n.startswith("Возможно:")), None)
    if other and other.casefold() != name:
        return "Что на фото?", [(product, "original"), (other, "alternative")]
    item = assumed_ingredient(draft)
    if item:
        return f"В составе есть «{item['name']}»?", [("Да", "yes"), ("Нет", "no")]
    return None


DAY_TITLES = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")
MEAL_ICONS = {"breakfast": "🍳", "lunch": "🥗", "dinner": "🍲"}


def menu_card(
    plan: WeekPlan, plan_id: str, index: int, *, draft: bool,
) -> tuple[str, InlineKeyboardMarkup]:
    days = plan["days"]
    if not 0 <= index < len(days) <= len(DAY_TITLES):
        raise ValueError("Этот день недоступен. Открой «Меню» ещё раз.")
    day = days[index]
    title = WEEKDAY_NAMES.get(day.get("weekday"), DAY_TITLES[index])
    lines = [f"📅 {title} · " + ("Черновик на неделю" if draft else "Меню на неделю")]
    for meal, name in MEALS.items():
        heading = f"\n{MEAL_ICONS[meal]} {name}"
        kcal = day.get("meal_totals", {}).get(meal, {}).get("calories_kcal")
        if kcal is not None:
            heading += f" · {round(kcal)} ккал"
        lines.append(heading)
        for item in day["meals"][meal]:
            lines.append(f"  • {item['name']} — {item['mass_g']:g} г")

    totals = day["totals"]
    target = plan["daily_targets"]["calories_kcal"]
    lines.append(f"\n🔥 За день · {round(totals['calories_kcal'])} из {round(target)} ккал")
    lines.append(format_nutrition(totals, NUTRIENTS[1:]))
    if day.get("within_calorie_tolerance") is False:
        lines.append("⚠️ Калорийность вне целевого диапазона. Проверь порции.")
    exclusions = plan.get("food_exclusions") or plan.get("excluded_notes") or ", ".join(plan.get("excluded_foods", []))
    if exclusions:
        lines.append(f"🚫 Исключения · {exclusions}")

    action = "preview_day" if draft else "saved_day"
    tabs = []
    for number, label in enumerate(DAY_TITLES[:len(days)]):
        if number == index:
            tabs.append((f"• {label} •", "current_day"))
        else:
            tabs.append((label, f"{action}:{plan_id}:{number}"))
    rows = [tabs[:4]]
    if tabs[4:]:
        rows.append(tabs[4:])
    if draft:
        rows.append([("Сохранить неделю", f"save:{plan_id}"), ("Отменить", f"cancel:{plan_id}")])
    else:
        rows.append([("Составить новое меню", "nav:plan")])
    return "\n".join(lines), buttons(*rows)


def diary_card(day: DailySummary) -> str:
    if not day["entries"] and not day["workouts"]:
        return "📔 " + format_today(day, show_ids=False)
    lines = ["📔 " + date.fromisoformat(day["date"]).strftime("%d.%m.%Y")]
    if day["entries"]:
        lines.append("\n🍽 Питание")
        for item in day["entries"]:
            kcal = item["calories_kcal"]
            energy = f"{round(kcal)} ккал" if kcal is not None else "ккал неизвестны"
            grams = f" · {item['mass_g']:g} г" if item["mass_g"] else ""
            lines.append(f"{item['product']}{grams} · {energy}")
    if day["workouts"]:
        lines.append("\n🏃 Тренировки")
        for workout in day["workouts"]:
            lines.append(f"{workout['activity_name']} · {workout['duration_min']:g} мин · "
                         f"≈ {round(workout['estimated_kcal'])} ккал")
    totals = day["totals"]
    if day["targets"]:
        budget = day["targets"]["calories_kcal"] + day["burned_kcal"]
        fraction = totals["calories_kcal"] / budget
        filled = min(10, round(10 * fraction))
        lines.append(f"\n🔥 {round(totals['calories_kcal'])} из {round(budget)} ккал")
        lines.append("▰" * filled + "▱" * (10 - filled) + f"  {fraction:.0%}")
        for field, name in zip(NUTRIENTS[1:], ("🥚 Белки", "🥑 Жиры", "🌾 Углеводы")):
            lines.append(f"{name} · {totals[field]:g} из {day['targets'][field]:g} г")
    else:
        lines.append("\n🔥 " + format_nutrition(totals))
    if any(day["missing_counts"].values()):
        lines.append("⚠️ У части записей неполные КБЖУ.")
    return "\n".join(lines)


def meal_card(draft: PendingMeal, view: str = "summary") -> tuple[str, InlineKeyboardMarkup]:
    meal = draft["payload"]
    draft_id = draft["draft_id"]
    label = draft.get("is_label")
    estimated = draft.get("mass_estimated", draft.get("source") == "Оценка по фото")
    rows = []
    lines = [meal["product"] or "Название пока неизвестно"]
    confidence = {"high": "высокая", "medium": "средняя", "low": "низкая"}.get(draft.get("confidence"))
    if not label and view == "details" and confidence:
        lines.append(f"Уверенность модели в названии · {confidence}")
    if label:
        lines += label_lines(draft)
    if meal["mass_g"] is not None:
        mass = f"{meal['mass_g']:g} г"
        if label:
            lines += [f"Твоя порция · {mass}", format_nutrition(meal)]
        else:
            energy = round(meal["calories_kcal"]) if meal["calories_kcal"] is not None else "—"
            lines.append(f"{'≈ ' if estimated else ''}{mass} · {energy} ккал")
            lines.append(format_nutrition(meal, NUTRIENTS[1:]))
    if view == "details" and draft.get("measure"):
        lines.append(draft["measure"])
    if label:
        if not draft.get("bases") or any(
            value is None for basis in draft.get("bases", []) for value in basis["nutrients"].values()
        ):
            lines.append("Пропуски отмечены знаком «—». Можно дописать цифры или переснять таблицу.")
        if view == "summary":
            lines.append(missing_meal_info(draft) or "Проверь порцию. Если нужно, напиши её вес в граммах.")
        else:
            if not meal["product"]:
                rows.append([("Указать название", f"name:{draft_id}")])
            rows.append([("Ввести КБЖУ", f"values:{draft_id}"), ("Переснять", f"rescan:{draft_id}")])
    else:
        prompt = question(draft)
        if view == "details":
            for item in draft.get("ingredients", []):
                grams = f" · {item['mass_g']:g} г" if item.get("mass_g") else ""
                assumed = " (предположительно)" if item.get("evidence") == "assumed" else ""
                lines.append(f"• {item['name']}{grams}{assumed}")
            lines.extend(n for n in draft["notes"] if n != ESTIMATED_MASS_NOTE and n != draft.get("measure")
                         and not n.startswith(("Возможно:", "Предполагаемые компоненты")))
            if prompt and prompt[1][0][1] == "yes":
                rows.append([("Убрать из расчёта", f"no:{draft_id}")])
                lines.append(f"Можно убрать «{assumed_ingredient(draft)['name']}».")
            elif prompt:
                lines.append("Другой вариант · " + prompt[1][1][0])
                rows.append([("Выбрать другой вариант", f"alternative:{draft_id}")])
        elif view == "options":
            lines.append("\nНапиши, что изменить, например «без сыра» или «вместо какао был раф».")
            rows.append([("Изменить блюдо / уточнить состав", f"edit:{draft_id}")])
            rows.append([("Добавить отдельное блюдо или напиток", f"append:{draft_id}")])
        elif prompt and prompt[1][0][1] == "original" and confidence == "низкая":
            lines.append("\nНе уверен, что на фото. Выбери вариант или напиши свой.")
            rows.extend([[(title, f"{action}:{draft_id}")] for title, action in prompt[1]])
            rows.append([("Не знаю", f"unknown:{draft_id}"), ("Отменить", f"cancel:{draft_id}")])
            return "\n".join(lines), buttons(*rows)
        elif prompt and prompt[1][0][1] == "original" and confidence == "средняя":
            lines.append(f"\nВозможно, это {prompt[1][1][0]}. Напиши, если нужно исправить.")
        else:
            assumed = assumed_ingredient(draft)
            if assumed and not draft.get("clarified"):
                lines.append(f"\nВ расчёте есть «{assumed['name']}». Если его не было, напиши об этом.")
            elif not meal["mass_g"]:
                lines.append("\nСколько ты съел? Напиши вес в граммах.")
            else:
                lines.append("\nЗаписать? Можно сразу написать, что исправить.")
    queue = draft.get("queue", [])
    if queue:
        lines.append("\nДалее · " + ", ".join(
            (item["payload"]["product"] or "Без названия") if item["kind"] == "meal" else format_pending_summary(item)
            for item in queue
        ))
    if view == "summary":
        actions = [("Изменить", f"options:{draft_id}"), ("Отменить", f"cancel:{draft_id}")]
        if not missing_meal_info(draft):
            actions.insert(0, ("Сохранить", f"save:{draft_id}"))
        rows.append(actions)
        notes = [note for note in draft["notes"] if note != ESTIMATED_MASS_NOTE]
        if not label and (confidence or draft.get("ingredients") or notes or draft.get("measure")):
            rows.append([("Подробнее", f"details:{draft_id}")])
        return "\n".join(lines), buttons(*rows)
    if view == "options":
        weight = [("Уточнить вес" if meal["mass_g"] else "Указать вес", f"weight:{draft_id}")]
        if estimated and meal["mass_g"] is not None and not draft.get("weight_accepted"):
            weight.append(("Оставить оценку", f"keep:{draft_id}"))
        rows.append(weight)
        serving = draft.get("label_columns", {}).get("per_serving")
        if label and serving and serving.get("mass_g"):
            rows.append([(f"1 порция · {serving['mass_g']:g} г", f"serving:{draft_id}")])
    rows.append([("Назад", f"summary:{draft_id}")])
    return "\n".join(lines), buttons(*rows)


def weight_prompt(draft: PendingMeal) -> tuple[str, InlineKeyboardMarkup]:
    product = draft["payload"]["product"] or ""
    draft_id = draft["draft_id"]
    lines = ["Введи вес в граммах, например «150 г», или долю упаковки: «половина упаковки 200 г»."]
    rows = []
    units = measures_for(product)
    if product_id(product) == "apple":
        rows.append([(f"{title.capitalize()} · {grams} г", f"apple{grams}:{draft_id}")
                     for title, grams in APPLE_SIZES.items()])
    if units:
        example = "2 шт" if "штука" in units else "полчашки" if "чашка" in units else "2 ст. л."
        lines.append(f"Можно указать количество, например «{example}», или выбрать одну меру. Вес приблизительный.")
        for index, (unit, grams) in enumerate(units.items()):
            rows.append([(f"1 {unit} · ≈ {grams} г", f"unit{index}:{draft_id}")])
    return "\n".join(lines), buttons(*rows, [("К черновику", "nav:draft")])


def review(text: str, draft: PendingMeal) -> tuple[str, InlineKeyboardMarkup]:
    card, keyboard = meal_card(draft)
    summary = format_pending_summary(draft)
    if text == draft_reply(draft):
        return card, keyboard
    if text.startswith(draft_reply(draft) + " Далее: "):
        return card, keyboard
    if summary in text:
        text = text.replace(draft_reply(draft), "").strip().removesuffix(" Далее:")
    return (text + "\n\n" if text else "") + card, keyboard
