"""Telegram front end for the FoodBalance dialog agent."""

import asyncio
from contextlib import suppress
from datetime import date, datetime
import json
import logging
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message
from aiogram.utils.token import TokenValidationError

from app import (
    cancel_pending_action, chat_turn, confirm_pending_action, get_daily_summary, get_pending_action,
    get_period_stats, get_plans, get_profile,
)
from app.agent import ChatResult, week_menu_request
from app.display import format_moscow_time, format_nutrition, format_remaining, format_stats
from app.drafts import draft_reply, format_pending_summary
from app.guardrails import check_input, check_output
from app.history import (
    DB_PATH, OnSaved, append_chat_message, diary_entry, get_saved_targets, local_timezone, set_pending_action, transaction,
)
from app.planning import merge_exclusions
from app.portions import APPLE_SIZES, measures_for, product_id, weight_arguments
from app.recognition import MAX_IMAGE_BYTES
from app.records import Draft
from app.references import WORKOUT_ACTIVITIES
from app.tools import READ_TOOLS, ToolContext, execute_tool
from app.workouts import gym_session, parse_workout, requested_activity
from telegram_queue import Inbox
from telegram_ui import (
    HOME, HELP, PROFILE_STEPS, assumed_ingredient, buttons, diary_card, label_prompt, meal_card, menu_card,
    profile_step, question, review, weight_prompt,
)

NAV = {
    "📔 Дневник": "today", "📊 Прогресс": "stats", "🍽 Меню": "menu", "👤 Профиль": "profile",
    "прогресс": "stats", "покажи дневник": "today", "покажи черновик": "draft",
    "покажи меню": "menu", "покажи профиль": "profile", "открой дневник": "today",
    "Добавить еду": "food", "Этикетка": "label", "Дневник": "today", "Статистика": "stats",
    "Меню": "menu", "Профиль": "profile", "Черновик": "draft", "Помощь": "home",
}
NAV = {key.casefold(): page for key, page in NAV.items()}
PROFILE_HELP = ("Расскажи о себе одним сообщением или заполни анкету по шагам. "
                "Мне нужны возраст, пол, рост, вес, цель и обычная активность. "
                "Можешь сразу указать предпочтения и аллергены.")
SEXES = {"ж": "female", "м": "male"}
GOALS = {"снижение": "lose", "поддержание": "maintain", "набор": "gain"}
ACTIVITIES = {"низкая": "low", "легкая": "light", "умеренная": "moderate", "высокая": "high"}
ERROR = "Не удалось обработать запрос. Напиши «Покажи черновик» и попробуй ещё раз."
ACTIONS = {"save": confirm_pending_action, "cancel": cancel_pending_action}
TEXT_ACTIONS = {"да, сохраняй": "save", "да сохраняй": "save", "сохрани": "save", "сохраняй": "save",
                "запиши": "save", "да, запиши": "save", "всё верно": "save", "все верно": "save",
                "не сохраняй": "cancel", "отмени запись": "cancel", "да": "save", "подтверждаю": "save", "/confirm": "save",
                "отмена": "cancel", "отмени": "cancel", "нет": "cancel", "/cancel": "cancel"}


def profile_reply(
    user: str, values: str, db_path: Path, on_saved: OnSaved | None, *, food: list[str] | None = None,
) -> tuple[str, Draft | None]:
    if not values:
        profile = get_profile(user, db_path=db_path)
        if profile is None:
            return PROFILE_HELP, None
        targets = get_saved_targets(user, db_path=db_path)
        goal = next(title for title, code in GOALS.items() if code == profile.goal)
        activity = next(title for title, code in ACTIVITIES.items() if code == profile.activity)
        text = (f"👤 Профиль · {profile.age_years} лет\n"
                f"📏 {profile.height_cm:g} см · ⚖️ {profile.weight_kg:g} кг\n"
                f"🎯 Цель · {goal}\n🏃 Активность · {activity}")
        if targets:
            text += f"\n\n🔥 Дневная цель · {targets['calories_kcal']} ккал\n" + format_nutrition(
                targets, ("protein_g", "fat_g", "carbs_g"),
            )
        if profile.food_preferences:
            text += "\n\n💚 Предпочтения · " + profile.food_preferences
        if profile.food_exclusions:
            text += "\n🚫 Постоянные исключения · " + profile.food_exclusions
        return text, None

    checked = check_input(values)
    if not checked.allowed:
        return checked.text, None
    try:
        age, sex, height, weight, goal, activity = checked.text.lower().replace(",", ".").split()
        args = {
            "age_years": int(age),
            "sex": SEXES[sex],
            "height_cm": float(height),
            "weight_kg": float(weight),
            "goal": GOALS[goal],
            "activity": ACTIVITIES[activity.replace("ё", "е")],
        }
    except (ValueError, KeyError):
        return PROFILE_HELP, None

    if food is not None:
        preferences, exclusions = food
        if preferences:
            args["food_preferences"] = preferences
        if exclusions:
            args["food_exclusions"] = exclusions

    with transaction(db_path) as db:
        pending = get_pending_action(user, db_path=db)
        if pending:
            return "Сначала проверь текущий черновик.", None
        ctx = ToolContext(user, db, None, None, None, from_profile_form=food is not None)
        _, draft = execute_tool("calculate_targets", args, ctx, None)
        profile = draft["payload"]["profile"]
        reply = (
            f"👤 {age} лет · {sex} · {height} см · {weight} кг\n"
            f"🎯 Цель · {goal} · 🏃 Активность · {activity}\n\n"
            f"🔥 Дневные цели\n{format_nutrition(draft['payload']['daily_targets'])}\n\n"
            f"💚 Предпочтения · {profile['food_preferences'] or 'нет'}\n"
            f"🚫 Исключения · {profile['food_exclusions'] or 'нет'}\n\n"
            "Проверь данные и сохрани профиль."
        )
        set_pending_action(user, draft, db_path=db)
        append_chat_message(user, "user", "Анкета · " + checked.text + " " + " ".join(food or []), db_path=db)
        db.execute("DELETE FROM telegram_input WHERE user_id = ?", (user,))
        append_chat_message(user, "assistant", reply, db_path=db)
        if on_saved:
            on_saved(db, reply)
        return reply, draft


def get_input(user: str, db_path: Path) -> tuple[str, str | None, list[str]]:
    with transaction(db_path) as db:
        row = db.execute("SELECT mode, draft_id, answers FROM telegram_input WHERE user_id = ?", (user,)).fetchone()
        return (row["mode"], row["draft_id"], json.loads(row["answers"])) if row else ("", None, [])


def set_input(
    user: str, db_path: Path, mode: str = "", draft_id: str | None = None, answers: list[str] | None = None,
) -> None:
    with transaction(db_path) as db:
        if mode:
            db.execute(
                "INSERT OR REPLACE INTO telegram_input (user_id, mode, draft_id, answers) VALUES (?, ?, ?, ?)",
                (user, mode, draft_id, json.dumps(answers or [])),
            )
        else:
            db.execute("DELETE FROM telegram_input WHERE user_id = ?", (user,))


async def send_reply(
    message: Message, text: str, draft: Draft | None = None, keyboard: InlineKeyboardMarkup | None = None,
    *, replace_message: Message | None = None,
) -> None:
    if draft and draft["kind"] == "meal":
        text, keyboard = review(text, draft)
    elif draft and draft["kind"] == "week_plan":
        card, keyboard = menu_card(draft["payload"], draft["draft_id"], 0, draft=True)
        extra = text.replace(draft_reply(draft), "").strip().removesuffix(" Далее:")
        text = f"{extra}\n\n{card}" if extra else card
    elif draft:
        if draft["kind"] == "targets" and format_pending_summary(draft) in text:
            profile = draft["payload"]["profile"]
            sex = "М" if profile["sex"] == "male" else "Ж"
            goal = next(title for title, code in GOALS.items() if code == profile["goal"])
            activity = next(title for title, code in ACTIVITIES.items() if code == profile["activity"])
            text = (f"👤 {sex} · {profile['age_years']} лет · {profile['height_cm']:g} см · {profile['weight_kg']:g} кг\n"
                    f"🎯 Цель · {goal} · 🏃 Активность · {activity}\n\n" + text)
        if draft["kind"] != "targets" and format_pending_summary(draft) not in text:
            text += "\n\n" + draft_reply(draft)
        draft_id = draft["draft_id"]
        keyboard = buttons([("Сохранить", f"save:{draft_id}"), ("Отменить", f"cancel:{draft_id}")])

    checked = check_output(text)
    text = checked.text
    if not checked.allowed:
        keyboard = None
    if len(text) > 4096 and replace_message:
        with suppress(TelegramAPIError):
            await replace_message.delete()
        replace_message = None
    while len(text) > 4096:
        split = text.rfind("\n", 0, 4096)
        if split <= 0:
            split = 4096
        await message.answer(text[:split])
        text = text[split:]
    if replace_message:
        try:
            await replace_message.edit_text(text, reply_markup=keyboard)
            return
        except TelegramAPIError:
            pass
    await message.answer(text, reply_markup=keyboard)


async def run_turn(message: Message, turn, status: str = "Думаю…") -> ChatResult:
    """Show progress only for slow requests. Telegram typing expires after five seconds."""
    task = asyncio.create_task(turn)
    progress = None
    try:
        done, _ = await asyncio.wait({task}, timeout=1)
        if not done:
            with suppress(TelegramAPIError):
                progress = await message.answer(status)
            while not task.done():
                with suppress(TelegramAPIError):
                    await message.bot.send_chat_action(message.chat.id, "typing")
                await asyncio.wait({task}, timeout=4)
        result = await task
        draft = result["pending_action"]
        calls = result["tool_calls"]
        if (draft and "unverified_action" not in result["guard_events"]
                and all(c["ok"] and c["tool"] in READ_TOOLS for c in calls)):
            draft = None
        await send_reply(message, result["reply"], draft, replace_message=progress)
        return result
    except BaseException:
        task.cancel()
        if progress:
            with suppress(TelegramAPIError):
                await progress.delete()
        raise


async def photo_turn(
    message: Message, user: str, db_path: Path, on_saved: OnSaved | None, *, label: bool, draft_id: str | None,
) -> ChatResult:
    photo = message.photo[-1]
    if photo.file_size and photo.file_size > MAX_IMAGE_BYTES:
        raise ValueError("Отправь фото размером до 15 МБ.")
    caption = (message.caption or "").strip()
    parts = caption.split(maxsplit=1)
    if parts and parts[0].lower() == "/label":
        label = True
        caption = parts[1] if len(parts) > 1 else ""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "photo.jpg"
        await message.bot.download(photo, destination=path)
        return await asyncio.to_thread(
            chat_turn, user, caption, db_path=db_path, image_path=path,
            image_kind="label" if label else "photo", on_saved=on_saved, expected_draft_id=draft_id,
        )


async def navigate(message: Message, user: str, db_path: Path, page: str, values: str = "") -> None:
    await asyncio.to_thread(set_input, user, db_path)
    if page == "home":
        await message.answer(HELP, reply_markup=HOME)
    elif page == "food":
        await asyncio.to_thread(set_input, user, db_path, "food")
        await message.answer("Пришли фото блюда или опиши его. Например, «2 яйца» или «100 г риса».")
    elif page == "label":
        draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
        if draft and not draft.get("is_label"):
            await send_reply(message, "Сначала проверь текущий черновик.", draft)
            return
        await asyncio.to_thread(set_input, user, db_path, "label", draft["draft_id"] if draft else None)
        await message.answer("Пришли чёткое фото таблицы КБЖУ без бликов. По возможности захвати название продукта.",
                             reply_markup=buttons([("Назад", "nav:home")]))
    elif page == "profile":
        text, _ = await asyncio.to_thread(profile_reply, user, "", db_path, None)
        button = "Заполнить анкету" if text == PROFILE_HELP else "Изменить профиль"
        await send_reply(message, text, keyboard=buttons([(button, "nav:form")]))
    elif page == "form":
        if await asyncio.to_thread(get_pending_action, user, db_path=db_path):
            await message.answer("Сначала сохрани или отмени текущий черновик.")
            return
        await asyncio.to_thread(set_input, user, db_path, "profile")
        prompt, keyboard = profile_step([])
        await message.answer(prompt, reply_markup=keyboard)
    elif page == "today":
        try:
            day = date.fromisoformat(values) if values else None
        except ValueError:
            await message.answer("Укажи дату в формате ГГГГ-ММ-ДД.")
            return
        today = await asyncio.to_thread(get_daily_summary, user, target_date=day, db_path=db_path)
        keyboard = None
        if day is None and (today["entries"] or today["workouts"]):
            keyboard = buttons([("Изменить запись", "nav:change")])
        await send_reply(message, diary_card(today), keyboard=keyboard)
    elif page in ("stats", "7", "30"):
        days = values or ("7" if page == "stats" else page)
        if days not in ("7", "30"):
            await message.answer("Выбери период статистики.")
            return
        stats = await asyncio.to_thread(get_period_stats, user, days=int(days), db_path=db_path)
        await send_reply(message, "📊 " + format_stats(stats), keyboard=buttons([("7 дней", "nav:7"), ("30 дней", "nav:30")]))
    elif page == "menu":
        plans = await asyncio.to_thread(get_plans, user, db_path=db_path)
        menu = next((p for p in plans if p["kind"] == "week"), None)
        if menu:
            today = datetime.now(local_timezone()).weekday()
            text, keyboard = menu_card(menu["payload"], menu["plan_id"], today, draft=False)
        else:
            text = "🍽 Пока нет меню."
            keyboard = buttons([("Составить меню на неделю", "nav:plan")])
        await send_reply(message, text, keyboard=keyboard)
    elif page == "draft":
        draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
        await send_reply(message, draft_reply(draft) if draft else "Нет активного черновика.", draft)


async def show_profile_step(message: Message, user: str, db_path: Path, answers: list[str]) -> None:
    saved = ""
    if len(answers) >= 6:
        profile = await asyncio.to_thread(get_profile, user, db_path=db_path)
        if profile:
            saved = profile.food_preferences if len(answers) == 6 else profile.food_exclusions
    prompt, keyboard = profile_step(answers, saved)
    await message.answer(prompt, reply_markup=keyboard)


async def profile_answer(
    message: Message, user: str, db_path: Path, answers: list[str], answer: str, on_saved: OnSaved | None,
) -> None:
    step = len(answers)
    choices = PROFILE_STEPS[step][1]
    if choices:
        answer = next((value for value in choices if value.casefold().replace("ё", "е")
                       == answer.casefold().replace("ё", "е")), answer)
    valid = answer in choices
    if step < 6 and not choices:
        answer = re.sub(r"\s*(?:лет|года?|см|кг)$", "", answer.lower().removeprefix("мне "))
    if step >= 6:
        checked = check_input(answer)
        if not checked.allowed:
            await message.answer(checked.text)
            return
        answer = checked.text
        choice = answer.casefold().rstrip(".!")
        if choice in ("пропустить", "оставить как есть"):
            answer = ""
        elif choice in ("нет", "очистить", "-", "нет ограничений", "без ограничений"):
            answer = "-"
        elif step == 7:
            answer = re.sub(r"^(?:у меня |мне )?(?:аллергия на|нельзя(?: есть)?)\s+", "", answer, flags=re.I)
            answer = merge_exclusions("", answer)
            if not answer:
                await show_profile_step(message, user, db_path, answers)
                return
        valid = True
    elif not choices:
        try:
            number = float(answer.replace(",", "."))
            valid = math.isfinite(number) and number > 0
            if step == 0:
                valid = answer.isdecimal() and 18 <= number <= 78
        except ValueError:
            valid = False
    if not valid:
        await show_profile_step(message, user, db_path, answers)
        return
    answers = [*answers, answer]
    if len(answers) == len(PROFILE_STEPS):
        try:
            text, draft = await asyncio.to_thread(
                profile_reply, user, " ".join(answers[:6]), db_path, on_saved, food=answers[6:],
            )
        except ValueError as error:
            await asyncio.to_thread(set_input, user, db_path)
            await message.answer(str(error), reply_markup=buttons([("Заполнить заново", "nav:form")]))
            return
        await send_reply(message, text, draft)
        return
    await asyncio.to_thread(set_input, user, db_path, "profile", None, answers)
    await show_profile_step(message, user, db_path, answers)


async def finish_draft(
    message: Message, user: str, db_path: Path, action: str, draft_id: str, on_saved: OnSaved | None,
) -> None:
    result = await asyncio.to_thread(ACTIONS[action], user, draft_id=draft_id, db_path=db_path, on_saved=on_saved)
    await asyncio.to_thread(set_input, user, db_path)
    text = result["summary"]
    if action == "save" and result.get("kind") in ("meal", "workout") and not result.get("pending_action"):
        day = await asyncio.to_thread(get_daily_summary, user, db_path=db_path)
        if day["remaining"]:
            text += "\n" + format_remaining(day, ("calories_kcal", "protein_g"))
    keyboard = None
    if result.get("kind") == "week_plan" and action == "save" and not result.get("pending_action"):
        text = "✅ " + text
        keyboard = buttons([("Открыть меню", "nav:menu")])
    await send_reply(message, text, result.get("pending_action"), keyboard=keyboard)


async def ask_activity(message: Message, user: str, db_path: Path, minutes: float) -> None:
    draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
    if draft:
        await send_reply(message, "Сначала проверь текущий черновик.", draft)
        return
    if not 1 <= minutes <= 600:
        await message.answer("Укажи длительность от 1 до 600 минут.")
        return
    await asyncio.to_thread(set_input, user, db_path, "workout_kind", None, [str(minutes)])
    rows = [
        [(item["label"], f"activity:{key}")]
        for key, item in WORKOUT_ACTIVITIES.items() if item["kind"] == "strength"
    ]
    rows.append([("Отменить", "nav:home")])
    await message.answer(f"Тренировка · {minutes:g} мин. Чем ты занимался?", reply_markup=buttons(*rows))


async def ask_duration(message: Message, user: str, db_path: Path, activity: str) -> None:
    draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
    if draft:
        await send_reply(message, "Сначала проверь текущий черновик.", draft)
        return
    await asyncio.to_thread(set_input, user, db_path, "workout", None, [activity])
    name = WORKOUT_ACTIVITIES[activity]["label"]
    await message.answer(
        f"{name} · Сколько минут длилась тренировка? Напиши число, например 30.",
        reply_markup=buttons([("Отменить", "nav:home")]),
    )


def edit_request(text: str) -> tuple[str, str, float | None] | None:
    """Match a request to edit a saved entry, with an optional new value."""
    text = " ".join(text.lower().split()).rstrip("?.!")
    request = re.fullmatch(
        r"(?:(?:можешь|можно|надо|нужно|хочу) )?(?:измени(?:ть)?|исправ(?:ь|ить)|поменя(?:й|ть)|"
        r"отредактируй|отредактировать) (.+)",
        text,
    )
    if not request:
        return None
    subject = request[1].replace(" в дневнике", "").strip()
    subject, _, value = subject.partition(" на ")
    if re.fullmatch(
        r"тренировку|(?:длительность|время|продолжительность|количество минут|минуты) (?:в )?тренировк[ие]",
        subject,
    ):
        kind, name = "workout", ""
    elif subject.startswith(("вес ", "массу ", "порцию ")):
        kind, name = "meal", subject.split(maxsplit=1)[1]
    else:
        return None
    return kind, name, edit_amount(kind, value) if value else None


def edit_amount(kind: str, text: str) -> float:
    text = text.lower().strip().removeprefix("на ").strip()
    if kind == "meal":
        if re.fullmatch(r"\d+(?:[.,]\d+)?", text):
            text += " г"
        weight = weight_arguments(text, "")
        if not weight or weight["grams"] <= 0:
            raise ValueError("Укажи новый вес в граммах, например 150 г.")
        return weight["grams"]
    match = re.fullmatch(
        r"(\d+(?:[.,]\d+)?)(?:\s*(?:мин|минут[аыу]?)\.?)?(?:\s+(.+))?", text.lower().strip(),
    )
    if not match or match[2] and not requested_activity(match[2]):
        raise ValueError("Укажи новую длительность в минутах, например 20 мин.")
    minutes = float(match[1].replace(",", "."))
    if not 1 <= minutes <= 600:
        raise ValueError("Укажи длительность от 1 до 600 минут.")
    return minutes


def entry_label(entry: dict) -> str:
    if "entry_id" in entry:
        value = f"{entry['mass_g']:g} г" if entry["mass_g"] else "вес неизвестен"
        return f"{entry['product']} · {value}"
    return f"{entry['activity_name']} · {entry['duration_min']:g} мин"


async def change_entry(
    message: Message, user: str, db_path: Path, kind: str, entry_id: str, amount: float, on_saved: OnSaved | None,
) -> None:
    entry = await asyncio.to_thread(diary_entry, user, kind, entry_id, db_path=db_path)
    if entry["duration_min" if kind == "workout" else "mass_g"] == amount:
        await asyncio.to_thread(set_input, user, db_path)
        await message.answer(f"В дневнике уже указано «{entry_label(entry)}».")
        return
    args = {"kind": kind, "entry_id": entry_id, "action": "edit", "amount": amount}
    unit = "г" if kind == "meal" else "мин"
    result = await asyncio.to_thread(
        chat_turn, user, f"Изменить запись на {amount:g} {unit}", db_path=db_path, on_saved=on_saved,
        direct_tool={"id": "diary_edit", "name": "change_entry", "arguments": args},
    )
    if result["tool_calls"] and result["tool_calls"][0]["ok"]:
        await asyncio.to_thread(set_input, user, db_path)
    await send_reply(message, result["reply"], result["pending_action"])


async def ask_edit_amount(message: Message, user: str, db_path: Path, entry: dict) -> None:
    kind = "meal" if "entry_id" in entry else "workout"
    key = entry.get("entry_id") or entry["workout_id"]
    await asyncio.to_thread(set_input, user, db_path, "diary_edit", None, [kind, key])
    question = ("Напиши новый вес в граммах или уточни состав, например «добавь 10 г сыра»."
                if kind == "meal" else "Сколько минут длилась тренировка?")
    await message.answer(f"{entry_label(entry)}\n{question}", reply_markup=buttons([("Отменить", "nav:today")]))


async def choose_entry(
    message: Message, user: str, db_path: Path, kind: str, name: str, amount: float | None,
    on_saved: OnSaved | None,
) -> None:
    draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
    if draft:
        await send_reply(message, "Сначала проверь текущий черновик.", draft)
        return
    today = await asyncio.to_thread(get_daily_summary, user, db_path=db_path)
    entries = []
    if kind in ("", "meal"):
        entries.extend(today["entries"])
    if kind in ("", "workout"):
        entries.extend(today["workouts"])
    if name:
        key = product_id(name)
        entries = [row for row in entries if row["product"].casefold() == name.casefold()
                   or (key and product_id(row["product"]) == key)]
    if not entries:
        await message.answer("Не нашёл такую запись за сегодня. Открой «Дневник» и выбери запись.",
                             reply_markup=buttons([("Дневник", "nav:today")]))
        return
    if len(entries) > 1:
        rows = []
        for row in entries:
            item_kind = "meal" if "entry_id" in row else "workout"
            key = row.get("entry_id") or row["workout_id"]
            label = f"{format_moscow_time(row['created_at'])} · {entry_label(row)}"
            rows.append([(label, f"pick_{item_kind}:{key}")])
        await message.answer("Какую запись изменить?", reply_markup=buttons(*rows))
        return
    entry = entries[0]
    key = entry.get("entry_id") or entry["workout_id"]
    kind = "meal" if "entry_id" in entry else "workout"
    if amount is not None:
        await change_entry(message, user, db_path, kind, key, amount, on_saved)
        return
    await ask_edit_amount(message, user, db_path, entry)


async def plan_menu(message: Message, user: str, text: str, db_path: Path, on_saved: OnSaved | None) -> None:
    draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
    if draft:
        await send_reply(message, "Сначала проверь текущий черновик.", draft)
        return
    await run_turn(message, asyncio.to_thread(chat_turn, user, text, db_path=db_path, on_saved=on_saved),
                   "Составляю меню на неделю с учётом твоих целей и исключений…")


async def handle_message(
    message: Message, db_path: Path, on_saved: OnSaved | None = None, saved_reply: str | None = None,
) -> None:
    user = f"tg:{message.from_user.id}"
    text = (message.text or "").strip()
    parts = text.split(maxsplit=1)
    command = parts[0].lower() if parts else ""
    values = parts[1] if len(parts) == 2 else ""
    try:
        if saved_reply is not None:
            draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
            await send_reply(message, saved_reply, draft)
            return
        page = NAV.get(text.casefold().rstrip(".!?"))
        if page:
            await navigate(message, user, db_path, page)
            return
        if command == "/profile" and values:
            reply, draft = await asyncio.to_thread(profile_reply, user, values, db_path, on_saved)
            await send_reply(message, reply, draft)
            return
        if command in ("/start", "/help", "/today", "/stats", "/menu", "/profile", "/draft", "/label"):
            page = "home" if command in ("/start", "/help") else command[1:]
            await navigate(message, user, db_path, page, values)
            return
        mode, draft_id, answers = await asyncio.to_thread(get_input, user, db_path)
        action = TEXT_ACTIONS.get(text.lower().rstrip(".!"))
        if mode == "profile" and action == "cancel" and text.lower().rstrip(".!") != "нет":
            await asyncio.to_thread(set_input, user, db_path)
            await message.answer("Анкета прервана.", reply_markup=HOME)
            return
        if mode == "profile" and text and not text.startswith("/"):
            if not answers and len(text.split()) >= 3 and not re.fullmatch(r"мне \d+ (?:лет|года?)", text, re.I):
                turn = asyncio.to_thread(chat_turn, user, text, db_path=db_path, on_saved=on_saved)
                result = await run_turn(message, turn, "Проверяю данные профиля…")
                if result["status"] == "reply":
                    await asyncio.to_thread(set_input, user, db_path)
                return
            await profile_answer(message, user, db_path, answers, text, on_saved)
            return
        if action:
            if mode in ("workout", "workout_kind", "diary_edit") and action == "cancel":
                await asyncio.to_thread(set_input, user, db_path)
                await message.answer("Ввод отменён.")
                return
            draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
            if not draft:
                await message.answer("Нет активного черновика. Напиши, что хочешь записать.")
                return
            await finish_draft(message, user, db_path, action, draft["draft_id"], on_saved)
            return
        if message.photo:
            if mode in ("name", "values", "weight", "edit", "append", "profile", "workout", "workout_kind", "diary_edit"):
                await message.answer("Заверши ввод или выбери нужный раздел в меню.")
                return
            result = await run_turn(
                message, photo_turn(message, user, db_path, on_saved, label=mode == "label", draft_id=draft_id),
                "Читаю этикетку…" if mode == "label" else "Рассматриваю фото…",
            )
        elif not text or text.startswith("/"):
            await message.answer("Пришли текст или фото или выбери раздел.", reply_markup=HOME)
            return
        elif mode == "label":
            await message.answer("Пришли фото таблицы КБЖУ или выбери другой раздел.")
            return
        else:
            direct = None
            if mode == "diary_edit":
                kind, key = answers
                if kind == "meal" and re.search(r"[а-яёa-z]{3,}", text, re.I) and not weight_arguments(
                    text.lower().removeprefix("на "), "",
                ):
                    direct = {"id": "diary_edit", "name": "change_entry", "arguments": {
                        "kind": kind, "entry_id": key, "action": "edit", "description": check_input(text).text,
                    }}
                else:
                    await change_entry(message, user, db_path, kind, key, edit_amount(kind, text), on_saved)
                    return
            elif mode == "workout_kind":
                activity = requested_activity(text)
                if not activity:
                    await ask_activity(message, user, db_path, float(answers[0]))
                    return
                direct = {"id": "workout", "name": "draft_workout",
                          "arguments": {"activity_id": activity, "duration_min": float(answers[0])}}
            elif mode == "workout":
                duration = text + " мин" if re.fullmatch(r"\d+(?:[.,]\d+)?", text) else text
                workout = parse_workout(f"{WORKOUT_ACTIVITIES[answers[0]]['label']} {duration}")
                if not workout or not 1 <= workout["duration_min"] <= 600:
                    await message.answer("Укажи длительность от 1 до 600 минут, например «30 мин».")
                    return
                direct = {"id": "workout", "name": "draft_workout", "arguments": workout}
            elif mode == "food":
                direct = {"id": "food", "name": "preview_meal", "arguments": {"description": check_input(text).text}}
            elif mode in ("name", "values"):
                text = ("Название: " if mode == "name" else "На 100 г: ") + text
            elif mode == "append":
                direct = {"id": "append", "name": "revise_meal",
                          "arguments": {"description": check_input(text).text, "append": True}}
            elif mode == "edit" and not re.match(r"^(?:это )?не .+?,?\s+а\s+", text, re.I):
                checked = check_input(text)
                direct = {"id": "edit", "name": "revise_meal", "arguments": {"description": checked.text}}
            elif mode == "weight":
                if re.fullmatch(r"\d+(?:[.,]\d+)?", text):
                    text += " г"
                draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
                if not draft or draft["draft_id"] != draft_id:
                    raise ValueError("Черновик изменился. Открой актуальный черновик.")
                product = draft["payload"]["product"] or ""
                weight = weight_arguments(text, product)
                if not weight:
                    prompt, keyboard = weight_prompt(draft)
                    await message.answer(prompt, reply_markup=keyboard)
                    return
                direct = {"id": "weight", "name": "update_meal_mass", "arguments": weight}
            elif edit := edit_request(check_input(text).text):
                await choose_entry(message, user, db_path, *edit, on_saved)
                return
            elif week_menu_request(text):
                await plan_menu(message, user, text, db_path, on_saved)
                return
            elif session := gym_session(text):
                minutes, activity = session
                if not activity:
                    await ask_activity(message, user, db_path, minutes)
                    return
                direct = {"id": "workout", "name": "draft_workout",
                          "arguments": {"activity_id": activity, "duration_min": minutes}}
            elif activity := requested_activity(text):
                await ask_duration(message, user, db_path, activity)
                return
            turn = asyncio.to_thread(
                chat_turn, user, text, db_path=db_path, on_saved=on_saved,
                direct_tool=direct, expected_draft_id=draft_id,
            )
            result = await run_turn(message, turn, "Пересчитываю блюдо…" if mode in ("edit", "append") else "Думаю…")
        if mode and any(call["ok"] for call in result["tool_calls"]):
            await asyncio.to_thread(set_input, user, db_path)
    except ValueError as error:
        await send_reply(message, str(error))
    except (OSError, RuntimeError):
        await message.answer(ERROR)


def meal_action(action: str, draft: Draft) -> tuple[str, dict]:
    """Translate a button into a checked tool call using the current draft's data."""
    if draft["kind"] != "meal":
        raise ValueError("Открой актуальный черновик.")
    meal = draft["payload"]
    if action == "keep":
        return "Оставить оценку веса", {"name": "review_meal", "arguments": {"keep_weight": True}}
    if action == "serving":
        grams = draft["label_columns"]["per_serving"]["mass_g"]
        return f"{grams:g} г", {"name": "update_meal_mass", "arguments": {"grams": grams}}
    if action.startswith("apple") or action.startswith("unit"):
        units = measures_for(meal["product"] or "")
        if action.startswith("apple"):
            size = next((size for size, value in APPLE_SIZES.items() if action == f"apple{value}"), None)
            if not size or (meal["product"] or "").lower() != "яблоко":
                raise ValueError("Выбери размер яблока.")
            grams = APPLE_SIZES[size]
            label = f"{size.capitalize()} яблоко"
        else:
            index = action[4:]
            if not index.isdecimal() or int(index) >= len(units):
                raise ValueError("Выбери единицу измерения.")
            label, grams = list(units.items())[int(index)]
            label = "1 " + label
        return label, {"name": "update_meal_mass", "arguments": {"grams": grams, "measure": label}}
    prompt = question(draft)
    if not prompt or action not in [key for _, key in prompt[1]] + ["unknown"]:
        raise ValueError("Открой актуальный черновик.")
    if action == "unknown":
        return "Не знаю", {"name": "review_meal", "arguments": {"clarified": True}}
    if action in ("yes", "no"):
        item = assumed_ingredient(draft)
        if action == "yes":
            return f"В составе есть {item['name']}", {"name": "review_meal", "arguments": {"clarified": True}}
        description = f"Без {item['name']}"
        return description, {"name": "review_meal", "arguments": {"exclude": item["name"], "clarified": True}}
    name = next(label for label, key in prompt[1] if key == action)
    if action == "original" or meal["product"].casefold() == name.casefold():
        return name, {"name": "review_meal", "arguments": {"clarified": True}}
    return name, {"name": "revise_meal", "arguments": {"description": name, "replace": True}}


async def handle_action(
    query: CallbackQuery, db_path: Path, on_saved: OnSaved | None = None, saved_reply: str | None = None,
) -> None:
    action, _, key = query.data.partition(":")
    try:
        await query.answer()
    except TelegramAPIError:
        # A queued callback may already have expired after a restart.
        pass
    user = f"tg:{query.from_user.id}"
    message = query.message
    try:
        if saved_reply is not None:
            draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
            await send_reply(message, saved_reply, draft)
            return
        if action == "current_day":
            return
        if action in ("preview_day", "saved_day"):
            plan_id, _, number = key.partition(":")
            if number not in ("0", "1", "2", "3", "4", "5", "6"):
                raise ValueError("Выбери день недели.")
            preview = action == "preview_day"
            if preview:
                plan = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
                if not plan or plan["kind"] != "week_plan" or plan.get("draft_id") != plan_id:
                    raise ValueError("Этот черновик уже закрыт. Открой «Меню» или напиши «Покажи черновик».")
            else:
                plans = await asyncio.to_thread(get_plans, user, db_path=db_path)
                plan = next((p for p in plans if p["kind"] == "week" and p["plan_id"] == plan_id), None)
                if not plan:
                    raise ValueError("Меню недоступно. Открой «Меню» ещё раз.")
            text, keyboard = menu_card(plan["payload"], plan_id, int(number), draft=preview)
            await send_reply(message, text, keyboard=keyboard, replace_message=message)
            return
        if action == "activity":
            mode, _, answers = await asyncio.to_thread(get_input, user, db_path)
            if mode != "workout_kind" or key not in WORKOUT_ACTIVITIES:
                raise ValueError("Сначала укажи длительность тренировки.")
            args = {"activity_id": key, "duration_min": float(answers[0])}
            result = await asyncio.to_thread(
                chat_turn, user, WORKOUT_ACTIVITIES[key]["label"], db_path=db_path, on_saved=on_saved,
                direct_tool={"id": "workout", "name": "draft_workout", "arguments": args},
            )
            if result["tool_calls"][0]["ok"]:
                await asyncio.to_thread(set_input, user, db_path)
            await send_reply(message, result["reply"], result["pending_action"])
            return
        if action == "nav" and key == "change":
            await choose_entry(message, user, db_path, "", "", None, on_saved)
            return
        if action in ("pick_meal", "pick_workout"):
            kind = action.removeprefix("pick_")
            entry = await asyncio.to_thread(diary_entry, user, kind, key, db_path=db_path)
            await ask_edit_amount(message, user, db_path, entry)
            return
        if action == "nav" and key != "plan":
            await navigate(message, user, db_path, key)
            return
        if action == "step":
            mode, _, answers = await asyncio.to_thread(get_input, user, db_path)
            step, _, choice = key.partition(":")
            if mode != "profile" or step != str(len(answers)) or not choice.isdecimal():
                raise ValueError("Анкета изменилась. Открой «Профиль».")
            options = PROFILE_STEPS[len(answers)][1]
            if len(answers) >= 6:
                options = ("Пропустить", "Очистить")
            if int(choice) >= len(options):
                raise ValueError("Выбери вариант из анкеты.")
            await profile_answer(message, user, db_path, answers, options[int(choice)], on_saved)
            return
        if action == "nav" and key == "plan":
            await plan_menu(message, user, "Составь меню на неделю", db_path, on_saved)
            return
        if action in ACTIONS:
            await finish_draft(message, user, db_path, action, key, on_saved)
            return
        draft = await asyncio.to_thread(get_pending_action, user, db_path=db_path)
        if not draft or draft["draft_id"] != key or draft["kind"] != "meal":
            raise ValueError("Черновик изменился. Напиши «Покажи черновик».")
        if action in ("options", "details", "summary"):
            await asyncio.to_thread(set_input, user, db_path)
            text, keyboard = meal_card(draft, action)
            await send_reply(message, text, keyboard=keyboard, replace_message=message)
            return
        prompts = {
            "edit": "Напиши, что изменить или добавить. Например, «бекон вместо ветчины», "
                    "«добавь 10 г масла» или «напиток — раф на сливках».",
            "append": "Напиши, что ещё было в приёме пищи. Например, «капучино 200 мл и тост». "
                      "Если напиток уже учтён в составе, выбери «Изменить блюдо / уточнить состав».",
            "name": "Напиши название продукта с упаковки.",
            "values": label_prompt(draft),
            "rescan": "Пришли новое фото таблицы КБЖУ крупным планом, без бликов.",
        }
        if action == "weight" or action in prompts:
            mode = "label" if action == "rescan" else action
            await asyncio.to_thread(set_input, user, db_path, mode, key)
            if action == "weight":
                text, keyboard = weight_prompt(draft)
            else:
                text, keyboard = prompts[action], buttons([("К черновику", "nav:draft")])
            await message.answer(text, reply_markup=keyboard)
            return
        text, tool = meal_action(action, draft)
        turn = asyncio.to_thread(
            chat_turn, user, text, db_path=db_path, on_saved=on_saved, expected_draft_id=key,
            direct_tool={"id": action, **tool},
        )
        await run_turn(message, turn, "Пересчитываю блюдо…")
        await asyncio.to_thread(set_input, user, db_path)
    except ValueError as error:
        await send_reply(message, str(error))
    except (OSError, RuntimeError) as error:
        if isinstance(error, ConnectionError):
            raise
        await message.answer(ERROR)


def create_dispatcher(db_path: Path) -> Dispatcher:
    dispatcher = Dispatcher(db_path=db_path, disable_fsm=True)
    dispatcher.message.register(handle_message, F.chat.type == ChatType.PRIVATE, F.from_user)
    dispatcher.callback_query.register(
        handle_action, F.message.func(lambda message: isinstance(message, Message)),
        F.message.chat.type == ChatType.PRIVATE, F.data,
    )
    return dispatcher


async def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Укажи TELEGRAM_BOT_TOKEN.")
    try:
        bot = Bot(token)
    except TokenValidationError:
        raise SystemExit("Проверь TELEGRAM_BOT_TOKEN.") from None
    db_path = Path(os.getenv("FOODBALANCE_DB", DB_PATH))
    dispatcher = create_dispatcher(db_path)
    async with bot:
        await bot.delete_my_commands()
        logging.info("FoodBalance запущен")
        await Inbox(db_path, bot.id).run(bot, dispatcher)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
