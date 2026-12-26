"""Exercise the Telegram adapter with simulated updates and a temporary diary."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, patch

from app import get_chat_messages, get_history, get_pending_action, get_profile, get_workouts, save_prediction
from app.gemma import ProviderError
from app.history import append_chat_message
from app.planning import MEALS, WEEKDAYS
from app.recognition import FoodLabel

try:
    from aiogram import Bot
    from aiogram.methods import EditMessageText, SendMessage
    from aiogram.types import Update
    from services.telegram.handlers import create_dispatcher
    from services.telegram.inbox import Inbox
except ModuleNotFoundError as error:
    if error.name != "aiogram":
        raise
    Bot = None


@skipUnless(Bot, "Install services/telegram/requirements.txt to run Telegram tests")
class TelegramTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.db = Path(folder) / "diary.sqlite3"
        self.dispatcher = create_dispatcher(self.db)
        self.bot = Bot("123456:fake-token")
        self.addAsyncCleanup(self.bot.session.close)
        self.request = self.enterContext(patch.object(self.bot.session, "make_request", new_callable=AsyncMock))
        self.user = {"id": 42, "first_name": "Аня", "is_bot": False}
        self.message = {"message_id": 1, "date": 1, "chat": {"id": 42, "type": "private"}}

    async def update(self, **event):
        self.request.reset_mock()
        update = Update.model_validate({"update_id": 1, **event}, context={"bot": self.bot})
        await self.dispatcher.feed_update(self.bot, update)
        messages = [call.args[1] for call in self.request.call_args_list if isinstance(call.args[1], (SendMessage, EditMessageText))]
        return messages[-1] if messages else None

    async def send(self, **content):
        return await self.update(message={**self.message, "from": self.user, **content})

    async def click(self, data):
        return await self.update(callback_query={
            "id": "click", "from": self.user, "chat_instance": "1",
            "message": {**self.message, "text": "Черновик"}, "data": data,
        })

    async def test_label_correction_and_stale_buttons(self):
        async def download(photo, destination):
            destination.write_bytes(b"photo")

        with patch.object(self.bot, "download", download), patch("app.tools.read_label") as read_label:
            read_label.return_value = FoodLabel.from_values("Хлопья", "350 12 6 62")
            reply = await self.send(
                photo=[{"file_id": "1", "file_unique_id": "2", "width": 200, "height": 200}],
                caption="/label",
            )
            self.assertFalse(read_label.call_args.args[0].exists())

        buttons = reply.reply_markup.inline_keyboard[-1]
        self.assertEqual([button.text for button in buttons], ["Изменить", "Отменить"])
        old_cancel = buttons[-1].callback_data
        reply = await self.send(text="50 г")
        save = reply.reply_markup.inline_keyboard[-1][0].callback_data
        self.assertIn("175 ккал", reply.text)
        await self.click(old_cancel)
        self.assertIsNotNone(get_pending_action("tg:42", db_path=self.db))
        self.assertEqual(get_history("tg:42", db_path=self.db), [])
        await self.click(save)
        await self.click(save)
        self.assertEqual(len(get_history("tg:42", db_path=self.db)), 1)
        self.assertIn("Хлопья", (await self.send(text="/today")).text)
        self.user = {**self.user, "id": 43}
        self.message["chat"]["id"] = 43
        self.assertIn("записей пока нет", (await self.send(text="/today")).text)

    async def test_group_messages_are_ignored(self):
        self.message["chat"]["type"] = "group"
        self.assertIsNone(await self.send(text="/today"))

    async def test_profile_workout_and_stats_without_model(self):
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            reply = await self.send(text="/profile 30 ж 168 70 поддержание легкая")
            self.assertIn("1979 ккал", reply.text)
            self.assertIsNone(get_profile("tg:42", db_path=self.db))
            await self.click(reply.reply_markup.inline_keyboard[0][0].callback_data)
            self.assertEqual(get_profile("tg:42", db_path=self.db).weight_kg, 70)
            await self.send(text="Бегал 30 минут")
            reply = await self.send(text="20 мин")
            await self.click(reply.reply_markup.inline_keyboard[0][0].callback_data)
            self.assertEqual(get_workouts("tg:42", db_path=self.db)[0]["duration_min"], 20)
            self.assertIn("Тренировок: 1", (await self.send(text="/stats 30")).text)

    async def test_profile_preferences_and_exclusions_require_confirmation(self):
        profile = await self.send(text="/profile 28 м 183 85 поддержание умеренная")
        await self.press(profile, "Сохранить")
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            await self.send(text="У меня аллергия на молоко")
            await self.send(text="да")
            reply = await self.send(text="кстати, мне нельзя есть арахис и я не люблю говядину")
            self.assertIn("не люблю говядину", reply.text)
            self.assertIn("молоко, арахис", reply.text)
            self.assertEqual(get_profile("tg:42", db_path=self.db).food_exclusions, "молоко")
            await self.send(text="да")
            saved = get_profile("tg:42", db_path=self.db)
            self.assertEqual(saved.food_preferences, "не люблю говядину")
            self.assertEqual(saved.food_exclusions, "молоко, арахис")
            view = await self.send(text="Профиль")
            self.assertIn("Постоянные исключения · молоко, арахис", view.text)
            self.assertIn("Предпочтения · не люблю говядину", view.text)
            self.assertIn("2881 ккал", view.text)
        with patch("app.tools.plan_week_from_targets", side_effect=ValueError("test")) as plan:
            await self.press(await self.send(text="Меню"), "Составить меню на неделю")
            self.assertEqual(plan.call_args.kwargs["food_preferences"], saved.food_preferences)
            self.assertEqual(plan.call_args.kwargs["food_exclusions"], saved.food_exclusions)

    async def test_gym_session_remembers_duration_until_activity_is_chosen(self):
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            await self.press(await self.send(text="/profile 28 м 183 85 поддержание умеренная"), "Сохранить")
            prompt = await self.send(text="Хорошо, я сейчас был в зале 1 час")
            self.assertIn("60 мин", prompt.text)
            self.dispatcher = create_dispatcher(self.db)
            draft = await self.send(text="силовые интенсивные")
            self.assertIn("425 ккал", draft.text)
            self.assertEqual(get_pending_action("tg:42", db_path=self.db)["payload"]["activity_id"], "vigorous_weights")
            self.assertEqual(get_workouts("tg:42", db_path=self.db), [])
            await self.press(draft, "Отменить")
            prompt = await self.send(text="Я был в зале 45 минут")
            draft = await self.press(prompt, "Общая силовая")
            self.assertIn("45 мин", draft.text)
            await self.press(draft, "Отменить")
            draft = await self.send(text="Хорошо, я сейчас был в зале 1 час, силовая тренировка")
            self.assertIn("Общая силовая", draft.text)
            self.assertIn("340 ккал", draft.text)

    async def test_workout_duration_and_text_confirmation(self):
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            profile = await self.send(text="/profile 28 м 183 85 поддержание умеренная")
            await self.press(profile, "Сохранить")
            prompt = await self.send(text="запии бег трусцой")
            self.assertIn("Сколько минут", prompt.text)
            self.assertIsNone(get_pending_action("tg:42", db_path=self.db))
            self.dispatcher = create_dispatcher(self.db)
            self.assertIn("от 1 до 600", (await self.send(text="0")).text)
            draft = await self.send(text="30")
            self.assertIn("Бег трусцой", draft.text)
            self.assertIn("~298 ккал", draft.text)
            self.assertEqual(get_workouts("tg:42", db_path=self.db), [])
            self.assertIn("Сохранил тренировку", (await self.send(text="да")).text)
            await self.send(text="да")
            await self.press(draft, "Сохранить")
            workouts = get_workouts("tg:42", db_path=self.db)
            self.assertEqual(len(workouts), 1)
            self.assertEqual(workouts[0]["duration_min"], 30)
            await self.send(text="Запиши пробежку")
            await self.send(text="40 мин")
            await self.send(text="отмена")
            self.assertIsNone(get_pending_action("tg:42", db_path=self.db))
            self.assertEqual(len(get_workouts("tg:42", db_path=self.db)), 1)

    async def test_diary_edits_require_confirmation_after_a_follow_up(self):
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            profile = await self.send(text="/profile 28 м 183 85 поддержание умеренная")
            await self.press(profile, "Сохранить")
            await self.press(await self.send(text="Бег трусцой 30 минут"), "Сохранить")
            save_prediction("tg:42", {
                "product": "Яйцо", "mass_g": 110, "calories_kcal": 170.5,
                "protein_g": 13.9, "fat_g": 11.7, "carbs_g": 1.2,
            }, db_path=self.db)
            prompt = await self.send(text="можешь исправить тренировку?")
            self.assertIn("30 мин", prompt.text)
            self.dispatcher = create_dispatcher(self.db)
            draft = await self.send(text="20 минут бегал")
            self.assertIn("20 мин", draft.text)
            self.assertEqual(get_workouts("tg:42", db_path=self.db)[0]["duration_min"], 30)
            await self.press(draft, "Сохранить")
            self.assertEqual(get_workouts("tg:42", db_path=self.db)[0]["duration_min"], 20)
            prompt = await self.send(text="измени вес яйца в дневнике")
            self.assertIn("110 г", prompt.text)
            draft = await self.send(text="150")
            self.assertIn("150 г", draft.text)
            self.assertEqual(get_history("tg:42", db_path=self.db)[0]["mass_g"], 110)
            await self.send(text="да")
            meal = get_history("tg:42", db_path=self.db)[0]
            self.assertEqual(meal["mass_g"], 150)
            self.assertEqual(meal["calories_kcal"], 232.5)
            diary = await self.send(text="Дневник")
            self.assertNotIn("ID:", diary.text)
            choices = await self.press(diary, "Изменить запись")
            self.assertEqual(len(choices.reply_markup.inline_keyboard), 2)
            await self.click(choices.reply_markup.inline_keyboard[0][0].callback_data)
            await self.press(await self.send(text="120"), "Отменить")
            self.assertEqual(get_history("tg:42", db_path=self.db)[0]["mass_g"], 150)

    async def test_training_edit_uses_current_value_instead_of_old_chat(self):
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            await self.press(await self.send(text="/profile 28 м 183 85 поддержание умеренная"), "Сохранить")
            await self.press(await self.send(text="Бег трусцой 30 минут"), "Сохранить")
            append_chat_message("tg:42", "assistant", "Готово: Бег трусцой изменён на 20 мин.", db_path=self.db)
            prompt = await self.send(text="надо поменять количество минут в тренировке")
            self.assertIn("30 мин", prompt.text)
            self.assertNotIn("20 мин", prompt.text)
            result = await self.send(text="на 30 минут")
            self.assertIn("уже указано", result.text)
            self.assertIsNone(get_pending_action("tg:42", db_path=self.db))
            await self.send(text="надо поменять количество минут в тренировке")
            draft = await self.send(text="на 20 минут")
            self.assertIn("20 мин", draft.text)
            self.assertEqual(get_workouts("tg:42", db_path=self.db)[0]["duration_min"], 30)
            await self.press(draft, "Сохранить")
            self.assertEqual(get_workouts("tg:42", db_path=self.db)[0]["duration_min"], 20)

    async def test_restart_replays_reply_without_repeating_the_turn(self):
        inbox = Inbox(self.db, self.bot.id)
        inbox.initialize()
        update = Update.model_validate({
            "update_id": 23,
            "message": {**self.message, "from": self.user, "text": "Бегал 30 минут"},
        })
        self.assertEqual(inbox.store([update, update]), [42])
        inbox = Inbox(self.db, self.bot.id)
        self.assertEqual(inbox.initialize(), [42])
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            await inbox.deliver(self.bot, self.dispatcher, inbox.next_update(42))
            inbox = Inbox(self.db, self.bot.id)
            self.assertEqual(inbox.initialize(), [42])
            await inbox.deliver(self.bot, self.dispatcher, inbox.next_update(42))
        self.assertEqual(len(get_chat_messages("tg:42", db_path=self.db)), 2)
        inbox.finish(23)
        self.assertIsNone(inbox.next_update(42))
        self.assertEqual(inbox.store([update]), [])

    async def test_saved_confirmation_survives_a_failed_telegram_reply(self):
        profile = await self.send(text="/profile 30 ж 168 70 поддержание лёгкая")
        data = profile.reply_markup.inline_keyboard[0][0].callback_data
        update = Update.model_validate({
            "update_id": 24,
            "callback_query": {
                "id": "click", "from": self.user, "chat_instance": "1",
                "message": {**self.message, "text": "Черновик"}, "data": data,
            },
        })
        inbox = Inbox(self.db, self.bot.id)
        inbox.initialize()
        inbox.store([update])
        self.request.side_effect = [True, ConnectionError("Disconnected")]
        with self.assertRaises(ConnectionError):
            await inbox.deliver(self.bot, self.dispatcher, inbox.next_update(42))
        self.assertIsNone(get_pending_action("tg:42", db_path=self.db))
        self.request.side_effect = None
        await inbox.deliver(self.bot, self.dispatcher, inbox.next_update(42))
        self.assertIn("Сохранил профиль", self.request.call_args.args[1].text)
        self.assertEqual(len(get_chat_messages("tg:42", db_path=self.db)), 3)

    async def test_week_menu_requires_review_before_it_can_be_opened(self):
        profile = await self.send(text="/profile 30 ж 168 70 поддержание лёгкая")
        await self.click(profile.reply_markup.inline_keyboard[0][0].callback_data)
        portions = [{"food_id": "apple", "grams": 150}]
        days = [{"weekday": day, **dict.fromkeys(MEALS, portions)} for day in WEEKDAYS]
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected agent call")), patch(
            "app.planning.request_json", return_value={"days": days, "extra_foods": []},
        ):
            preview = await self.send(text="можешь составить меню на неделю")
        messages = [call.args[1].text for call in self.request.call_args_list if isinstance(call.args[1], (SendMessage, EditMessageText))]
        self.assertEqual(len(messages), 1)
        self.assertIn("Понедельник", preview.text)
        self.assertNotIn("Воскресенье", preview.text)
        self.assertIn("🍳 Завтрак", preview.text)
        self.assertIn("🔥 За день", preview.text)
        self.assertIn("Пока нет меню", (await self.send(text="/menu")).text)
        with patch("app.planning.request_json", side_effect=AssertionError("Unexpected generation")):
            sunday = await self.press(preview, "Вс")
            self.assertIsInstance(sunday, EditMessageText)
            self.assertIn("Воскресенье", sunday.text)
            self.assertNotIn("Понедельник", sunday.text)
            self.assertEqual(len(get_pending_action("tg:42", db_path=self.db)["payload"]["days"]), 7)
            saved = await self.press(sunday, "Сохранить неделю")
            self.assertIn("Сохранил недельное меню", saved.text)
            self.assertIn("закрыт", (await self.press(preview, "Вт")).text)
            opened = await self.press(saved, "Открыть меню")
            for title, full in (("Вт", "Вторник"), ("Вс", "Воскресенье"), ("Пн", "Понедельник")):
                if full not in opened.text:
                    opened = await self.press(opened, title)
                    self.assertIsInstance(opened, EditMessageText)
                self.assertIn(full, opened.text)
                self.assertNotIn("Черновик", opened.text)
            self.assertIsNone(get_pending_action("tg:42", db_path=self.db))
            self.user = {**self.user, "id": 43}
            self.message["chat"]["id"] = 43
            self.assertIn("недоступно", (await self.press(opened, "Вт")).text)

    async def test_week_menu_combines_one_time_dislikes_with_profile(self):
        await self.press(await self.send(text="/profile 28 м 183 85 поддержание умеренная"), "Сохранить")
        await self.send(text="мне нельзя есть арахис и я не люблю говядину")
        await self.send(text="да")
        days = [{"weekday": day, **dict.fromkeys(MEALS, ["apple"])} for day in WEEKDAYS]
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected agent call")), patch(
            "app.planning.request_json", return_value={
                "days": days, "extra_foods": [], "excluded_ids": [], "unresolved_exclusions": [],
            },
        ) as model:
            preview = await self.send(text="сделай меню на неделю, учти, что я не люблю рыбу")
        self.assertIn("Понедельник", preview.text)
        self.assertIn("не люблю говядину, не люблю рыбу", model.call_args.args[0])
        self.assertIn("арахис", model.call_args.args[0])
        self.assertEqual(get_profile("tg:42", db_path=self.db).food_preferences, "не люблю говядину")

    async def test_week_menu_typo_and_follow_up_with_pending_plan(self):
        profile = await self.send(text="/profile 30 ж 168 70 поддержание лёгкая")
        await self.press(profile, "Сохранить")
        days = [{"weekday": day, **dict.fromkeys(MEALS, ["apple"])} for day in WEEKDAYS]
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected agent call")), patch(
            "app.planning.request_json", return_value={"days": days, "extra_foods": []},
        ) as model:
            preview = await self.send(text="составь меня на неделю")
            self.assertIn("Понедельник", preview.text)
            retry = await self.send(text="Составь меню на неделю")
            self.assertIn("Сначала проверь текущий черновик", retry.text)
            model.assert_called_once()
            await self.press(retry, "Отменить")

    async def test_workers_keep_chat_order_while_another_user_can_continue(self):
        inbox = Inbox(self.db, self.bot.id)
        inbox.initialize()
        updates = [
            Update.model_validate({
                "update_id": update_id,
                "message": {
                    **self.message, "chat": {"id": user, "type": "private"},
                    "from": {**self.user, "id": user}, "text": "/today",
                },
            })
            for update_id, user in [(1, 42), (2, 42), (3, 43)]
        ]
        inbox.schedule(inbox.store(updates))
        other_user_finished = asyncio.Event()
        finished = []

        async def deliver(bot, dispatcher, row):
            if row["update_id"] == 1:
                await other_user_finished.wait()
            finished.append(row["update_id"])
            if row["update_id"] == 3:
                other_user_finished.set()

        with patch.object(inbox, "deliver", deliver):
            workers = [asyncio.create_task(inbox.worker(self.bot, self.dispatcher)) for _ in range(2)]
            try:
                await asyncio.wait_for(inbox.ready.join(), timeout=3)
            finally:
                for worker in workers:
                    worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
        self.assertEqual(finished, [3, 1, 2])

    async def press(self, reply, label):
        for row in reply.reply_markup.inline_keyboard:
            for button in row:
                if button.text == label:
                    return await self.click(button.callback_data)
        self.fail(f"Нет кнопки {label}")

    async def send_photo(self):
        async def download(photo, destination):
            destination.write_bytes(b"photo")

        with patch.object(self.bot, "download", download):
            return await self.send(photo=[{"file_id": "1", "file_unique_id": "2", "width": 200, "height": 200}])

    async def test_navigation_and_profile_without_commands(self):
        start = await self.send(text="/start")
        self.assertNotIn("/", start.text)
        self.assertEqual([item.text for row in start.reply_markup.keyboard for item in row],
                         ["📔 Дневник", "📊 Прогресс", "🍽 Меню", "👤 Профиль"])
        self.assertFalse(start.reply_markup.is_persistent)
        form = await self.press(await self.send(text="Профиль"), "Заполнить анкету")
        self.assertIn("лет", form.text)
        reply = await self.press(await self.send(text="30"), "Ж")
        self.assertIn("рост", reply.text)
        await self.send(text="168")
        goal = await self.send(text="70")
        activity = await self.press(goal, "Поддержание")
        preferences = await self.press(activity, "Лёгкая")
        self.assertIn("Шаг 7 из 8", preferences.text)
        allergens = await self.press(preferences, "Пропустить")
        self.assertIn("аллергены", allergens.text)
        targets = await self.send(text="нет")
        self.assertIn("1979 ккал", targets.text)
        await self.press(targets, "Сохранить")
        saved_profile = await self.send(text="Профиль")
        self.assertNotIn("Заполни анкету", saved_profile.text)
        self.assertEqual(saved_profile.reply_markup.inline_keyboard[0][0].text, "Изменить профиль")
        self.assertIn("1979 ккал", (await self.send(text="Дневник")).text)
        stats = await self.press(await self.send(text="Статистика"), "30 дней")
        self.assertIn("30 дн.", stats.text)

    async def test_profile_form_updates_food_settings_with_the_new_weight(self):
        async def fill(weight):
            profile = await self.send(text="Профиль")
            await self.press(profile, "Заполнить анкету" if weight == 70 else "Изменить профиль")
            await self.press(await self.send(text="30"), "Ж")
            await self.send(text="168")
            goal = await self.send(text=str(weight))
            return await self.press(await self.press(goal, "Поддержание"), "Лёгкая")

        await fill(70)
        await self.send(text="люблю гречку, не люблю говядину")
        preview = await self.send(text="у меня аллергия на арахис и молоко")
        self.assertIn("Исключения · арахис, молоко", preview.text)
        self.assertIsNone(get_profile("tg:42", db_path=self.db))
        await self.press(preview, "Сохранить")
        saved = get_profile("tg:42", db_path=self.db)
        self.assertEqual(saved.food_preferences, "люблю гречку, не люблю говядину")
        self.assertEqual(saved.food_exclusions, "арахис, молоко")

        preferences = await fill(72)
        self.assertIn(saved.food_preferences, preferences.text)
        excluded = await self.press(preferences, "Оставить как есть")
        self.assertIn(saved.food_exclusions, excluded.text)
        preview = await self.send(text="арахис, кунжут")
        self.assertEqual(get_profile("tg:42", db_path=self.db), saved)
        await self.press(preview, "Сохранить")
        updated = get_profile("tg:42", db_path=self.db)
        self.assertEqual(updated.weight_kg, 72)
        self.assertEqual(updated.food_preferences, saved.food_preferences)
        self.assertEqual(updated.food_exclusions, "арахис, кунжут")

    async def test_append_separate_meal_keeps_original_and_requires_confirmation(self):
        original = await self.send(text="2 яйца")
        await self.press(await self.press(original, "Изменить"), "Добавить отдельное блюдо или напиток")
        updated = await self.send(text="полчашки молока")
        self.assertIn("Далее · Молоко", updated.text)
        self.assertIn("100 г", updated.text)
        self.assertFalse(get_history("tg:42", db_path=self.db))
        await self.press(original, "Сохранить")
        self.assertFalse(get_history("tg:42", db_path=self.db))
        milk = await self.press(updated, "Сохранить")
        self.assertIn("125 г", milk.text)
        await self.press(milk, "Отменить")
        self.assertEqual(len(get_history("tg:42", db_path=self.db)), 1)

    async def test_reported_breakfast_uses_recognition_and_reviews_each_dish(self):
        items = [
            {"product": "Яйца", "mass_g": 100, "catalog_id": "egg"},
            {"product": "Тост с маслом", "mass_g": 50, "catalog_id": None,
             "per_100g": {"calories_kcal": 300, "protein_g": 8, "fat_g": 12, "carbs_g": 40}},
            {"product": "Кофе с молоком", "mass_g": 200, "catalog_id": None,
             "per_100g": {"calories_kcal": 30, "protein_g": 2, "fat_g": 1, "carbs_g": 3}},
        ]
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected agent call")), patch(
            "app.recognition.request_json", return_value={"items": items},
        ) as recognition:
            first = await self.send(text="На завтрак было два яйца, тост с маслом и кофе с молоком")
        recognition.assert_called_once()
        self.assertIn("Яйца", first.text)
        self.assertIn("Тост с маслом", first.text)
        self.assertIn("Кофе с молоком", first.text)
        self.assertFalse(get_history("tg:42", db_path=self.db))
        second = await self.press(first, "Сохранить")
        self.assertIn("Тост с маслом", second.text)
        third = await self.press(second, "Отменить")
        self.assertIn("Кофе с молоком", third.text)
        await self.press(third, "Сохранить")
        self.assertIsNone(get_pending_action("tg:42", db_path=self.db))
        self.assertCountEqual([item["product"] for item in get_history("tg:42", db_path=self.db)],
                              ["Яйца", "Кофе с молоком"])

    async def test_household_measures_and_weight_confirmation(self):
        with patch("app.agent.request_agent_step", side_effect=AssertionError("Unexpected model call")):
            for text, grams in [("2 яйца", 100), ("полчашки молока", 125), ("2 ст. л. оливкового масла", 28)]:
                reply = await self.send(text=text)
                self.assertIn(f"≈ {grams} г", reply.text)
                await self.press(reply, "Отменить")
            reply = await self.send(text="1 яблоко")
            weight = await self.press(await self.press(reply, "Изменить"), "Уточнить вес")
            reply = await self.press(weight, "Большое · 200 г")
            self.assertIn("104 ккал", reply.text)
            reply = await self.press(await self.press(reply, "Изменить"), "Оставить оценку")
            self.assertEqual(get_history("tg:42", db_path=self.db), [])
            await self.press(reply, "Сохранить")
            self.assertEqual(get_history("tg:42", db_path=self.db)[0]["mass_g"], 200)

    async def test_photo_correction_preserves_weight_and_invalidates_old_buttons(self):
        photo = {
            "status": "estimated", "dish_name": "Макароны с сыром", "uncertainties": [],
            "confidence": "high", "alternative": None,
            "ingredients": [{"name": "Макароны", "evidence": "visible", "mass_g": 200,
                             "calories_kcal": 380, "protein_g": 14, "fat_g": 13.5, "carbs_g": 49}],
        }
        revision = {"items": [{"product": "Скрэмбл", "mass_g": 120, "catalog_id": None,
                               "per_100g": {"calories_kcal": 165, "protein_g": 10, "fat_g": 13, "carbs_g": 2}}]}
        with patch("app.recognition.request_json", side_effect=[photo, revision]) as model:
            original = await self.send_photo()
            self.assertNotIn("Уверенность модели", original.text)
            self.assertLessEqual(sum(map(len, original.reply_markup.inline_keyboard)), 4)
            details = await self.press(original, "Подробнее")
            self.assertIn("Уверенность модели в названии · высокая", details.text)
            self.assertNotIn("Что на фото?", original.text)
            await self.press(await self.press(original, "Изменить"), "Изменить блюдо / уточнить состав")
            reply = await self.send(text="это не макароны, а скрэмбл")
            self.assertIn("Скрэмбл", reply.text)
            self.assertNotIn("Уверенность модели", reply.text)
            self.assertIn("330 ккал", reply.text)
            self.assertIn("≈ 200 г", reply.text)
            await self.press(original, "Сохранить")
            self.assertFalse(get_history("tg:42", db_path=self.db))
            self.assertEqual(model.call_count, 2)
            await self.press(await self.press(reply, "Изменить"), "Уточнить вес")
            reply = await self.send(text="150")
            self.assertIn("248 ккал", reply.text)
            self.assertNotIn("≈", reply.text)
            await self.press(reply, "Сохранить")
            self.assertEqual(get_history("tg:42", db_path=self.db)[0]["product"], "Скрэмбл")

    async def test_conversation_without_buttons_and_draft_survives_question(self):
        profile = {"age_years": 30, "sex": "female", "height_cm": 168, "weight_kg": 70,
                   "goal": "maintain", "activity": "light", "food_exclusions": "арахис"}
        with patch("app.agent.request_agent_step", side_effect=[
            {"content": "Записал. Подтвердить?"},
            {"tool_calls": [{"name": "calculate_targets", "arguments": profile}]},
        ]) as model:
            await self.press(await self.send(text="Профиль"), "Заполнить анкету")
            reply = await self.send(text="Мне 30 лет, женщина, 168 см, 70 кг, поддержание, лёгкая активность, исключи арахис")
            self.assertIn("арахис", reply.text)
            self.assertEqual(model.call_count, 2)
            self.assertIsNone(get_profile("tg:42", db_path=self.db))
        await self.send(text="Да, сохраняй!")
        await self.send(text="2 яйца")
        first = get_pending_action("tg:42", db_path=self.db)
        balance = await self.send(text="Сколько калорий осталось?")
        self.assertIsNone(balance.reply_markup)
        self.assertEqual(first, get_pending_action("tg:42", db_path=self.db))
        amended = {"product": "Омлет", "mass_g": 100, "catalog_id": None,
                   "per_100g": {"calories_kcal": 155, "protein_g": 11, "fat_g": 11, "carbs_g": 2}}
        with patch("app.recognition.request_json", return_value=amended):
            preview = await self.send(text="Вообще это омлет с молоком")
        self.assertIn("Омлет", preview.text)
        self.assertIn("155 ккал", preview.text)
        self.assertFalse(get_history("tg:42", db_path=self.db))
        saved = await self.send(text="запиши")
        self.assertIn("1824 ккал", saved.text)
        diary = await self.send(text="📔 Дневник")
        self.assertIn("155 из 1979", diary.text)
        self.assertEqual(len(get_history("tg:42", db_path=self.db)), 1)

    async def test_slow_turn_edits_status_and_keeps_draft_buttons(self):
        from aiogram.types import Message
        from aiogram.methods import SendChatAction
        from services.telegram.handlers import run_turn
        from app import chat_turn

        incoming = Message.model_validate(self.message, context={"bot": self.bot})
        progress = Message.model_validate({**self.message, "message_id": 99}, context={"bot": self.bot})
        self.request.return_value = progress

        async def slow_turn():
            await asyncio.sleep(1.1)
            return chat_turn("tg:42", "2 яйца", db_path=self.db)

        await run_turn(incoming, slow_turn(), "Проверяю…")
        sent, typing, edited = [call.args[1] for call in self.request.call_args_list]
        self.assertEqual(sent.text, "Проверяю…")
        self.assertIsInstance(typing, SendChatAction)
        self.assertIsInstance(edited, EditMessageText)
        self.assertEqual(edited.message_id, 99)
        self.assertEqual(edited.reply_markup.inline_keyboard[0][0].text, "Сохранить")

    async def test_automatic_label_uses_printed_columns(self):
        label = {"product": "Молоко", "per_serving": None,
                 "per_100g": {"calories_kcal": 60, "protein_g": 3, "fat_g": 3, "carbs_g": 5}}
        with patch("app.recognition.request_json", side_effect=[{"status": "label"}, label]) as model:
            reply = await self.send_photo()
        self.assertEqual([call.kwargs["operation"] for call in model.call_args_list],
                         ["photo_recognition", "label_reading"])
        self.assertIn("На 100 г", reply.text)
        await self.send(text="200 г")
        await self.send(text="сохрани")
        self.assertEqual(get_history("tg:42", db_path=self.db)[0]["calories_kcal"], 120)

    async def test_hidden_oil_is_removed_without_new_model_request(self):
        photo = {
            "status": "estimated", "dish_name": "Салат", "uncertainties": [],
            "ingredients": [
                {"name": "Огурец", "evidence": "visible", "mass_g": 150, "calories_kcal": 20,
                 "protein_g": 1, "fat_g": 0, "carbs_g": 4},
                {"name": "Масло", "evidence": "assumed", "mass_g": 10, "calories_kcal": 90,
                 "protein_g": 0, "fat_g": 10, "carbs_g": 0},
            ],
        }
        with patch("app.recognition.request_json", return_value=photo) as model:
            reply = await self.send_photo()
            self.assertIn("Масло", reply.text)
            reply = await self.press(await self.press(reply, "Подробнее"), "Убрать из расчёта")
            self.assertIn("20 ккал", reply.text)
            self.assertIn("≈ 150 г", reply.text)
            model.assert_called_once()

    async def test_label_mode_rescan_and_portion(self):
        await self.send(text="Этикетка")
        label = {"product": "Хлопья", "per_100g": {
            "calories_kcal": 350, "protein_g": None, "fat_g": 6, "carbs_g": 62,
        }, "per_serving": {
            "mass_g": 30, "calories_kcal": 105, "protein_g": 3.6, "fat_g": 1.8, "carbs_g": 18.6,
        }}
        corrected = {**label, "per_100g": {**label["per_100g"], "protein_g": 12}}
        with patch("app.recognition.request_json", side_effect=[label, corrected]):
            reply = await self.send_photo()
            self.assertIn("На 100 г", reply.text)
            self.assertIn("На порцию (30 г)", reply.text)
            self.assertIn("Белки —", reply.text)
            await self.press(await self.press(reply, "Изменить"), "Уточнить вес")
            reply = await self.send(text="половина упаковки 200 г")
            self.assertIn("Твоя порция · 100 г", reply.text)
            await self.press(await self.press(reply, "Изменить"), "Переснять")
            reply = await self.send_photo()
            self.assertIn("Твоя порция · 100 г", reply.text)
            self.assertIn("Белки 12 г", reply.text)
            reply = await self.press(await self.press(reply, "Изменить"), "1 порция · 30 г")
            self.assertIn("Твоя порция · 30 г", reply.text)
            await self.press(reply, "Сохранить")
            self.assertEqual(get_history("tg:42", db_path=self.db)[0]["calories_kcal"], 105)

    async def test_label_missing_value_can_be_typed_without_replacing_other_numbers(self):
        await self.send(text="Этикетка")
        label = {"product": "Хлопья", "per_100g": {
            "calories_kcal": 350, "protein_g": None, "fat_g": 6, "carbs_g": 62,
        }, "per_serving": None}
        with patch("app.recognition.request_json", return_value=label):
            reply = await self.send_photo()
        prompt = await self.press(await self.press(reply, "Изменить"), "Ввести КБЖУ")
        self.assertIn("белки", prompt.text)
        reply = await self.send(text="12,5")
        self.assertIn("Белки 12.5 г", reply.text)
        await self.press(await self.press(reply, "Изменить"), "Указать вес")
        reply = await self.send(text="50")
        self.assertIn("175 ккал", reply.text)
        self.assertIn("Жиры 3 г", reply.text)

    async def test_similar_product_choice_and_failed_revision_leave_old_draft_intact(self):
        photo = {
            "status": "estimated", "dish_name": "Творог", "uncertainties": [],
            "confidence": "medium", "alternative": "Рикотта",
            "ingredients": [{"name": "Творог", "evidence": "visible", "mass_g": 100,
                             "calories_kcal": 120, "protein_g": 16, "fat_g": 5, "carbs_g": 2}],
        }
        failure = ProviderError("unavailable", status_code=503, retryable=True)
        with patch("app.recognition.request_json", side_effect=[photo, failure, {"items": []}]):
            reply = await self.send_photo()
            self.assertIn("Возможно, это Рикотта", reply.text)
            reply = await self.press(reply, "Подробнее")
            self.assertIn("Уверенность модели в названии · средняя", reply.text)
            before = get_pending_action("tg:42", db_path=self.db)
            failed = await self.press(reply, "Выбрать другой вариант")
            self.assertIn("HTTP 503", failed.text)
            failed = await self.press(await self.press(failed, "Подробнее"), "Выбрать другой вариант")
            self.assertIn("некорректные данные", failed.text)
            self.assertEqual(before, get_pending_action("tg:42", db_path=self.db))
            reply = await self.press(await self.press(failed, "Подробнее"), "Назад")
            self.assertNotIn("Что на фото?", reply.text)
            self.assertFalse(get_history("tg:42", db_path=self.db))

    async def test_only_model_supplied_alternative_is_shown(self):
        photo = {
            "status": "estimated", "dish_name": "Макароны с сыром", "uncertainties": [],
            "confidence": "low", "alternative": "Омлет с сыром",
            "ingredients": [{"name": "Макароны", "evidence": "visible", "mass_g": 200,
                             "calories_kcal": 380, "protein_g": 14, "fat_g": 13.5, "carbs_g": 49}],
        }
        with patch("app.recognition.request_json", return_value=photo):
            reply = await self.send_photo()
        self.assertIn("Не уверен, что на фото", reply.text)
        labels = [button.text for row in reply.reply_markup.inline_keyboard for button in row]
        self.assertIn("Омлет с сыром", labels)
        self.assertNotIn("Скрэмбл", labels)
        self.assertEqual(reply.reply_markup.inline_keyboard[1][0].text, "Омлет с сыром")
