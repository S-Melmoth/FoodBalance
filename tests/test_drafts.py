"""Integration tests for the draft lifecycle, using real temporary SQLite databases."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from app import (
    Questionnaire,
    cancel_pending_action,
    chat_turn,
    confirm_pending_action,
    daily_targets,
    get_chat_messages,
    get_history,
    get_pending_action,
    get_plans,
    get_profile,
    get_workouts,
    save_plan,
    save_profile,
)
from app.history import (
    append_chat_message,
    clear_chat_session,
    get_chat_summary,
    save_prediction,
    set_pending_action,
    transaction,
)
from app.recognition import MealDraft, NutritionBasis


def step(name, **args):
    return {"tool_calls": [{"id": name, "name": name, "arguments": args}]}


def apple(mass=100):
    nutrients = {"calories_kcal": 52, "protein_g": 0.3, "fat_g": 0.2, "carbs_g": 13.8}
    data = {"product": "Яблоко", "mass_g": 100, **nutrients}
    return MealDraft(data, bases=(NutritionBasis(100, nutrients),)).corrected({"mass_g": mass})


class DraftTests(TestCase):
    def setUp(self):
        self.db = Path(self.enterContext(TemporaryDirectory())) / "test.db"
        self.profile = Questionnaire(28, "male", 180, 80, "maintain", "low", food_exclusions="молоко")
        self.recognize = self.enterContext(patch("app.tools.describe_meal", return_value=apple()))
        self.meal = step("preview_meal", kind="text", description="яблоко")
        self.walk = step("draft_workout", activity_id="brisk_walk", duration_min=30)

    def turn(self, *steps):
        responses = iter([*steps, {"content": "Подтвердить?"}])
        return chat_turn("u", "Запиши", respond=lambda _: next(responses), db_path=self.db)

    def pending(self):
        return get_pending_action("u", db_path=self.db)

    @patch("app.agent.request_agent_step", side_effect=AssertionError("unexpected model call"))
    @patch("app.recognition.request_json")
    def test_unnamed_label_keeps_printed_values_after_file_is_gone(self, request, _agent):
        image = self.db.with_name("wrapper.jpg")
        image.write_bytes(b"test")
        request.return_value = {
            "product": None,
            "per_100g": {"calories_kcal": 540, "protein_g": 6, "fat_g": 32, "carbs_g": 57},
            "per_serving": None,
        }
        result = chat_turn("u", "", image_path=image, image_kind="label", db_path=self.db)
        image.unlink()
        self.assertIn("Название:", result["reply"])
        old = self.pending()
        self.assertNotIn(str(image), json.dumps(old))
        with self.assertRaisesRegex(ValueError, "название"):
            confirm_pending_action("u", db_path=self.db)
        reply = chat_turn("u", "Название: Паста", db_path=self.db)
        self.assertIn("массу", reply["reply"])
        chat_turn("u", "20 г", db_path=self.db)
        self.assertEqual(self.pending()["payload"]["calories_kcal"], 108)
        self.assertFalse(get_history("u", db_path=self.db))
        with self.assertRaisesRegex(ValueError, "изменился"):
            confirm_pending_action("u", draft_id=old["draft_id"], db_path=self.db)
        confirm_pending_action("u", draft_id=self.pending()["draft_id"], db_path=self.db)
        saved, = get_history("u", db_path=self.db)
        self.assertEqual(saved["product"], "Паста")
        self.assertEqual(saved["fat_g"], 6.4)
        request.assert_called_once()

    @patch("app.tools.read_label", side_effect=RuntimeError("unreadable"))
    def test_unreadable_label_can_be_filled_manually_and_cancelled(self, read):
        chat_turn("u", "", image_path="test.jpg", image_kind="label", grams=50, db_path=self.db)
        reply = chat_turn("u", "Название: Хлопья", db_path=self.db)
        self.assertIn("На 100 г", reply["reply"])
        before = self.pending()
        with self.assertRaisesRegex(ValueError, "калорийность"):
            confirm_pending_action("u", db_path=self.db)
        for invalid in ("350 1", "nan 12 6 62", "350 -1 6 62", "999 12 6 62", "350 12 6 62 1"):
            result = chat_turn("u", "На 100 г: " + invalid, db_path=self.db)
            self.assertFalse(result["tool_calls"][0]["ok"])
            self.assertEqual(self.pending(), before)
        result = chat_turn("u", "На 100 г: 350 12,5 6 62", db_path=self.db)
        self.assertIn("Подтвердить?", result["reply"])
        self.assertEqual(self.pending()["payload"]["calories_kcal"], 175)
        chat_turn("u", "25 г", db_path=self.db)
        self.assertEqual(self.pending()["payload"]["protein_g"], 3.125)
        cancel_pending_action("u", db_path=self.db)
        self.assertIsNone(self.pending())
        self.assertFalse(get_history("u", db_path=self.db))
        read.assert_called_once()

    def test_meal_and_workout_advance_one_confirmation_at_a_time(self):
        save_profile("u", self.profile, db_path=self.db)
        result = self.turn({"tool_calls": self.meal["tool_calls"] + self.walk["tool_calls"]})
        self.assertIn("Далее", result["reply"])
        first = self.pending()
        self.assertEqual(first["kind"], "meal")
        confirm_pending_action("u", draft_id=first["draft_id"], db_path=self.db)
        self.assertEqual(len(get_history("u", db_path=self.db)), 1)
        self.assertEqual(get_workouts("u", db_path=self.db), [])
        self.assertEqual(self.pending()["kind"], "workout")
        with self.assertRaises(ValueError):
            confirm_pending_action("u", draft_id=first["draft_id"], db_path=self.db)
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(len(get_workouts("u", db_path=self.db)), 1)
        self.assertIsNone(self.pending())

    def test_revise_photo_without_sending_image_again(self):
        photo = replace(apple(150), ingredients=({"name": "майонез"}, {"name": "сыр"}))
        image = self.db.with_name("photo.png")
        with patch("app.tools.estimate_photo", return_value=photo):
            first = chat_turn("u", "Салат", image_path=image, image_kind="photo", db_path=self.db,
                              respond=lambda _: step("preview_meal", kind="photo"))
        response = {"product": "салат без майонеза", "catalog_id": None, "mass_g": 100,
                    "per_100g": {"calories_kcal": 60, "protein_g": 2, "fat_g": 2, "carbs_g": 8}}
        with patch("app.recognition.request_json", return_value=response) as request:
            revised = self.turn(step("revise_meal", description="без майонеза"))["pending_action"]
        self.assertNotIn("image", request.call_args.kwargs)
        self.assertIn("майонез", request.call_args.args[0])
        self.assertEqual(revised["payload"]["calories_kcal"], 90)
        self.assertNotEqual(first["pending_action"]["draft_id"], revised["draft_id"])
        self.assertEqual(revised["ingredients"], list(photo.ingredients))
        self.assertEqual(revised["revisions"], ["без майонеза"])

        second_response = {"product": "салат без майонеза и сыра", "catalog_id": None, "mass_g": 100,
                           "per_100g": {"calories_kcal": 40, "protein_g": 1, "fat_g": 1, "carbs_g": 6}}
        with patch("app.recognition.request_json", return_value=second_response) as second_request:
            second = self.turn(step("revise_meal", description="и без сыра"))["pending_action"]
        prompt = second_request.call_args.args[0]
        self.assertIn("сыр", prompt)
        self.assertIn("previous_corrections", prompt)
        self.assertIn("без майонеза", prompt)
        self.assertEqual(second["ingredients"], list(photo.ingredients))
        self.assertEqual(second["revisions"], ["без майонеза", "и без сыра"])

    def test_revision_adds_ingredient_and_new_drink_before_existing_queue(self):
        self.recognize.return_value = replace(apple(), additional=(apple(200),))
        old = self.turn(self.meal)["pending_action"]
        drink = {"product": "Раф", "mass_g": 180, "mass_estimated": True, "catalog_id": None,
                 "per_100g": {"calories_kcal": 100, "protein_g": 2, "fat_g": 4, "carbs_g": 14}}
        revision = {
            "product": "Яблоко с мёдом", "mass_g": 110, "mass_changed": True, "mass_estimated": True,
            "catalog_id": None, "per_100g": None,
            "ingredients": [
                {"name": "Яблоко", "evidence": "visible", "mass_g": 100, "calories_kcal": 52,
                 "protein_g": 0.3, "fat_g": 0.2, "carbs_g": 13.8},
                {"name": "Мёд", "evidence": "visible", "mass_g": 10, "calories_kcal": 30,
                 "protein_g": 0, "fat_g": 0, "carbs_g": 8},
            ],
            "additional_items": [drink],
        }
        with patch("app.recognition.request_json", return_value=revision) as request:
            result = chat_turn("u", "добавь 10 г мёда и маленький раф", db_path=self.db)
            updated = result["pending_action"]
            self.assertEqual(updated["payload"]["mass_g"], 110)
            self.assertEqual(updated["payload"]["calories_kcal"], 82)
            self.assertEqual(updated["ingredients"][1]["name"], "Мёд")
            self.assertTrue(updated["mass_estimated"])
            self.assertEqual(updated["queue"][0]["payload"]["calories_kcal"], 180)
            self.assertEqual(updated["queue"][1], old["queue"][0])
            self.assertIn("queued_items", request.call_args.args[0])
            self.assertFalse(get_history("u", db_path=self.db))
            # A repeated model output must not queue the drink twice.
            duplicate = chat_turn("u", "там ещё раф", db_path=self.db)
            self.assertIn("уже есть", duplicate["reply"])
            self.assertEqual(self.pending(), updated)
        with self.assertRaises(ValueError):
            confirm_pending_action("u", draft_id=old["draft_id"], db_path=self.db)
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(self.pending()["payload"]["product"], "Раф")

    def test_revision_and_cancellation_keep_next_food(self):
        self.recognize.return_value = replace(apple(), additional=(apple(200),))
        first = self.turn(self.meal)["pending_action"]
        with patch("app.tools.revise_meal", return_value=(apple(50), False)):
            updated = self.turn(step("revise_meal", description="без кожуры"))["pending_action"]
        self.assertNotEqual(first["draft_id"], updated["draft_id"])
        self.assertEqual(updated["payload"]["mass_g"], 100)
        cancel_pending_action("u", db_path=self.db)
        self.assertEqual(self.pending()["payload"]["mass_g"], 200)
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual([x["mass_g"] for x in get_history("u", db_path=self.db)], [200])

    def test_saved_entry_changes_require_confirmation(self):
        key = save_prediction("u", apple().prediction, db_path=self.db)
        edit = step("change_entry", kind="meal", entry_id=key, action="edit", amount=150)
        self.turn(edit)
        self.assertEqual(get_history("u", db_path=self.db)[0]["mass_g"], 100)
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(get_history("u", db_path=self.db)[0]["calories_kcal"], 78)
        delete = step("change_entry", kind="meal", entry_id=key, action="delete")
        self.turn(delete)
        cancel_pending_action("u", db_path=self.db)
        self.assertEqual(len(get_history("u", db_path=self.db)), 1)
        self.turn(delete)
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(get_history("u", db_path=self.db), [])

    def test_failed_final_message_rolls_back_draft_and_user_message(self):
        def fail_second_write(*args, **kwargs):
            if args[1] == "assistant":
                raise RuntimeError("write error")
            return append_chat_message(*args, **kwargs)

        with (
            patch("app.agent.append_chat_message", side_effect=fail_second_write),
            self.assertRaises(RuntimeError),
        ):
            self.turn(self.meal)
        self.assertIsNone(self.pending())
        self.assertEqual(get_chat_messages("u", db_path=self.db), [])

    @patch("app.workouts.request_json", return_value={"kind": "cardio", "met": 4.5})
    def test_custom_workout_is_estimated_once_before_confirmation(self, estimate):
        save_profile("u", self.profile, db_path=self.db)
        result = self.turn(step("draft_workout", description="Бадминтон", duration_min=40))
        self.assertIn("187 ккал", result["reply"])
        self.assertEqual(get_workouts("u", db_path=self.db), [])
        confirm_pending_action("u", db_path=self.db)
        saved = get_workouts("u", db_path=self.db)[0]
        self.assertEqual(saved["activity_name"], "Бадминтон")
        self.assertEqual(saved["estimated_kcal"], 186.7)
        estimate.assert_called_once()

    def test_parallel_confirmations_save_once(self):
        draft = self.turn(self.meal)["pending_action"]
        barrier = Barrier(2)

        def confirm(_):
            barrier.wait(timeout=5)
            try:
                confirm_pending_action("u", draft_id=draft["draft_id"], db_path=self.db)
            except ValueError:
                return False
            return True

        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(pool.map(confirm, range(2)), [True, False])
        self.assertEqual(len(get_history("u", db_path=self.db)), 1)
        self.assertIsNone(self.pending())

    def test_profile_and_draft_rollback_if_plan_write_fails(self):
        draft = self.turn(step("calculate_targets", **asdict(self.profile)))["pending_action"]
        with (
            patch("app.drafts.save_plan", side_effect=RuntimeError("disk full")),
            self.assertRaises(RuntimeError),
        ):
            confirm_pending_action("u", db_path=self.db)
        self.assertIsNone(get_profile("u", db_path=self.db))
        self.assertEqual(self.pending(), draft)

    @patch("app.agent.request_agent_step", side_effect=AssertionError("unexpected API call"))
    def test_mass_only_reply_is_local_and_preserves_queue(self, _model):
        self.recognize.return_value = replace(apple(None), additional=(apple(200),))
        first = self.turn(self.meal)["pending_action"]
        invalid = chat_turn("u", "0 г", db_path=self.db)
        self.assertEqual(invalid["pending_action"], first)
        for text in ("150 г", "0,15 кг", "150граммов"):
            result = chat_turn("u", text, db_path=self.db)
            updated = result["pending_action"]
            self.assertEqual(updated["payload"]["calories_kcal"], 78)
            self.assertEqual(updated["queue"], first["queue"])
            self.assertNotEqual(updated["draft_id"], first["draft_id"])
        self.recognize.assert_called_once()
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(self.pending()["payload"]["mass_g"], 200)

    def test_mass_edits_recalculate_and_respect_explicit_corrections(self):
        self.turn(self.meal)
        confirm_pending_action("u", edits={"mass_g": 200, "fat_g": 1}, db_path=self.db)
        (entry,) = get_history("u", db_path=self.db)
        self.assertEqual(entry["calories_kcal"], 104)
        self.assertEqual(entry["protein_g"], 0.6)
        self.assertEqual(entry["fat_g"], 1)

    def test_new_draft_during_model_call_wins(self):
        def respond(_):
            set_pending_action("u", {"kind": "meal", "payload": apple().prediction}, db_path=self.db)
            return {"content": "ok"}

        with self.assertRaises(ValueError):
            chat_turn("u", "Мой баланс", respond=respond, db_path=self.db)
        self.assertEqual(self.pending()["payload"], apple().prediction)

    def test_add_exclusion_keeps_existing_restrictions_and_targets(self):
        save_profile("u", self.profile, db_path=self.db)
        save_plan("u", "targets", {"daily_targets": daily_targets(self.profile)}, db_path=self.db)
        plans = get_plans("u", db_path=self.db)
        self.turn(step("update_food_preferences", add_exclusions="рыба"))
        self.assertEqual(get_profile("u", db_path=self.db), self.profile)
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(get_profile("u", db_path=self.db), replace(self.profile, food_exclusions="молоко, рыба"))
        self.assertEqual(get_plans("u", db_path=self.db), plans)

    def test_invented_questionnaire_cannot_replace_profile_with_new_exclusions(self):
        save_profile("u", self.profile, db_path=self.db)
        invented = replace(self.profile, weight_kg=95, food_exclusions="рыба")
        result = self.turn(step("calculate_targets", **asdict(invented)))
        self.assertFalse(result["tool_calls"][0]["ok"])
        self.assertIsNone(self.pending())
        self.assertEqual(get_profile("u", db_path=self.db), self.profile)

    def test_changed_preferences_reject_stale_confirmation(self):
        save_profile("u", self.profile, db_path=self.db)
        self.turn(step("update_food_preferences", clear_exclusions=True))
        updated = replace(self.profile, food_exclusions="арахис")
        save_profile("u", updated, db_path=self.db)
        with self.assertRaisesRegex(ValueError, "Настройки изменились"):
            confirm_pending_action("u", db_path=self.db)
        self.assertEqual(get_profile("u", db_path=self.db), updated)

    @patch("app.agent.request_agent_step", side_effect=AssertionError("unexpected API call"))
    def test_local_duration_keeps_next_dish_and_rejects_stale_confirmation(self, _model):
        save_profile("u", self.profile, db_path=self.db)
        self.turn({"tool_calls": self.walk["tool_calls"] + self.meal["tool_calls"]})
        first = self.pending()
        invalid = chat_turn("u", "601 мин", db_path=self.db)
        self.assertEqual(invalid["pending_action"], first)
        chat_turn("u", "15 минут", db_path=self.db)
        with self.assertRaises(ValueError):
            confirm_pending_action("u", draft_id=first["draft_id"], db_path=self.db)
        confirm_pending_action("u", db_path=self.db)
        workout, = get_workouts("u", db_path=self.db)
        self.assertEqual(workout["estimated_kcal"], first["payload"]["estimated_kcal"] / 2)
        self.assertEqual(self.pending()["kind"], "meal")

    def test_rejected_menu_does_not_get_announced_as_ready(self):
        save_plan("u", "targets", {"daily_targets": daily_targets(self.profile)}, db_path=self.db)
        with patch("app.tools.plan_week_from_targets", side_effect=RuntimeError("Некорректный ID блюда.")):
            result = self.turn(step("draft_week_plan"), step("get_user_state"), {"content": "Меню готово!"})
        self.assertIn("Черновик меню не создан", result["reply"])
        self.assertIn("Некорректный ID", result["reply"])
        self.assertIsNone(self.pending())

    def test_week_adds_exclusions_without_editing_profile(self):
        profile = replace(self.profile, food_preferences="гречка")
        save_profile("u", profile, db_path=self.db)
        targets = daily_targets(profile)
        save_plan("u", "targets", {"daily_targets": targets}, db_path=self.db)
        with patch(
            "app.tools.plan_week_from_targets", return_value={"days": [], "daily_targets": targets}
        ) as plan:
            self.turn(step("draft_week_plan", food_exclusions="рыба, Молоко", food_preferences="рис"))
        plan.assert_called_once_with(targets, food_preferences="рис", food_exclusions="молоко, рыба")
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(get_profile("u", db_path=self.db), profile)
        self.assertEqual(get_plans("u", db_path=self.db)[0]["payload"]["food_exclusions"], "молоко, рыба")

    def test_changed_targets_prevent_saving_stale_week(self):
        targets = daily_targets(self.profile)
        save_plan("u", "targets", {"daily_targets": targets}, db_path=self.db)
        with patch("app.tools.plan_week_from_targets", return_value={"days": [], "daily_targets": targets}):
            self.turn(step("draft_week_plan"))
        changed = daily_targets(replace(self.profile, goal="gain"))
        save_plan("u", "targets", {"daily_targets": changed}, db_path=self.db)
        with self.assertRaisesRegex(ValueError, "Цели изменились"):
            confirm_pending_action("u", db_path=self.db)
        self.assertEqual(self.pending()["kind"], "week_plan")
        self.assertFalse(any(plan["kind"] == "week" for plan in get_plans("u", db_path=self.db)))

    def test_profile_changes_can_invalidate_an_unconfirmed_week(self):
        save_profile("u", self.profile, db_path=self.db)
        save_plan("u", "targets", {"daily_targets": daily_targets(self.profile)}, db_path=self.db)
        with patch("app.tools.plan_week_from_targets", return_value={"days": [], "daily_targets": daily_targets(self.profile)}):
            self.turn(step("draft_week_plan"))
        save_profile("u", replace(self.profile, food_exclusions="яйца"), db_path=self.db)
        with self.assertRaisesRegex(ValueError, "Исключения"):
            confirm_pending_action("u", db_path=self.db)
        self.assertEqual(self.pending()["kind"], "week_plan")
        self.assertEqual([p["kind"] for p in get_plans("u", db_path=self.db)], ["targets"])

    def test_failed_response_does_not_publish_summary(self):
        with transaction(self.db) as db:
            for i in range(121):
                append_chat_message("u", "user", str(i), db_path=db)
        with (
            patch("app.agent.request_json", return_value={"summary": "Ранее"}),
            patch("app.agent.request_agent_step", side_effect=RuntimeError("offline")),
            self.assertRaises(RuntimeError),
        ):
            chat_turn("u", "Дополни", db_path=self.db)
        self.assertEqual(get_chat_summary("u", db_path=self.db), ("", 0))

    def test_failed_reply_write_rolls_back_confirmation(self):
        self.turn(self.meal)
        draft = self.pending()
        with (
            patch("app.drafts.append_chat_message", side_effect=RuntimeError("offline")),
            self.assertRaises(RuntimeError),
        ):
            confirm_pending_action("u", db_path=self.db)
        self.assertEqual(self.pending(), draft)
        self.assertEqual(get_history("u", db_path=self.db), [])

    def test_concurrent_chat_turn_cannot_restore_cleared_history(self):
        self.turn({"content": "Что ты хочешь записать?"})

        def clear(_):
            clear_chat_session("u", db_path=self.db)
            return {"content": "ok"}

        with self.assertRaisesRegex(ValueError, "История"):
            chat_turn("u", "Запрос", respond=clear, db_path=self.db)
        self.assertEqual(get_chat_messages("u", db_path=self.db), [])

    def test_profile_and_weight_tools_confirm_independently(self):
        save_profile("u", self.profile, db_path=self.db)
        self.turn(step("update_profile", weight_kg=81))
        self.assertEqual(get_profile("u", db_path=self.db), self.profile)
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(get_profile("u", db_path=self.db), replace(self.profile, weight_kg=81))
        self.turn(step("log_weight", weight_kg=80.5, date="2026-01-05"))
        def read(name, **kwargs):
            result = self.turn(step(name, **kwargs), {"content": "Вот данные."})
            return result["tool_calls"][0]["result"]
        self.assertFalse(read("get_weight_history")["weights"])
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(read("get_weight_history")["weights"][0]["weight_kg"], 80.5)
        self.assertEqual(read("get_diary", date="2026-01-05")["diary"]["date"], "2026-01-05")
        self.assertEqual(read("get_statistics", days=14)["statistics"]["days_count"], 14)
        self.assertEqual(get_profile("u", db_path=self.db).weight_kg, 81)

    def test_saved_composition_update_replaces_nutrition_basis(self):
        key = save_prediction("u", apple().prediction, db_path=self.db)
        response = {"product": "Яблоко с мёдом", "mass_g": 110, "mass_changed": True,
                    "catalog_id": None, "per_100g": {"calories_kcal": 75, "protein_g": 0.3,
                                                    "fat_g": 0.2, "carbs_g": 18}}
        with patch("app.recognition.request_json", return_value=response):
            result = self.turn(step("change_entry", kind="meal", entry_id=key, action="edit",
                                    description="добавь 10 г мёда"))
        self.assertIn("Яблоко с мёдом", result["reply"])
        self.assertEqual(get_history("u", db_path=self.db)[0]["product"], "Яблоко")
        confirm_pending_action("u", db_path=self.db)
        self.turn(step("change_entry", kind="meal", entry_id=key, action="edit", amount=200))
        confirm_pending_action("u", db_path=self.db)
        saved, = get_history("u", db_path=self.db)
        self.assertEqual(saved["product"], "Яблоко с мёдом")
        self.assertEqual(saved["calories_kcal"], 150)

    def test_long_diary_keeps_totals_in_model_context(self):
        with transaction(self.db) as db:
            for _ in range(50):
                save_prediction("u", apple().prediction, db_path=db)

        def respond(messages):
            if messages[-1]["role"] == "user":
                return step("get_user_state")
            today = json.loads(messages[-1]["content"])["today"]
            self.assertEqual(today["totals"]["calories_kcal"], 2600)
            self.assertEqual(today["omitted"]["entries"], 50)
            return {"content": "2600 ккал"}

        chat_turn("u", "Сколько калорий?", respond=respond, db_path=self.db)
