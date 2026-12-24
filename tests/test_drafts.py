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

    def test_two_writes_in_one_response_keep_first_draft(self):
        result = self.turn({"tool_calls": self.meal["tool_calls"] + self.walk["tool_calls"]})
        self.assertIn("один черновик", result["reply"])
        self.assertEqual([call["tool"] for call in result["tool_calls"]], ["preview_meal"])
        self.assertEqual(self.pending()["kind"], "meal")
        confirm_pending_action("u", db_path=self.db)
        self.assertEqual(len(get_history("u", db_path=self.db)), 1)
        self.assertEqual(get_workouts("u", db_path=self.db), [])

    def test_next_turn_cannot_silently_replace_a_draft(self):
        first = self.turn(self.meal)["pending_action"]
        second = self.turn(self.walk)
        self.assertFalse(second["tool_calls"][0]["ok"])
        self.assertEqual(second["tool_calls"][0]["result"]["code"], "pending_draft")
        self.assertEqual(first, self.pending())

    def test_meal_reply_uses_draft_without_another_model_call(self):
        with patch("app.agent.request_agent_step", side_effect=[self.meal]) as model:
            result = chat_turn("u", "Запиши яблоко", db_path=self.db)
        model.assert_called_once()
        self.assertIn("Яблоко (100 г, 52 ккал)", result["reply"])
        self.assertIn("Подтвердить", result["reply"])
        self.assertEqual(self.pending(), result["pending_action"])
        self.assertEqual(get_history("u", db_path=self.db), [])

    def test_failed_model_call_after_read_leaves_no_messages(self):
        with (
            patch("app.agent.request_agent_step", side_effect=[step("get_user_state"), RuntimeError("offline")]),
            self.assertRaises(RuntimeError),
        ):
            chat_turn("u", "Мой баланс", db_path=self.db)
        self.assertIsNone(self.pending())
        self.assertEqual(get_chat_messages("u", db_path=self.db), [])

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
        self.assertIn("240 ккал", result["reply"])
        self.assertEqual(get_workouts("u", db_path=self.db), [])
        confirm_pending_action("u", db_path=self.db)
        saved = get_workouts("u", db_path=self.db)[0]
        self.assertEqual(saved["activity_name"], "Бадминтон")
        self.assertEqual(saved["estimated_kcal"], 240)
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

    def test_mass_followup_invalidates_old_buttons_and_reuses_recognition(self):
        self.recognize.return_value = apple(None)
        first = self.turn(self.meal)
        self.assertIn("массу", first["reply"])
        old_id = first["pending_action"]["draft_id"]
        with self.assertRaises(ValueError):
            confirm_pending_action("u", draft_id=old_id, db_path=self.db)
        updated = self.turn(step("update_meal_mass", grams=150))["pending_action"]
        self.recognize.assert_called_once()
        self.assertEqual(updated["payload"]["calories_kcal"], 78)
        for finish in (confirm_pending_action, cancel_pending_action):
            with self.assertRaises(ValueError):
                finish("u", draft_id=old_id, db_path=self.db)
        self.assertEqual(self.pending(), updated)
        confirm_pending_action("u", draft_id=updated["draft_id"], db_path=self.db)
        self.assertEqual(get_history("u", db_path=self.db)[0]["mass_g"], 150)

    def test_mass_edits_recalculate_and_respect_explicit_corrections(self):
        self.turn(self.meal)
        confirm_pending_action("u", edits={"mass_g": 200, "fat_g": 1}, db_path=self.db)
        (entry,) = get_history("u", db_path=self.db)
        self.assertEqual(entry["calories_kcal"], 104)
        self.assertEqual(entry["protein_g"], 0.6)
        self.assertEqual(entry["fat_g"], 1)

    def test_legacy_meal_can_be_rescaled(self):
        set_pending_action("u", {"kind": "meal", "payload": apple().prediction}, db_path=self.db)
        confirm_pending_action("u", edits={"mass_g": 150}, db_path=self.db)
        self.assertEqual(get_history("u", db_path=self.db)[0]["calories_kcal"], 78)

    def test_new_draft_during_model_call_wins(self):
        def respond(_):
            set_pending_action("u", {"kind": "meal", "payload": apple().prediction}, db_path=self.db)
            return {"content": "ok"}

        with self.assertRaises(ValueError):
            chat_turn("u", "Мой баланс", respond=respond, db_path=self.db)
        self.assertEqual(self.pending()["payload"], apple().prediction)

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
        self.turn()

        def clear(_):
            clear_chat_session("u", db_path=self.db)
            return {"content": "ok"}

        with self.assertRaisesRegex(ValueError, "История"):
            chat_turn("u", "Запрос", respond=clear, db_path=self.db)
        self.assertEqual(get_chat_messages("u", db_path=self.db), [])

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
