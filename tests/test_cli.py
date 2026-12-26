from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from app import (
    Questionnaire,
    get_history,
    get_profile,
    save_plan,
    save_prediction,
    save_profile,
)
from app.history import delete_plan, get_plans, get_saved_targets
from app.recognition import FoodLabel, MealDraft, NutritionBasis
from services.cli import main


class TerminalTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.db = Path(folder) / "history.sqlite3"
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.network = self.enterContext(patch("app.gemma.urlopen"))

    def tearDown(self):
        self.network.assert_not_called()

    def run_command(self, *args):
        return main(["--db", str(self.db), *args])

    def test_preferences_keep_clear_and_cancel(self):
        profile = Questionnaire(30, "female", 168, 68, "maintain", "light", food_exclusions="яйца")
        save_profile("local", profile, db_path=self.db)
        with patch("builtins.input", side_effect=["рис", "", "д", "", "-", "н"]):
            self.assertEqual(self.run_command("preferences"), 0)
            self.assertEqual(self.run_command("preferences"), 0)
        updated = get_profile("local", db_path=self.db)
        self.assertEqual(updated.food_preferences, "рис")
        self.assertEqual(updated.food_exclusions, "яйца")
        with patch("builtins.input", side_effect=["", "-", "д"]):
            self.assertEqual(self.run_command("preferences"), 0)
        self.assertEqual(get_profile("local", db_path=self.db).food_exclusions, "")
        self.assertEqual(get_plans("local", db_path=self.db), [])

    def test_label_draft_survives_exit_and_manual_recovery(self):
        with patch("app.tools.read_label", return_value=FoodLabel(None, None, None)) as read:
            with patch("builtins.input", side_effect=["/label pack.jpg 50", "/exit"]):
                self.assertEqual(self.run_command("chat"), 0)
            self.assertFalse(get_history("local", db_path=self.db))
            self.assertNotIn("Подтверди командой", self.output.getvalue())
            replies = ["Название: Мюсли", "На 100 г: 360 12 8 60", "/confirm", "/exit"]
            with patch("builtins.input", side_effect=replies):
                self.assertEqual(self.run_command("chat"), 0)
        read.assert_called_once()
        saved, = get_history("local", db_path=self.db)
        self.assertEqual(saved["product"], "Мюсли")
        self.assertEqual(saved["calories_kcal"], 180)

    def test_chat_accepts_captions_with_and_without_grams(self):
        messages = ['/photo "my lunch.jpg" без масла', '/label milk.jpg 75,5 без сахара', '/exit']
        with patch("builtins.input", side_effect=messages), patch("services.cli.chat_turn") as turn:
            turn.return_value = {"reply": "Ок", "pending_action": None}
            self.assertEqual(self.run_command("chat"), 0)
        photo, label = turn.call_args_list
        self.assertEqual(photo.args[1], "без масла")
        self.assertIsNone(photo.kwargs["grams"])
        self.assertEqual(photo.kwargs["image_path"], Path("my lunch.jpg"))
        self.assertEqual(label.args[1], "без сахара")
        self.assertEqual(label.kwargs["grams"], 75.5)

    def test_resume_workout_after_restart_and_confirm_offline(self):
        with patch("builtins.input", side_effect=["30", "168", "68", "1", "2", "2", "д"]):
            self.assertEqual(self.run_command("targets"), 0)
        with patch("builtins.input", side_effect=["Бегал 30 минут", "/exit"]):
            self.assertEqual(self.run_command("chat"), 0)
        with patch("builtins.input", side_effect=["да", "/exit"]):
            self.assertEqual(self.run_command("chat"), 0)
        self.assertIn("Черновик: Тренировка", self.output.getvalue())
        self.assertEqual(self.run_command("today"), 0)
        self.assertIn("30 мин", self.output.getvalue())

    def test_saved_entry_changes_and_multiple_meals(self):
        meal = MealDraft(dict(product="Яблоко", mass_g=100, calories_kcal=52, protein_g=0.3, fat_g=0.2, carbs_g=13.8))
        pair = MealDraft(meal.prediction, additional=(meal,))
        with patch("services.cli.describe_meal", return_value=pair), patch("builtins.input", side_effect=["", "с"]):
            self.assertEqual(self.run_command("add", "--text", "два блюда"), 0)
        saved, = get_history("local", db_path=self.db)
        with patch("builtins.input", side_effect=["д", "н", "д"]):
            self.assertEqual(self.run_command("edit", "meal", saved["entry_id"], "150"), 0)
            self.assertEqual(self.run_command("delete", "meal", saved["entry_id"]), 0)
            self.assertEqual(get_history("local", db_path=self.db)[0]["calories_kcal"], 78)
            self.assertEqual(self.run_command("delete", "meal", saved["entry_id"]), 0)
        self.assertFalse(get_history("local", db_path=self.db))

    @patch("services.cli.get_daily_summary")
    def test_today_displays_moscow_time_across_midnight(self, read_summary):
        read_summary.return_value = {
            "date": "2026-12-03",
            "entries": [{
                "created_at": "2026-12-02T22:47:08.527Z",
                "product": "Яблоко", "mass_g": 150,
            }],
            "totals": {"calories_kcal": 0.0, "protein_g": 0.0, "fat_g": 0.0, "carbs_g": 0.0},
            "missing_counts": {"calories_kcal": 1, "protein_g": 1, "fat_g": 1, "carbs_g": 1},
            "targets": None,
            "remaining": None,
        }
        self.assertEqual(self.run_command("today", "--date", "2026-12-03"), 0)
        self.assertEqual(self.output.getvalue().splitlines()[0], "03.12.2026 в 01:47 МСК")

    @patch("builtins.input", side_effect=["Рыба", "Арахис", "н"])
    @patch("services.cli.plan_week_from_targets")
    def test_week_reuses_latest_saved_targets_and_only_asks_food_questions(self, plan_week, inputs):
        targets = {"calories_kcal": 2100, "protein_g": 105, "fat_g": 70, "carbs_g": 262}
        save_plan("local", "targets", {"daily_targets": {**targets, "calories_kcal": 1800}}, db_path=self.db)
        save_plan("local", "targets", {"daily_targets": targets}, db_path=self.db)
        save_plan("other", "targets", {"daily_targets": {**targets, "calories_kcal": 2500}}, db_path=self.db)
        plan_week.return_value = {"daily_targets": targets, "catalog_source": "mock", "days": []}
        self.assertEqual(self.run_command("week"), 0)
        plan_week.assert_called_once_with(targets, food_preferences="Рыба", food_exclusions="Арахис")
        self.assertEqual(inputs.call_count, 3)
        self.assertIn("Используем сохраненные дневные цели", self.output.getvalue())

    @patch("builtins.input", side_effect=["30", "168", "68", "1", "2", "2", "", "", "д"])
    @patch("services.cli.plan_week_from_targets")
    def test_deleting_first_week_preserves_confirmed_targets(self, plan_week, _inputs):
        plan_week.side_effect = lambda targets, **_: {"daily_targets": targets, "days": []}
        self.assertEqual(self.run_command("week"), 0)
        week, targets = get_plans("local", db_path=self.db)
        self.assertTrue(delete_plan("local", week["plan_id"], db_path=self.db))
        self.assertEqual(get_saved_targets("local", db_path=self.db), targets["payload"]["daily_targets"])

    @patch("builtins.input", side_effect=["и", "Груша", "135,5", "", "", "", "", "с"])
    @patch("services.cli.estimate_photo")
    def test_photo_can_be_corrected_and_saved_with_missing_values(self, estimate_photo, _input):
        estimate_photo.return_value = MealDraft({
            "product": "Яблоко", "mass_g": None, "calories_kcal": None,
            "protein_g": None, "fat_g": None, "carbs_g": None,
        })
        self.assertEqual(self.run_command("add", "--photo", "test.jpg"), 0)
        entry, = get_history("local", db_path=self.db)
        self.assertEqual(entry["product"], "Груша")
        self.assertEqual(entry["mass_g"], 135.5)
        self.assertIsNone(entry["calories_kcal"])

    @patch("builtins.input", side_effect=["1", "photo.png", "194", ""])
    @patch("services.cli.estimate_photo")
    def test_add_photo_routes_to_photo_workflow_and_can_be_cancelled(self, estimate_photo, _input):
        estimate_photo.return_value = MealDraft({
            "product": "Яблоко", "mass_g": 150, "calories_kcal": 78,
            "protein_g": 0.45, "fat_g": 0.3, "carbs_g": 20.7,
        })
        self.assertEqual(self.run_command("add"), 0)
        estimate_photo.assert_called_once_with(Path("photo.png"), mass_g=194)
        self.assertFalse(self.db.exists())

    @patch("builtins.input", side_effect=["2", "label.jpg", "", "с"])
    @patch("services.cli.read_label")
    def test_add_label_uses_serving_mass_when_grams_omitted_and_warns(self, read_label, _input):
        read_label.return_value = FoodLabel("Cheerios", None, NutritionBasis(39, {
            "calories_kcal": 140, "protein_g": 5, "fat_g": 2.5, "carbs_g": 29,
        }))
        self.assertEqual(self.run_command("add"), 0)
        read_label.assert_called_once_with(Path("label.jpg"))
        entry, = get_history("local", db_path=self.db)
        self.assertEqual(entry["mass_g"], 39)
        self.assertEqual(entry["calories_kcal"], 140)
        self.assertIn("На порцию (39 г) · Энергия 140 ккал", self.output.getvalue())
        self.assertIn("Проверь рассчитанные значения КБЖУ перед сохранением.", self.output.getvalue())

    @patch("builtins.input", side_effect=["2", "label.jpg", "", "с", "50", "с"])
    @patch("services.cli.read_label")
    def test_label_without_grams_prompts_before_saving_and_shows_recalculation(self, read_label, _input):
        read_label.return_value = FoodLabel("Овсянка", NutritionBasis(100, {
            "calories_kcal": 350, "protein_g": 12, "fat_g": 6, "carbs_g": 62,
        }), None)
        self.assertEqual(self.run_command("add"), 0)
        entry, = get_history("local", db_path=self.db)
        self.assertEqual(entry["mass_g"], 50)
        self.assertEqual(entry["calories_kcal"], 175)
        self.assertIn("Энергия 175 ккал", self.output.getvalue())
        self.assertIn("На 100 г · Энергия 350 ккал", self.output.getvalue())

    @patch("builtins.input", side_effect=["с"])
    @patch("services.cli.describe_meal")
    def test_add_text_flag_supports_grams_override(self, describe_meal, _input):
        describe_meal.return_value = MealDraft(
            {"product": "Яблоко", "mass_g": None, "calories_kcal": None,
             "protein_g": None, "fat_g": None, "carbs_g": None},
            bases=(NutritionBasis(100, {
                "calories_kcal": 52, "protein_g": 0.3, "fat_g": 0.2, "carbs_g": 13.8,
            }),),
        )
        self.assertEqual(self.run_command("add", "--text", "яблоко", "--grams", "150"), 0)
        entry, = get_history("local", db_path=self.db)
        self.assertEqual(entry["mass_g"], 150)
        self.assertEqual(entry["calories_kcal"], 78)

    @patch("builtins.input", side_effect=["", "abc", "15", "30", "0", "168", "-5", "68", "1", "2", "2", "д"])
    def test_questionnaire_reprompts_on_invalid_input(self, _input):
        self.assertEqual(self.run_command("targets"), 0)
        profile = get_profile("local", db_path=self.db)
        self.assertIsNotNone(profile)
        self.assertEqual(profile.age_years, 30)
        self.assertEqual(profile.height_cm, 168)
        self.assertEqual(profile.weight_kg, 68)

    @patch("builtins.input", side_effect=["30", "168", "68", "1", "2", "2", "Рыба", "Свинина", "д", "", "-", "н"])
    @patch("services.cli.plan_week_from_targets")
    def test_week_saves_questionnaire_but_keeps_menu_preferences_temporary(self, plan_week, _input):
        plan_week.side_effect = lambda targets, **_: {"daily_targets": targets, "catalog_source": "mock", "days": []}
        self.assertEqual(self.run_command("week"), 0)
        profile = get_profile("local", db_path=self.db)
        self.assertEqual(profile.food_preferences, "")
        self.assertEqual(profile.food_exclusions, "")

        self.assertEqual(self.run_command("week"), 0)
        second_call = plan_week.call_args_list[1]
        self.assertEqual(second_call.kwargs["food_preferences"], "")
        self.assertEqual(second_call.kwargs["food_exclusions"], "")

    @patch("builtins.input", side_effect=["рис", "рыба", "д"])
    @patch("services.cli.plan_week_from_targets")
    def test_week_keeps_permanent_restrictions(self, plan_week, _input):
        profile = Questionnaire(30, "female", 168, 68, "maintain", "light", food_exclusions="молоко")
        save_profile("local", profile, db_path=self.db)
        targets = {"calories_kcal": 1951, "protein_g": 98, "fat_g": 65, "carbs_g": 244}
        save_plan("local", "targets", {"daily_targets": targets}, db_path=self.db)
        plan_week.return_value = {"daily_targets": targets, "catalog_source": "mock", "days": []}
        self.assertEqual(self.run_command("week"), 0)
        plan_week.assert_called_once_with(targets, food_preferences="рис", food_exclusions="молоко, рыба")
        self.assertEqual(get_profile("local", db_path=self.db), profile)

    def test_today_shows_daily_summary_and_remaining_targets(self):
        save_plan("local", "targets", {"daily_targets": {
            "calories_kcal": 2000, "protein_g": 100, "fat_g": 70, "carbs_g": 240,
        }}, db_path=self.db)
        save_prediction("local", {
            "product": "Яблоко", "mass_g": 150, "calories_kcal": 78,
            "protein_g": 0.5, "fat_g": 0.3, "carbs_g": 20.7,
        }, db_path=self.db)
        self.assertEqual(self.run_command("today"), 0)
        out = self.output.getvalue()
        self.assertIn("Итого за ", out)
        self.assertIn("Энергия 78 ккал", out)
        self.assertIn("Остаток к цели · Энергия 1922 ккал", out)

        self.assertEqual(self.run_command("plans"), 0)
        plans_out = self.output.getvalue()
        self.assertIn("МСК · Текущие дневные цели", plans_out)
        self.assertIn("Цель на день · Энергия 2000 ккал", plans_out)
        self.assertIn("Съедено сегодня · Энергия 78 ккал", plans_out)
        self.assertIn("Остаток к цели · Энергия 1922 ккал", plans_out)

    def test_today_warns_about_missing_nutrition_fields(self):
        save_prediction("local", {
            "product": "Неизвестный суп", "mass_g": None, "calories_kcal": None,
            "protein_g": None, "fat_g": None, "carbs_g": None,
        }, db_path=self.db)
        self.assertEqual(self.run_command("today"), 0)
        out = self.output.getvalue()
        self.assertIn("Внимание: не во всех блюдах указаны калории (1)", out)

    def test_weight_command_saves_and_lists_history(self):
        self.assertEqual(self.run_command("weight", "71,5", "--date", "2026-12-20"), 0)
        self.assertEqual(self.run_command("weight"), 0)
        self.assertEqual(self.run_command("weight", "--delete", "2026-12-20"), 0)
        out = self.output.getvalue()
        self.assertIn("Вес за 20.12.2026 сохранен: 71.5 кг.", out)
        self.assertIn("20.12.2026 · 71.5 кг", out)
        self.assertIn("Запись веса за 20.12.2026 удалена.", out)

    def test_stats_and_delete_plan_commands(self):
        save_plan("local", "targets", {"daily_targets": {
            "calories_kcal": 2000, "protein_g": 100, "fat_g": 70, "carbs_g": 240,
        }}, db_path=self.db)
        week_id = save_plan("local", "week", {
            "daily_targets": {"calories_kcal": 2000, "protein_g": 100, "fat_g": 70, "carbs_g": 240},
            "days": [],
        }, db_path=self.db)
        save_prediction("local", {
            "product": "Обед", "mass_g": 300, "calories_kcal": 500,
            "protein_g": 30, "fat_g": 15, "carbs_g": 60,
        }, db_path=self.db)
        self.assertEqual(self.run_command("stats", "--days", "7"), 0)
        self.assertIn("Дней с записями: 1 из 7", self.output.getvalue())
        self.assertEqual(self.run_command("plans"), 0)
        self.assertIn("ID: " + week_id, self.output.getvalue())
        with patch("builtins.input", return_value="д"):
            self.assertEqual(self.run_command("delete", "plan", week_id), 0)
        self.assertEqual([p["kind"] for p in get_plans("local", db_path=self.db)], ["targets"])


class ServiceFallbackCliTests(TestCase):
    def test_cli_commands_report_service_unavailable_when_both_apis_fail(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / "history.sqlite3"
            photo = Path(folder) / "meal.png"
            photo.write_bytes(b"png")
            save_plan("local", "targets", {"daily_targets": {
                "calories_kcal": 2000, "protein_g": 100, "fat_g": 70, "carbs_g": 240,
            }}, db_path=db)

            commands = [
                ("--db", str(db), "add", "--photo", str(photo)),
                ("--db", str(db), "add", "--label", str(photo)),
                ("--db", str(db), "add", "--text", "150 г яблока"),
                ("--db", str(db), "week"),
            ]
            with (
                patch("app.gemma._env_value", side_effect=lambda name: "k" if name in {"GEMINI_API_KEY", "NEURALDEEP_API_KEY"} else None),
                patch("app.gemma._log_vlm"),
                patch("app.gemma.urlopen", side_effect=OSError("offline")) as urlopen_mock,
            ):
                for args in commands:
                    with self.subTest(args=args), patch("builtins.input", side_effect=["", ""]):
                        stderr = StringIO()
                        with patch("sys.stderr", stderr), redirect_stdout(StringIO()):
                            code = main(list(args))
                        self.assertEqual(code, 1)
                        self.assertEqual(
                            stderr.getvalue().strip(),
                            "FoodBalance · Не сработали оба провайдера. "
                            "NeuralDeep: Не удалось получить ответ. Сервис недоступен. "
                            "Google AI Studio: Не удалось получить ответ. Сервис недоступен.",
                        )
                self.assertEqual(urlopen_mock.call_count, 8)
