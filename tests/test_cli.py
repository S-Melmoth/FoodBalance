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
from app.history import get_plans
from app.recognition import FoodLabel, MealDraft, NutritionBasis
from main import main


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

    def test_offline_demo_shows_diary_and_seven_days(self):
        self.assertEqual(self.run_command("demo"), 0)
        output = self.output.getvalue()
        self.assertIn("Пример записи в дневнике", output)
        self.assertIn("\nПонедельник", output)
        self.assertIn("\nВоскресенье", output)
        self.assertEqual(output.count("    Энергия"), 21)
        self.assertEqual(output.count("Итого за день"), 7)
        self.assertFalse(self.db.exists())

    @patch("main.get_daily_summary")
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

    @patch("builtins.input", side_effect=["30", "168", "68", "1", "2", "2", "д"])
    def test_targets_can_be_saved_and_read(self, _input):
        self.assertEqual(self.run_command("targets"), 0)
        record, = get_plans("local", db_path=self.db)
        self.assertEqual(record["payload"]["daily_targets"]["calories_kcal"], 1951)
        self.assertEqual(self.run_command("plans"), 0)
        self.assertIn("Энергия 1951 ккал", self.output.getvalue())

    @patch("builtins.input", side_effect=["30", "168", "68", "1", "2", "2", "Люблю рыбу и гречку", "Без грецких орехов", "н"])
    @patch("main.plan_week_from_targets")
    def test_week_passes_exclusions_and_leaves_declined_plan_unsaved(self, plan_week, _input):
        plan_week.return_value = {"daily_targets": {}, "catalog_source": "mock", "days": []}
        self.assertEqual(self.run_command("week"), 0)
        self.assertEqual(plan_week.call_args.args[0]["calories_kcal"], 1951)
        self.assertEqual(plan_week.call_args.kwargs["food_preferences"], "Люблю рыбу и гречку")
        self.assertEqual(plan_week.call_args.kwargs["food_exclusions"], "Без грецких орехов")
        self.assertFalse(self.db.exists())

    @patch("builtins.input", side_effect=["Рыба", "Арахис", "н"])
    @patch("main.plan_week_from_targets")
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

    @patch("builtins.input", side_effect=["30", "168", "68", "1", "2", "2", "", "", "д", "", "", "н"])
    @patch("main.plan_week_from_targets")
    def test_confirmed_first_week_provides_targets_for_next_week(self, plan_week, _inputs):
        plan_week.side_effect = lambda targets, **_: {"daily_targets": targets, "catalog_source": "mock", "days": []}
        self.assertEqual(self.run_command("week"), 0)
        self.assertEqual(self.run_command("week"), 0)
        self.assertEqual(plan_week.call_count, 2)
        self.assertEqual(plan_week.call_args_list[0].args[0], plan_week.call_args_list[1].args[0])

    @patch("builtins.input", side_effect=["и", "Груша", "135,5", "", "", "", "", "с"])
    @patch("main.estimate_photo")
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
    @patch("main.estimate_photo")
    def test_add_photo_routes_to_photo_workflow_and_can_be_cancelled(self, estimate_photo, _input):
        estimate_photo.return_value = MealDraft({
            "product": "Яблоко", "mass_g": 150, "calories_kcal": 78,
            "protein_g": 0.45, "fat_g": 0.3, "carbs_g": 20.7,
        })
        self.assertEqual(self.run_command("add"), 0)
        estimate_photo.assert_called_once_with(Path("photo.png"), mass_g=194)
        self.assertFalse(self.db.exists())

    @patch("builtins.input", return_value="")
    @patch("main.estimate_photo")
    def test_add_photo_flag_accepts_provided_mass(self, estimate_photo, _input):
        estimate_photo.return_value = MealDraft({
            "product": "Курица с картошкой", "mass_g": 194.5, "calories_kcal": 300,
            "protein_g": 20, "fat_g": 10, "carbs_g": 30,
        })
        self.assertEqual(self.run_command("add", "--photo", "photo.png", "--grams", "194,5"), 0)
        estimate_photo.assert_called_once_with(Path("photo.png"), mass_g=194.5)

    @patch("builtins.input", side_effect=["3", "150 г яблока", "с"])
    @patch("main.describe_meal")
    def test_add_text_routes_to_text_workflow(self, describe_meal, _input):
        describe_meal.return_value = MealDraft({
            "product": "Яблоко", "mass_g": 150, "calories_kcal": 78,
            "protein_g": 0.45, "fat_g": 0.3, "carbs_g": 20.7,
        })
        self.assertEqual(self.run_command("add"), 0)
        describe_meal.assert_called_once_with("150 г яблока")
        entry, = get_history("local", db_path=self.db)
        self.assertEqual(entry["mass_g"], 150)

    @patch("builtins.input", side_effect=["2", "label.jpg", "", "с"])
    @patch("main.read_label")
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

    @patch("builtins.input", side_effect=["2", "label.jpg", "", "с"])
    @patch("main.read_label")
    def test_add_label_per_100g_without_grams_leaves_portion_empty(self, read_label, _input):
        read_label.return_value = FoodLabel("Овсянка", NutritionBasis(100, {
            "calories_kcal": 350, "protein_g": 12, "fat_g": 6, "carbs_g": 62,
        }), None)
        self.assertEqual(self.run_command("add"), 0)
        entry, = get_history("local", db_path=self.db)
        self.assertIsNone(entry["mass_g"])
        self.assertIsNone(entry["calories_kcal"])
        self.assertIn("На 100 г · Энергия 350 ккал", self.output.getvalue())

    @patch("builtins.input", side_effect=["с"])
    @patch("main.read_label")
    def test_label_can_save_calculated_values_when_grams_are_supplied(self, read_label, _input):
        read_label.return_value = FoodLabel("Cheerios", None, NutritionBasis(39, {
            "calories_kcal": 140, "protein_g": 5, "fat_g": 2.5, "carbs_g": 29,
        }))
        self.assertEqual(self.run_command("add", "--label", "label.jpg", "--grams", "78"), 0)
        entry, = get_history("local", db_path=self.db)
        self.assertEqual(entry["calories_kcal"], 280)

    @patch("builtins.input", side_effect=["с"])
    @patch("main.describe_meal")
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
    @patch("main.plan_week_from_targets")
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
    @patch("main.plan_week_from_targets")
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

    def test_plans_shows_only_latest_targets_not_stale_history(self):
        save_plan("local", "targets", {"daily_targets": {
            "calories_kcal": 2500, "protein_g": 125, "fat_g": 83, "carbs_g": 312,
        }}, db_path=self.db)
        save_plan("local", "targets", {"daily_targets": {
            "calories_kcal": 2170, "protein_g": 108, "fat_g": 72, "carbs_g": 271,
        }}, db_path=self.db)
        self.assertEqual(self.run_command("plans"), 0)
        out = self.output.getvalue()
        self.assertIn("Энергия 2170 ккал", out)
        self.assertNotIn("2500", out)

    def test_kcal_is_displayed_without_decimal_places(self):
        save_plan("local", "targets", {"daily_targets": {
            "calories_kcal": 2000, "protein_g": 100, "fat_g": 70, "carbs_g": 240,
        }}, db_path=self.db)
        save_prediction("local", {
            "product": "Блюдо", "mass_g": 150, "calories_kcal": 123.6,
            "protein_g": 10.5, "fat_g": 4.2, "carbs_g": 11.1,
        }, db_path=self.db)
        self.assertEqual(self.run_command("today"), 0)
        out = self.output.getvalue()
        self.assertIn("Энергия 124 ккал · Белки 10.5 г", out)
        self.assertIn("Остаток к цели · Энергия 1876 ккал", out)
        self.assertNotIn("123.6", out)
        self.assertNotIn("1876.4", out)

    def test_macros_are_rounded_to_one_decimal_place_in_display(self):
        save_prediction("local", {
            "product": "Яблоко", "mass_g": 200, "calories_kcal": 104,
            "protein_g": 0.556, "fat_g": 0.333, "carbs_g": 27.778,
        }, db_path=self.db)
        self.assertEqual(self.run_command("today"), 0)
        out = self.output.getvalue()
        self.assertIn("Белки 0.6 г · Жиры 0.3 г · Углеводы 27.8 г", out)
        self.assertNotIn("0.556", out)
        self.assertNotIn("27.778", out)

    @patch("builtins.input", side_effect=[""])
    @patch("main.estimate_photo")
    def test_unnamed_draft_omits_save_option_in_prompt(self, estimate_photo, mock_input):
        estimate_photo.return_value = MealDraft({
            "product": None, "mass_g": None, "calories_kcal": None,
            "protein_g": None, "fat_g": None, "carbs_g": None,
        })
        self.assertEqual(self.run_command("add", "--photo", "blank.png"), 0)
        self.assertEqual(mock_input.call_args.args[0], "[и]справить, [Enter] завершить > ")

    @patch("builtins.input", side_effect=["1", "'/tmp/my photo.png'", "", ""])
    @patch("main.estimate_photo")
    def test_add_unquotes_dragged_file_path(self, estimate_photo, _input):
        estimate_photo.return_value = MealDraft({
            "product": "Яблоко", "mass_g": 150, "calories_kcal": 78,
            "protein_g": 0.45, "fat_g": 0.3, "carbs_g": 20.7,
        })
        self.assertEqual(self.run_command("add"), 0)
        estimate_photo.assert_called_once_with(Path("/tmp/my photo.png"), mass_g=None)

    def test_today_rejects_invalid_date_with_russian_hint(self):
        stderr = StringIO()
        with patch("sys.stderr", stderr):
            code = self.run_command("today", "--date", "03.12.2026")
        self.assertEqual(code, 1)
        self.assertIn("ГГГГ-ММ-ДД", stderr.getvalue())

    @patch("main.os.name", "nt")
    @patch("builtins.input", side_effect=["1", '"C:\\Users\\Ivan\\my food.png"', "", ""])
    @patch("main.estimate_photo")
    def test_add_preserves_windows_backslashes_and_strips_quotes(self, estimate_photo, _input):
        estimate_photo.return_value = MealDraft({
            "product": "Яблоко", "mass_g": 150, "calories_kcal": 78,
            "protein_g": 0.45, "fat_g": 0.3, "carbs_g": 20.7,
        })
        self.assertEqual(self.run_command("add"), 0)
        estimate_photo.assert_called_once_with(Path("C:\\Users\\Ivan\\my food.png"), mass_g=None)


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
