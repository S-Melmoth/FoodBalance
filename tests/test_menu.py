import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from app import Questionnaire, daily_targets, plan_week
from app.catalog import read_catalog
from app.planning import MEALS, WEEKDAYS


class NutritionTests(TestCase):
    def setUp(self):
        self.answers = Questionnaire(30, "female", 168, 68, "maintain", "light")

    def test_mifflin_and_daily_macronutrients(self):
        self.assertEqual(daily_targets(self.answers), {
            "calories_kcal": 1951, "protein_g": 98, "fat_g": 65, "carbs_g": 244,
        })
        male = replace(self.answers, sex="male")
        self.assertEqual(daily_targets(male)["calories_kcal"], 2179)

    def test_goal_and_activity_adjust_the_target(self):
        expected = {"lose": 1701, "maintain": 1951, "gain": 2201}
        for goal, calories in expected.items():
            with self.subTest(goal=goal):
                self.assertEqual(daily_targets(replace(self.answers, goal=goal))["calories_kcal"], calories)
        active = replace(self.answers, activity="moderate")
        self.assertGreater(daily_targets(active)["calories_kcal"], 1951)

    def test_supported_age_boundaries(self):
        for age in (18, 78):
            self.assertGreater(daily_targets(replace(self.answers, age_years=age))["calories_kcal"], 0)

    def test_invalid_questionnaire(self):
        for answers in (
            replace(self.answers, age_years=17),
            replace(self.answers, age_years=79),
            replace(self.answers, height_cm=0),
            replace(self.answers, weight_kg=float("nan")),
            replace(self.answers, weight_kg=45, goal="lose"),
        ):
            with self.subTest(answers=answers), self.assertRaises(ValueError):
                daily_targets(answers)


class CatalogTests(TestCase):
    def test_packaged_catalog_and_weighted_recipe(self):
        catalog = read_catalog()
        self.assertEqual(catalog.source, "mock")
        self.assertGreaterEqual(len(catalog.items), 70)
        recipe = catalog.items["buckwheat_chicken_bowl"]
        self.assertEqual(recipe["portion_g"], 380)
        self.assertAlmostEqual(recipe["per_100g"]["fat_g"] * 3.8, 16.45)
        self.assertAlmostEqual(recipe["per_100g"]["calories_kcal"] * 3.8, 469.5)

    def test_rejects_duplicate_ids_unknown_ingredients_and_invalid_nutrition(self):
        food = {"id": "a", "name": "Продукт", "portion_g": 50, "per_100g": {
            "calories_kcal": 100, "protein_g": 1, "fat_g": 2, "carbs_g": 3,
        }}
        missing = {"id": "b", "name": "Рецепт", "ingredients_g": {"unknown": 100}}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.json"
            for foods, recipes in (
                ([food, food], []), ([food], [missing]), ([{**food, "portion_g": -1}], []),
                ([{**food, "per_100g": {**food["per_100g"], "fat_g": -1}}], []),
            ):
                with self.subTest(foods=foods, recipes=recipes):
                    path.write_text(json.dumps({"source": "test", "foods": foods, "recipes": recipes}))
                    with self.assertRaises(ValueError):
                        read_catalog(path)


class PlanningTests(TestCase):
    def setUp(self):
        self.answers = Questionnaire(
            30, "female", 168, 68, "maintain", "light",
            preferred_food_ids=("buckwheat",), excluded_food_ids=("walnuts", "tomato"),
        )
        self.day = {
            "breakfast": [["oatmeal", 400], ["yogurt", 300], ["apple", 200]],
            "lunch": [["turkey_bulgur_bowl", 650]],
            "dinner": [["salmon_quinoa", 600], ["lentils", 150]],
        }

    @patch("app.planning.request_json")
    def test_structured_week_has_named_days_three_meals_and_meal_totals(self, request):
        portions = [{"food_id": "apple", "grams": 150}]
        days = [{"weekday": weekday, **dict.fromkeys(MEALS, portions)} for weekday in reversed(WEEKDAYS)]
        request.return_value = {"days": days, "extra_foods": []}
        plan = plan_week(self.answers)
        request.assert_called_once()
        schema = request.call_args.kwargs["response_schema"]
        self.assertEqual(schema["properties"]["days"]["items"]["required"], ["weekday", *MEALS])
        self.assertEqual([day["weekday"] for day in plan["days"]], list(WEEKDAYS))
        self.assertEqual(plan["days"][0]["meal_totals"]["breakfast"]["calories_kcal"], 78)
        self.assertEqual(plan["days"][0]["totals"]["calories_kcal"], 234)
        days[0]["weekday"] = "monday"
        with self.assertRaisesRegex(RuntimeError, "ровно один раз"):
            plan_week(self.answers)

    @patch("app.planning.request_json")
    def test_peanut_and_recipes_with_it_are_removed_before_request(self, request):
        answers = replace(self.answers, excluded_food_ids=(), food_preferences="рыбка", food_exclusions="арахис")
        request.return_value = {"days": [self.day] * 7, "excluded_ids": [], "unresolved_exclusions": []}
        plan_week(answers)
        prompt = request.call_args.args[0]
        sent = json.loads(prompt.rsplit("\n\n", 1)[1])
        ids = {option["id"] for option in sent["catalog"]}
        self.assertTrue({"peanut_butter", "banana_peanut_oats"}.isdisjoint(ids))
        self.assertIn("banana_peanut_oats", sent["excluded_catalog"])
        self.assertIn("СТРОГОЕ ПРАВИЛО", prompt)
        day = {**self.day, "breakfast": [["banana_peanut_oats", 300]]}
        request.return_value["days"] = [day] * 7
        with self.assertRaisesRegex(RuntimeError, "нарушает исключения"):
            plan_week(answers)

    @patch("app.planning.request_json")
    def test_peanut_free_mix_is_checked_by_ingredients(self, request):
        answers = replace(self.answers, excluded_food_ids=(), food_exclusions="арахис")
        mix = {
            "id": "extra_nut_mix", "name": "Смесь орехов (без арахиса)", "portion_g": 30,
            "per_100g": {"calories_kcal": 610, "protein_g": 19, "fat_g": 55, "carbs_g": 15},
            "ingredient_ids": ["almonds", "walnuts"],
        }
        day = {**self.day, "breakfast": [["extra_nut_mix", 30]]}
        request.return_value = {"days": [day] * 7, "extra_foods": [mix],
                                "excluded_ids": [], "unresolved_exclusions": []}
        plan = plan_week(answers)
        self.assertEqual(plan["days"][0]["meal_totals"]["breakfast"]["calories_kcal"], 183)
        for ingredients, message in ((["almonds", "peanut_butter"], "нарушает исключения"),
                                     ([], "нужен список ингредиентов")):
            with self.subTest(ingredients=ingredients), self.assertRaisesRegex(RuntimeError, message):
                mix["ingredient_ids"] = ingredients
                plan_week(answers)

    @patch("app.planning.request_json")
    def test_selects_from_filtered_catalog_and_recomputes_totals(self, request):
        request.return_value = {"days": [self.day] * 7}
        plan = plan_week(replace(self.answers, activity="moderate"))
        request.assert_called_once()
        prompt = request.call_args.args[0]
        sent = json.loads(prompt.rsplit("\n\n", 1)[1])
        ids = {option["id"] for option in sent["catalog"]}
        self.assertTrue({"turkey_bulgur_bowl", "salmon_quinoa"}.issubset(ids))
        self.assertFalse({"walnuts", "oatmeal_apple_walnut", "tomato", "vegetables", "buckwheat_chicken_bowl"} & ids)
        self.assertEqual(sent["preferred_ids"], ["buckwheat"])
        self.assertNotIn("weight_kg", sent)
        self.assertEqual(len(plan["days"]), 7)
        self.assertEqual(plan["catalog_source"], "mock")
        expected_kcal = round(280 + 192 + 104 + 469.1 / 422 * 650 + 623.6 / 450 * 600 + 174, 1)
        first = plan["days"][0]
        self.assertAlmostEqual(first["totals"]["calories_kcal"], expected_kcal)
        self.assertAlmostEqual(first["difference_from_target"]["calories_kcal"], expected_kcal - 2199)
        self.assertTrue(first["within_calorie_tolerance"])

    @patch("app.planning.request_json")
    def test_rejects_bad_model_output(self, request):
        for result in (
            {"days": [self.day] * 6},
            {"days": [{**self.day, "lunch": [["tomato", 100]]}] * 7},
            {"days": [{**self.day, "lunch": [["buckwheat_chicken_bowl", 250]]}] * 7},
            {"days": [{**self.day, "lunch": [["apple", 0]]}] * 7},
            {"days": [{**self.day, "lunch": [["apple", 100], ["apple", 150]]}] * 7},
            {"days": [{**self.day, "lunch": [["apple", 10000]]}] * 7},
        ):
            with self.subTest(result=result), self.assertRaises(RuntimeError):
                request.return_value = result
                plan_week(self.answers)

    @patch("app.planning.request_json")
    def test_menu_accepts_model_food_and_calculates_nutrition(self, request):
        extra = {
            "id": "extra_passionfruit", "name": "Маракуйя", "portion_g": 100,
            "per_100g": {"calories_kcal": 97, "protein_g": 2.2, "fat_g": 0.7, "carbs_g": 23.4},
            "ingredient_ids": [],
        }
        day = {**self.day, "breakfast": [["extra_passionfruit", 200]], "lunch": [["apple", 100]],
               "dinner": [["apple", 100]]}
        request.return_value = {"days": [day] * 7, "extra_foods": [extra]}
        plan = plan_week(self.answers)
        request.assert_called_once()
        first = plan["days"][0]
        self.assertEqual(first["totals"]["calories_kcal"], 298)
        self.assertEqual(first["meals"]["breakfast"][0]["nutrition_source"], "model")
        self.assertEqual(first["meals"]["breakfast"][0]["per_100g"], extra["per_100g"])

    @patch("app.planning.request_json")
    def test_menu_accepts_model_food_in_an_object_instead_of_an_array(self, request):
        answers = replace(self.answers, excluded_food_ids=(), food_preferences="рыбка", food_exclusions="арахис")
        extra = {
            "id": "extra_hake", "name": "Хек запеченный", "portion_g": 150,
            "per_100g": {"calories_kcal": 86, "protein_g": 16.6, "fat_g": 2.2, "carbs_g": 0},
            "ingredient_ids": [],
        }
        day = {**self.day, "lunch": [["extra_hake", 150]]}
        for extra_foods in (extra, {"extra_hake": {key: value for key, value in extra.items() if key != "id"}}):
            with self.subTest(extra_foods=extra_foods):
                request.return_value = {"days": [day] * 7, "extra_foods": extra_foods,
                                        "excluded_ids": ["peanut_butter"], "unresolved_exclusions": []}
                plan = plan_week(answers)
                item, = plan["days"][0]["meals"]["lunch"]
                self.assertEqual(item["name"], "Хек запеченный")

    @patch("app.planning.request_json")
    def test_null_or_empty_extra_foods_means_no_new_items(self, request):
        for extra_foods in (None, {}):
            with self.subTest(extra_foods=extra_foods):
                request.return_value = {"days": [self.day] * 7, "extra_foods": extra_foods}
                self.assertEqual(len(plan_week(self.answers)["days"]), 7)

    @patch("app.planning.request_json")
    def test_menu_rejects_external_dish_with_excluded_ingredient(self, request):
        extra = {
            "id": "extra_tomato_toast", "name": "Тост с томатами", "portion_g": 100,
            "per_100g": {"calories_kcal": 120, "protein_g": 3, "fat_g": 3, "carbs_g": 20},
            "ingredient_ids": ["tomato"],
        }
        day = {**self.day, "lunch": [["extra_tomato_toast", 100]]}
        request.return_value = {"days": [day] * 7, "extra_foods": [extra]}
        with self.assertRaisesRegex(RuntimeError, "нарушает исключения"):
            plan_week(self.answers)

    @patch("app.planning.request_json")
    def test_menu_rejects_missing_or_invalid_extra_food_data(self, request):
        day = {**self.day, "lunch": [["extra_unknown", 100]]}
        request.return_value = {"days": [day] * 7}
        with self.assertRaisesRegex(RuntimeError, "без данных о составе и КБЖУ"):
            plan_week(self.answers)
        request.return_value["extra_foods"] = [{
            "id": "extra_unknown", "name": "Новая позиция", "portion_g": 100,
            "per_100g": {"calories_kcal": 100, "protein_g": -2, "fat_g": 0, "carbs_g": 21},
            "ingredient_ids": [],
        }]
        with self.assertRaisesRegex(RuntimeError, "Некорректные КБЖУ"):
            plan_week(self.answers)

    @patch("app.planning.request_json")
    def test_flags_underfilled_day(self, request):
        light_day = {meal: [["apple", 150]] for meal in self.day}
        request.return_value = {"days": [light_day] * 7}
        first = plan_week(self.answers)["days"][0]
        self.assertEqual(first["totals"]["calories_kcal"], 234)
        self.assertFalse(first["within_calorie_tolerance"])

    @patch("app.planning.request_json")
    def test_free_text_preferences_and_exclusions_use_one_request(self, request):
        answers = replace(self.answers, excluded_food_ids=(), food_preferences="Люблю рыбу",
                          food_exclusions="Без грецких орехов")
        request.return_value = {"days": [self.day] * 7, "excluded_ids": ["walnuts"], "unresolved_exclusions": []}
        plan = plan_week(answers)
        request.assert_called_once()
        model_input = json.loads(request.call_args.args[0].rsplit("\n\n", 1)[1])
        self.assertEqual(model_input["food_preferences"], "Люблю рыбу")
        self.assertEqual(model_input["food_exclusions"], "Без грецких орехов")
        self.assertEqual(plan["excluded_foods"], ["Грецкие орехи"])

    @patch("app.planning.request_json")
    def test_free_text_exclusions_reject_conflicts_and_require_clarification(self, request):
        answers = replace(self.answers, excluded_food_ids=(), food_exclusions="Без грецких орехов")
        day = {**self.day, "breakfast": [["oatmeal_apple_walnut", 300]]}
        request.return_value = {"days": [day] * 7, "excluded_ids": ["walnuts"], "unresolved_exclusions": []}
        with self.assertRaisesRegex(RuntimeError, "нарушает исключения"):
            plan_week(answers)
        request.return_value["unresolved_exclusions"] = ["орехи"]
        with self.assertRaisesRegex(RuntimeError, "Уточни"):
            plan_week(answers)

    @patch("app.planning.request_json")
    def test_exclusion_absent_from_catalog_is_allowed_without_error(self, request):
        answers = replace(self.answers, excluded_food_ids=(), food_exclusions="Без свинины")
        request.return_value = {"days": [self.day] * 7, "excluded_ids": [], "unresolved_exclusions": []}
        plan = plan_week(answers)
        self.assertEqual(plan["excluded_notes"], "Без свинины")
        self.assertNotIn("excluded_foods", plan)

    @patch("app.planning.request_json")
    def test_extra_food_matching_catalog_name_aliases_safely_and_allows_larger_portion(self, request):
        extra_dup = {
            "id": "extra_apple_dup", "name": "Яблоко", "portion_g": 150,
            "per_100g": {"calories_kcal": 999, "protein_g": 0, "fat_g": 0, "carbs_g": 0},
            "ingredient_ids": [],
        }
        extra_soup = {
            "id": "extra_soup", "name": "Суп овощной", "portion_g": 150,
            "per_100g": {"calories_kcal": 40, "protein_g": 1.5, "fat_g": 1, "carbs_g": 6},
            "ingredient_ids": [],
        }
        day = {**self.day, "breakfast": [["extra_apple_dup", 100]], "lunch": [["extra_soup", 500]]}
        request.return_value = {"days": [day] * 7, "extra_foods": [extra_dup, extra_soup]}
        plan = plan_week(self.answers)
        breakfast_item, = plan["days"][0]["meals"]["breakfast"]
        self.assertEqual(breakfast_item["id"], "apple")
        self.assertEqual(plan["days"][0]["meal_totals"]["breakfast"]["calories_kcal"], 52)
        self.assertEqual(plan["days"][0]["meal_totals"]["lunch"]["calories_kcal"], 200)

    @patch("app.planning.request_json")
    def test_id_only_meals_fit_grams_to_targets(self, request):
        day = {
            "breakfast": ["oatmeal", "yogurt", "apple"],
            "lunch": ["turkey_bulgur_bowl", "beet_feta_salad"],
            "dinner": ["salmon_quinoa", "broccoli"],
        }
        request.return_value = {"days": [day] * 7, "extra_foods": []}
        plan = plan_week(self.answers)
        first = plan["days"][0]
        self.assertTrue(first["within_calorie_tolerance"])
        self.assertTrue(all(item["mass_g"] > 0 for meal in first["meals"].values() for item in meal))
