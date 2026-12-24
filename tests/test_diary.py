import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from app import Questionnaire, get_daily_summary, get_history, get_profile, save_plan, save_prediction, save_profile
from app import describe_meal, predict_food, read_label
from app import gemma
from app.history import local_timezone
from app.recognition import FoodLabel, NutritionBasis, draft_from_label, estimate_photo


class HistoryTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.db = Path(folder) / "history.sqlite3"
        self.prediction = {
            "product": "Яблоко", "mass_g": None, "calories_kcal": None,
            "protein_g": None, "fat_g": None, "carbs_g": None,
        }

    def test_partial_entries_and_user_isolation(self):
        save_prediction(123, self.prediction, db_path=self.db)
        self.assertEqual(get_history(456, db_path=self.db), [])
        entry, = get_history(123, db_path=self.db)
        self.assertEqual(entry["product"], "Яблоко")
        self.assertIsNone(entry["mass_g"])
        self.assertIsNone(entry["calories_kcal"])
        self.assertTrue(entry["created_at"].endswith("Z"))

    def test_retries_keep_one_entry_per_user(self):
        def save(_):
            return save_prediction(123, self.prediction, entry_id="photo-1", db_path=self.db)

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(save, range(8))), ["photo-1"] * 8)
        save_prediction(456, self.prediction, entry_id="photo-1", db_path=self.db)
        self.assertEqual(len(get_history(123, db_path=self.db)), 1)
        self.assertEqual(len(get_history(456, db_path=self.db)), 1)

    def test_history_returns_latest_first_and_supports_limit(self):
        save_prediction(123, self.prediction, db_path=self.db)
        second = save_prediction(123, {**self.prediction, "mass_g": 150}, db_path=self.db)
        entry, = get_history(123, limit=1, db_path=self.db)
        self.assertEqual(entry["entry_id"], second)
        self.assertEqual(entry["mass_g"], 150)

    def test_rejects_missing_product(self):
        with self.assertRaises(ValueError):
            save_prediction(123, {**self.prediction, "product": None}, db_path=self.db)

    def test_profile_and_daily_summary_with_moscow_boundaries(self):
        answers = Questionnaire(
            30, "female", 168, 68, "maintain", "light",
            food_preferences="рыба", food_exclusions="арахис",
        )
        save_profile("u1", answers, db_path=self.db)
        self.assertEqual(get_profile("u1", db_path=self.db), answers)
        self.assertIsNone(get_profile("u2", db_path=self.db))

        save_plan("u1", "targets", {"daily_targets": {
            "calories_kcal": 2000, "protein_g": 100, "fat_g": 70, "carbs_g": 240,
        }}, db_path=self.db)
        save_prediction("u1", {
            "product": "Ужин вчера", "mass_g": 200, "calories_kcal": 300,
            "protein_g": 20, "fat_g": 10, "carbs_g": 30,
        }, entry_id="e1", db_path=self.db)
        save_prediction("u1", {
            "product": "Поздний перекус", "mass_g": 100, "calories_kcal": 200,
            "protein_g": 10, "fat_g": 5, "carbs_g": 25,
        }, entry_id="e2", db_path=self.db)
        save_prediction("u1", {
            "product": "Обед", "mass_g": 250, "calories_kcal": 500,
            "protein_g": 35, "fat_g": None, "carbs_g": 45,
        }, entry_id="e3", db_path=self.db)

        with sqlite3.connect(self.db) as conn:
            # 20:30Z on Dec 2 = 23:30 MSK on Dec 2 (previous day)
            conn.execute("UPDATE food_history SET created_at = '2026-12-02T20:30:00.000Z' WHERE entry_id = 'e1'")
            # 22:30Z on Dec 2 = 01:30 MSK on Dec 3 (target day)
            conn.execute("UPDATE food_history SET created_at = '2026-12-02T22:30:00.000Z' WHERE entry_id = 'e2'")
            # 10:00Z on Dec 3 = 13:00 MSK on Dec 3 (target day)
            conn.execute("UPDATE food_history SET created_at = '2026-12-03T10:00:00.000Z' WHERE entry_id = 'e3'")

        summary = get_daily_summary("u1", target_date=date(2026, 12, 3), db_path=self.db)
        self.assertEqual([e["entry_id"] for e in summary["entries"]], ["e2", "e3"])
        self.assertEqual(summary["totals"]["calories_kcal"], 700.0)
        self.assertEqual(summary["totals"]["fat_g"], 5.0)
        self.assertEqual(summary["missing_counts"]["fat_g"], 1)
        self.assertEqual(summary["remaining"]["calories_kcal"], 1300.0)

    def test_local_timezone_falls_back_when_zoneinfo_missing(self):
        from zoneinfo import ZoneInfoNotFoundError
        with patch("app.history.ZoneInfo", side_effect=ZoneInfoNotFoundError("missing")):
            tz = local_timezone()
        self.assertEqual(tz.utcoffset(None).total_seconds(), 3 * 3600)


class RecognitionTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.image = Path(folder) / "photo.PNG"
        self.image.write_bytes(b"image-bytes-for-mocked-provider")
        self.prediction = {
            "product": " Яблоко ", "mass_g": 150, "calories_kcal": 78,
            "protein_g": None, "fat_g": None, "carbs_g": 20.7,
        }
        self.request = self.enterContext(patch("app.recognition.request_json"))

    def test_sends_single_image_and_normalizes_response(self):
        component = {key: value for key, value in self.prediction.items() if key != "product"}
        self.request.return_value = {
            "status": "estimated", "ingredients": [{"name": " Яблоко ", "evidence": "visible", **component}],
            "total": {**component, "calories_kcal": 999}, "uncertainties": ["Нет масштаба"],
        }
        result = predict_food(self.image)
        self.request.assert_called_once()
        mime_type, image_data = self.request.call_args.kwargs["image"]
        self.assertEqual(mime_type, "image/png")
        self.assertEqual(image_data, self.image.read_bytes())
        self.assertEqual(self.request.call_args.kwargs["model"], "gemma-4-31b-it")
        self.assertIn("ассистент для оценки состава", self.request.call_args.kwargs["system_instruction"])
        self.assertEqual(result, {**self.prediction, "product": "Яблоко"})

    def test_photo_uses_dish_name_and_scales_to_known_mass_in_one_call(self):
        self.request.return_value = {
            "status": "estimated", "dish_name": "Курица с картошкой",
            "ingredients": [
                {"name": "Курица", "evidence": "visible", "mass_g": 100,
                 "calories_kcal": 180, "protein_g": 27, "fat_g": 8, "carbs_g": 0},
                {"name": "Картошка", "evidence": "visible", "mass_g": 50,
                 "calories_kcal": 45, "protein_g": 1, "fat_g": 0, "carbs_g": 10},
            ], "total": None, "uncertainties": [],
        }
        result = predict_food(self.image, mass_g=200)
        self.request.assert_called_once()
        self.assertIn("200 г", self.request.call_args.args[0])
        self.assertIn("dish_name", self.request.call_args.kwargs["response_schema"]["required"])
        self.assertEqual(result["product"], "Курица с картошкой")
        self.assertEqual(result["mass_g"], 200)
        self.assertEqual(result["calories_kcal"], 300)

    def test_photo_rejects_bad_known_mass_before_request(self):
        with self.assertRaises(ValueError):
            predict_food(self.image, mass_g=0)
        self.request.assert_not_called()

    def test_all_unknown_is_a_valid_photo_result(self):
        self.request.return_value = {
            "status": "cannot_estimate", "ingredients": [], "total": None, "uncertainties": ["Нет еды"],
        }
        self.assertEqual(predict_food(self.image), dict.fromkeys(self.prediction))

    def test_rejects_invalid_prediction(self):
        for mass in (-1, True, float("nan"), "150"):
            with self.subTest(mass=mass), self.assertRaises(RuntimeError):
                component = {key: value for key, value in self.prediction.items() if key != "product"}
                self.request.return_value = {
                    "status": "estimated", "ingredients": [
                        {"name": "Яблоко", "evidence": "visible", **component, "mass_g": mass},
                    ],
                    "total": None, "uncertainties": [],
                }
                predict_food(self.image)

    def test_rejects_invalid_file_before_network(self):
        with self.assertRaises(ValueError):
            predict_food(self.image.with_suffix(".txt"))
        with self.assertRaises(ValueError):
            predict_food(self.image.with_name("missing.png"))
        folder_png = self.image.with_name("dir.png")
        folder_png.mkdir()
        with self.assertRaises(ValueError):
            predict_food(folder_png)
        self.image.write_bytes(b"")
        with self.assertRaises(ValueError):
            predict_food(self.image)
        self.image.write_bytes(b"x" * 20)
        with patch("app.recognition.MAX_IMAGE_BYTES", 10), self.assertRaisesRegex(ValueError, "слишком большой"):
            predict_food(self.image)
        self.request.assert_not_called()

    def test_label_uses_the_printed_serving_and_rescales_other_amounts(self):
        self.request.return_value = {
            "product": None,
            "per_100g": {"calories_kcal": 539, "protein_g": 6.3, "fat_g": 30.9, "carbs_g": 57.5},
            "per_serving": {"mass_g": 15, "calories_kcal": 80, "protein_g": 0.9, "fat_g": 4.6, "carbs_g": 8.6},
        }
        label = read_label(self.image)
        self.request.assert_called_once()
        self.assertIsNone(label.draft().prediction["calories_kcal"])
        draft = label.draft(15)
        self.assertEqual(draft.prediction["calories_kcal"], 80)
        edited = draft.corrected({"product": "Nutella", "mass_g": 30})
        self.assertEqual(edited.prediction["calories_kcal"], 161.7)
        self.assertEqual(edited.prediction["fat_g"], 9.27)

    def test_empty_column_never_overrides_printed_serving(self):
        values = {"calories_kcal": 120, "protein_g": 4, "fat_g": 0, "carbs_g": 20}
        label = FoodLabel("Хлеб", NutritionBasis(100, dict.fromkeys(values)), NutritionBasis(50, values))
        draft, estimate, per_100g = draft_from_label(label, 100)
        self.request.assert_not_called()
        self.assertIsNone(estimate)
        self.assertEqual(per_100g["calories_kcal"], 240)
        self.assertEqual(draft.prediction["calories_kcal"], 240)
        self.assertEqual(draft.prediction["fat_g"], 0)
        self.assertEqual(draft.corrected({"mass_g": 75}).prediction["calories_kcal"], 180)

    def test_label_with_unknown_serving_mass_cannot_be_scaled(self):
        self.request.return_value = {"product": "Печенье", "per_100g": None, "per_serving": {
            "mass_g": None, "calories_kcal": 80, "protein_g": None, "fat_g": 4, "carbs_g": 10,
        }}
        label = read_label(self.image)
        self.assertEqual(label.per_serving.nutrients["calories_kcal"], 80)
        self.assertIsNone(label.draft(30).prediction["calories_kcal"])

    def test_label_rejects_invalid_columns(self):
        self.request.return_value = {"product": "Печенье", "per_100g": None, "per_serving": {
            "mass_g": 0, "calories_kcal": 80, "protein_g": None, "fat_g": 4, "carbs_g": 10,
        }}
        with self.assertRaisesRegex(RuntimeError, "этикетку"):
            read_label(self.image)

    def test_text_uses_catalog_and_recalculates_after_correction(self):
        self.request.return_value = {"product": "Яблоко", "mass_g": 150, "catalog_id": "apple"}
        draft = describe_meal("150 г яблока")
        self.request.assert_called_once()
        self.assertNotIn("image", self.request.call_args.kwargs)
        self.assertEqual(draft.prediction["calories_kcal"], 78)
        self.assertEqual(draft.corrected({"mass_g": 200}).prediction["calories_kcal"], 104)
        self.assertEqual(draft.corrected({"product": "Груша"}).prediction["calories_kcal"], 85.5)
        self.assertIsNone(draft.corrected({"product": "Редкое блюдо"}).prediction["calories_kcal"])

    def test_text_without_weight_or_catalog_match_leaves_missing_values(self):
        self.request.return_value = {"product": "Сырник", "mass_g": None, "catalog_id": None}
        draft = describe_meal("Один сырник")
        self.assertEqual(draft.prediction["product"], "Сырник")
        self.assertIsNone(draft.prediction["mass_g"])
        self.assertIsNone(draft.corrected({"mass_g": 60}).prediction["calories_kcal"])
        self.request.return_value["catalog_id"] = "unknown_product"
        with self.assertRaisesRegex(RuntimeError, "ID вне справочника"):
            describe_meal("Один сырник")

    def test_text_estimates_unknown_dish_with_model_nutrition_and_recalculates(self):
        self.request.return_value = {
            "product": "борщ", "mass_g": 300, "catalog_id": None,
            "per_100g": {"calories_kcal": 60, "protein_g": 3, "fat_g": 2.5, "carbs_g": 6},
        }
        draft = describe_meal("300 г борща")
        self.assertEqual(draft.prediction["product"], "Борщ")
        self.assertEqual(draft.source, "Приблизительная оценка")
        self.assertEqual(draft.prediction["calories_kcal"], 180)
        self.assertEqual(draft.corrected({"mass_g": 400}).prediction["calories_kcal"], 240)
        renamed = draft.corrected({"product": "Борщ со сметаной"})
        self.assertEqual(renamed.prediction["product"], "Борщ со сметаной")
        self.assertEqual(renamed.prediction["calories_kcal"], 180)

    def test_photo_sums_known_ingredient_values_even_when_one_component_is_none(self):
        self.request.return_value = {
            "status": "estimated", "dish_name": "Салат с соусом",
            "ingredients": [
                {"name": "Овощи", "evidence": "visible", "mass_g": 150,
                 "calories_kcal": 45, "protein_g": 2, "fat_g": 0.5, "carbs_g": 8},
                {"name": "Соус", "evidence": "assumed", "mass_g": 20,
                 "calories_kcal": 50, "protein_g": None, "fat_g": 5, "carbs_g": 1},
            ],
            "total": None, "uncertainties": [],
        }
        draft = estimate_photo(self.image)
        self.assertEqual(draft.prediction["calories_kcal"], 95)
        self.assertEqual(draft.prediction["protein_g"], 2)
        self.assertEqual(draft.prediction["fat_g"], 5.5)

    def test_photo_draft_preserves_ingredients_and_rescales_on_mass_edit(self):
        self.request.return_value = {
            "status": "estimated", "dish_name": "Омлет",
            "ingredients": [
                {"name": "Яйца", "evidence": "visible", "mass_g": 150,
                 "calories_kcal": 240, "protein_g": 18, "fat_g": 18, "carbs_g": 1.5},
                {"name": "Масло", "evidence": "assumed", "mass_g": 10,
                 "calories_kcal": 90, "protein_g": 0, "fat_g": 10, "carbs_g": 0},
            ],
            "total": None, "uncertainties": [],
        }
        draft = estimate_photo(self.image)
        self.assertEqual(len(draft.ingredients), 2)
        self.assertEqual(draft.prediction["mass_g"], 160)
        edited = draft.corrected({"mass_g": 320})
        self.assertEqual(edited.prediction["calories_kcal"], 660)
        self.assertEqual(edited.prediction["protein_g"], 36)

    def test_label_does_not_mix_nutrients_across_different_columns(self):
        label = FoodLabel(
            "Продукт",
            NutritionBasis(100, {"calories_kcal": 400, "protein_g": None, "fat_g": 10, "carbs_g": 60}),
            NutritionBasis(20, {"calories_kcal": 80, "protein_g": 2, "fat_g": 2, "carbs_g": 12}),
        )
        draft = label.draft(50)
        self.assertEqual(draft.prediction["calories_kcal"], 200)
        self.assertIsNone(draft.prediction["protein_g"])


class GemmaTests(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.env_file = Path(folder) / ".env"
        self.enterContext(patch.object(gemma, "ENV_FILE", self.env_file))
        self.enterContext(patch.dict("os.environ", {}, clear=True))
        self.log = self.enterContext(patch.object(gemma, "_log_vlm"))
        self.urlopen = self.enterContext(patch.object(gemma, "urlopen"))

    @staticmethod
    def response(content, finish_reason="STOP"):
        response = {"candidates": [{"content": {"parts": [
            {"text": "internal text", "thought": True}, {"text": content},
        ]}, "finishReason": finish_reason}]}
        return BytesIO(json.dumps(response).encode("utf-8"))

    def test_http_status_identifies_credentials_without_error_details(self):
        self.env_file.write_text("NEURALDEEP_API_KEY=test")
        for code in (401, 403):
            self.urlopen.side_effect = HTTPError("https://example.test", code, "", {}, BytesIO())
            with self.assertRaises(RuntimeError):
                gemma.request_json("Меню")
            self.assertEqual(self.log.call_args.args[-1], f"status={code} reason=credentials_or_permissions")

    def test_agent_rejects_abnormal_finish_instead_of_using_partial_reply(self):
        self.env_file.write_text("NEURALDEEP_API_KEY=test")
        for reason in ("content_filter", "error", "length", "tool_calls"):
            choice = {"finish_reason": reason, "message": {"content": "partial"}}
            self.urlopen.return_value = BytesIO(json.dumps({"choices": [choice]}).encode())
            with self.subTest(reason=reason), self.assertRaises(RuntimeError):
                gemma.request_agent_step([], [], system_instruction="sys")

    def test_sends_json_request_and_reads_key_from_dotenv(self):
        self.env_file.write_text('GEMINI_API_KEY="unit-test-placeholder"\n')
        self.urlopen.return_value = self.response('{"days": []}')
        self.assertEqual(gemma.request_json("Меню", max_tokens=3000), {"days": []})
        request = self.urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, f"https://generativelanguage.googleapis.com/v1beta/models/{gemma.MODEL}:generateContent")
        self.assertNotIn("?", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "unit-test-placeholder")
        self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 3000)
        self.assertTrue(payload["contents"][0]["parts"][0]["text"].startswith("Меню"))

    @patch.dict("os.environ", {"GEMINI_API_KEY": "unit-test-placeholder"})
    def test_sends_inline_image_and_accepts_fenced_json(self):
        self.urlopen.return_value = self.response('```json\n{"product":"Груша"}\n```')
        self.assertEqual(gemma.request_json("Что на фото?", image=("image/png", b"test"), max_tokens=512),
                         {"product": "Груша"})
        request = self.urlopen.call_args.args[0]
        parts = json.loads(request.data)["contents"][0]["parts"]
        self.assertEqual(parts[0]["inline_data"]["mime_type"], "image/png")
        self.assertEqual(base64.b64decode(parts[0]["inline_data"]["data"]), b"test")
        self.assertTrue(parts[1]["text"].startswith("Что на фото?"))

    @patch.dict("os.environ", {"GEMINI_API_KEY": "unit-test-placeholder"})
    def test_extracts_fenced_json_with_crlf_and_surrounding_text(self):
        self.urlopen.return_value = self.response('Вот ответ:\r\n```JSON\r\n{"ok": true}\r\n```')
        self.assertEqual(gemma.request_json("Тест"), {"ok": True})

    @patch.dict("os.environ", {"GEMINI_API_KEY": "unit-test-placeholder"})
    def test_photo_model_uses_only_image_and_passes_json_schema(self):
        self.urlopen.return_value = self.response('{}')
        schema = {"type": "object"}
        gemma.request_json(None, image=("image/png", b"test"), model="gemma-4-31b-it",
                           system_instruction="photo prompt", response_schema=schema)
        request = self.urlopen.call_args.args[0]
        self.assertIn("/gemma-4-31b-it:generateContent", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "unit-test-placeholder")
        body = json.loads(request.data)
        self.assertEqual(len(body["contents"][0]["parts"]), 1)
        self.assertEqual(body["systemInstruction"]["parts"], [{"text": "photo prompt"}])
        self.assertEqual(body["generationConfig"]["responseJsonSchema"], schema)
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")

    def test_reports_missing_key_before_network(self):
        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            gemma.request_json("Меню", max_tokens=100)
        self.urlopen.assert_not_called()

    @patch("app.gemma.sys.platform", "darwin")
    @patch("app.gemma.ssl.get_default_verify_paths")
    @patch("app.gemma.ssl.create_default_context")
    def test_macos_uses_system_ca_when_python_has_no_default_bundle(self, create_context, default_paths):
        default_paths.return_value.cafile = None
        self.env_file.touch()
        with patch.object(gemma, "MACOS_CA_FILE", self.env_file):
            self.assertIs(gemma._tls_context(), create_context.return_value)
        create_context.return_value.load_verify_locations.assert_called_once_with(cafile=str(self.env_file))

    @patch.dict("os.environ", {"GEMINI_API_KEY": "unit-test-placeholder"})
    def test_rejects_truncated_or_malformed_output(self):
        for content, finish_reason, message in (
            ("{}", "MAX_TOKENS", "лимиту"), ("bad", "STOP", "JSON"), ("", "SAFETY", "SAFETY"),
        ):
            with self.subTest(finish_reason=finish_reason), self.assertRaisesRegex(RuntimeError, message):
                self.urlopen.return_value = self.response(content, finish_reason)
                gemma.request_json("Меню", max_tokens=100)

    @patch.dict("os.environ", {"GEMINI_API_KEY": "unit-test-placeholder"})
    def test_http_error_shows_provider_detail_without_key(self):
        body = BytesIO(json.dumps({"error": {"message": "Unsupported parameter for unit-test-placeholder"}}).encode())
        self.urlopen.side_effect = HTTPError(gemma.API_URL, 400, "bad request", {}, body)
        with self.assertRaises(RuntimeError) as raised:
            gemma.request_json("Меню", max_tokens=100)
        self.assertIn("HTTP 400", str(raised.exception))
        self.assertIn("Unsupported parameter", str(raised.exception))
        self.assertNotIn("unit-test-placeholder", str(raised.exception))
        self.assertTrue(body.closed)
        self.urlopen.assert_called_once()

    @patch.dict("os.environ", {"GEMINI_API_KEY": "unit-test-placeholder"})
    def test_reports_http_and_network_failures(self):
        self.urlopen.side_effect = HTTPError(gemma.API_URL, 429, "quota", {}, BytesIO())
        with self.assertRaisesRegex(RuntimeError, "429"):
            gemma.request_json("Меню", max_tokens=100)
        self.urlopen.side_effect = URLError("network unavailable")
        with self.assertRaisesRegex(RuntimeError, "Не удалось получить ответ"):
            gemma.request_json("Меню", max_tokens=100)

    @patch.dict("os.environ", {
        "GEMINI_API_KEY": "google-key",
        "NEURALDEEP_API_KEY": "nd-secret-key",
    })
    def test_falls_back_to_google_when_neuraldeep_fails(self):
        self.urlopen.side_effect = [
            HTTPError("https://api.neuraldeep.ru/v1/chat/completions", 429, "quota", {}, BytesIO()),
            self.response('{"ok": true}'),
        ]
        result = gemma.request_json(
            "Оцени",
            image=("image/png", b"img"),
            system_instruction="sys",
            response_schema={"type": "object"},
            max_tokens=500,
        )
        self.assertEqual(result, {"ok": True})
        self.assertEqual(self.urlopen.call_count, 2)
        nd_req = self.urlopen.call_args_list[0].args[0]
        self.assertEqual(nd_req.full_url, "https://api.neuraldeep.ru/v1/chat/completions")
        self.assertEqual(nd_req.get_header("Authorization"), "Bearer nd-secret-key")
        body = json.loads(nd_req.data)
        self.assertEqual(body["model"], "gemma-4-31b-noreason")
        self.assertEqual(body["messages"][0], {"role": "system", "content": "sys"})
        self.assertEqual(body["messages"][1]["content"][1]["image_url"]["url"], "data:image/png;base64,aW1n")
        self.assertEqual(body["response_format"]["type"], "json_schema")
        google_req = self.urlopen.call_args_list[1].args[0]
        self.assertIn("generativelanguage.googleapis.com", google_req.full_url)

    @patch.dict("os.environ", {"NEURALDEEP_API_KEY": "nd-secret-key"})
    def test_uses_neuraldeep_directly_and_masks_key_on_error(self):
        body = BytesIO(json.dumps({"error": {"message": "Bad key nd-secret-key"}}).encode())
        self.urlopen.side_effect = HTTPError("https://api.neuraldeep.ru/v1/chat/completions", 401, "auth", {}, body)
        with self.assertRaises(RuntimeError) as raised:
            gemma.request_json("Меню")
        self.assertIn("NeuralDeep вернул HTTP 401", str(raised.exception))
        self.assertNotIn("nd-secret-key", str(raised.exception))

    @patch.dict("os.environ", {
        "GEMINI_API_KEY": "google-key",
        "NEURALDEEP_API_KEY": "nd-secret-key",
    })
    def test_reports_service_unavailable_when_both_providers_fail(self):
        self.urlopen.side_effect = [
            URLError("neuraldeep down"),
            HTTPError(gemma.API_URL, 429, "quota", {}, BytesIO()),
        ]
        with self.assertRaises(RuntimeError) as raised:
            gemma.request_json("Меню")
        message = str(raised.exception)
        self.assertTrue(message.startswith("Не сработали оба провайдера."))
        self.assertIn("NeuralDeep: Не удалось получить ответ. Сервис недоступен.", message)
        self.assertIn("Google AI Studio: Google AI Studio вернул HTTP 429.", message)
        self.assertNotIn("google-key", message)
        self.assertNotIn("nd-secret-key", message)

    @patch.dict("os.environ", {
        "GEMINI_API_KEY": "google-key",
        "NEURALDEEP_API_KEY": "nd-secret-key",
    })
    def test_simplifies_schema_for_google_but_keeps_full_for_neuraldeep(self):
        schema = {
            "type": "object",
            "properties": {
                "days": {
                    "type": "array",
                    "minItems": 7,
                    "maxItems": 7,
                    "items": {"type": "string"},
                }
            },
        }
        self.urlopen.side_effect = [
            HTTPError("https://api.neuraldeep.ru/v1/chat/completions", 429, "quota", {}, BytesIO()),
            self.response('{"days": []}'),
        ]
        gemma.request_json("Меню", response_schema=schema)
        nd_body = json.loads(self.urlopen.call_args_list[0].args[0].data)
        google_body = json.loads(self.urlopen.call_args_list[1].args[0].data)
        google_days = google_body["generationConfig"]["responseJsonSchema"]["properties"]["days"]
        nd_days = nd_body["response_format"]["json_schema"]["schema"]["properties"]["days"]
        self.assertNotIn("minItems", google_days)
        self.assertNotIn("maxItems", google_days)
        self.assertEqual(nd_days["minItems"], 7)
        self.assertEqual(nd_days["maxItems"], 7)

    @patch.dict("os.environ", {
        "GEMINI_API_KEY": "google-key",
        "NEURALDEEP_API_KEY": "nd-secret-key",
    })
    def test_native_tool_calling_on_neuraldeep_and_google_fallback(self):
        tools = [{
            "type": "function",
            "function": {
                "name": "get_user_state",
                "description": "Read state",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }]
        messages = [
            {"role": "user", "content": "Какой баланс?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "get_user_state", "arguments": {}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "get_user_state", "content": '{"kcal": 100}'},
        ]
        nd_resp = BytesIO(json.dumps({
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_user_state", "arguments": "{}"}}],
                },
            }],
        }).encode("utf-8"))
        self.urlopen.return_value = nd_resp
        step = gemma.request_agent_step(messages, tools, system_instruction="sys")
        self.assertEqual(step["tool_calls"], [{"id": "c2", "name": "get_user_state", "arguments": {}}])
        nd_payload = json.loads(self.urlopen.call_args.args[0].data)
        self.assertEqual(nd_payload["tool_choice"], "auto")
        self.assertEqual(nd_payload["messages"][-1]["role"], "tool")

        google_resp = BytesIO(json.dumps({
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [
                    {"thought": True, "text": "internal"},
                    {"functionCall": {"name": "get_user_state", "args": {}}},
                ]},
            }],
        }).encode("utf-8"))
        self.urlopen.side_effect = [
            HTTPError("https://api.neuraldeep.ru/v1/chat/completions", 503, "down", {}, BytesIO()),
            google_resp,
        ]
        step_g = gemma.request_agent_step(messages, tools, system_instruction="sys")
        self.assertEqual(step_g["content"], "")
        self.assertEqual(step_g["tool_calls"][0]["id"], "gcall_1_get_user_state")
        self.assertEqual(step_g["tool_calls"][0]["name"], "get_user_state")
        g_payload = json.loads(self.urlopen.call_args_list[-1].args[0].data)
        self.assertNotIn("additionalProperties", g_payload["tools"][0]["functionDeclarations"][0]["parameters"])
        self.assertIn("functionResponse", g_payload["contents"][-1]["parts"][0])
