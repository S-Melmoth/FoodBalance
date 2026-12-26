"""HTTP endpoint tests for services/backend/api.py using mocks and no network access."""

import json
import sqlite3
import threading
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from services.backend import api as webapp
from app import (
    Questionnaire,
    get_history,
    get_pending_action,
    get_plans,
    get_profile,
    save_plan,
    save_profile,
)
from app.history import get_daily_summary, save_workout, set_pending_action
from app.workouts import build_workout_entry
from app.recognition import MealDraft


def _multipart(fields: dict[str, str], boundary: str = "----fbtest") -> tuple[bytes, str]:
    chunks = []
    for name, value in fields.items():
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n')
    chunks.append(f"--{boundary}--\r\n")
    return "".join(chunks).encode("utf-8"), f"multipart/form-data; boundary={boundary}"


class WebappTests(TestCase):
    def setUp(self):
        self.targets = {"calories_kcal": 2000, "protein_g": 100, "fat_g": 65, "carbs_g": 250}
        self.profile = Questionnaire(30, "female", 168, 70, "maintain", "light", food_exclusions="арахис")
        self.plan = {
            "daily_targets": self.targets,
            "days": [
                {
                    "weekday": "monday",
                    "meals": {"breakfast": [], "lunch": [], "dinner": []},
                    "totals": {},
                    "difference_from_target": {"calories_kcal": 0},
                    "within_calorie_tolerance": True,
                }
            ]
            * 7,
        }
        self.db = Path(self.enterContext(TemporaryDirectory())) / "web.db"
        save_profile("local", self.profile, db_path=self.db)
        save_plan("local", "targets", {"daily_targets": self.targets}, db_path=self.db)
        self.enterContext(patch.object(webapp, "DB_PATH", self.db))
        for name in (
            "get_profile",
            "get_saved_targets",
            "get_pending_action",
            "confirm_pending_action",
            "cancel_pending_action",
            "save_prediction",
        ):
            self.enterContext(patch.object(webapp, name, partial(getattr(webapp, name), db_path=self.db)))
        self.saved_workouts: list[tuple] = []

        self.enterContext(patch.object(webapp.Handler, "log_message", lambda *_: None))
        self.enterContext(patch.object(webapp, "get_chat_messages", return_value=[]))
        self.enterContext(patch.object(webapp, "plan_week_from_targets", return_value=self.plan))
        self.enterContext(
            patch.object(
                webapp, "save_workout", side_effect=lambda *a, **_: (self.saved_workouts.append(a), "w1")[1]
            )
        )

        self.server = webapp.ThreadingHTTPServer(("127.0.0.1", 0), webapp.Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _get(self, path: str) -> tuple[int, str]:
        with urlopen(self.base + path) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post_json(self, path: str, body: bytes | dict) -> tuple[int, dict]:
        raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
        req = Request(self.base + path, data=raw, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req) as resp:
                return resp.status, json.loads(resp.read())
        except HTTPError as err:
            return err.code, json.loads(err.read())

    def test_get_routes_return_page_workouts_and_chat_state(self):
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn('data-view="chat"', html)
        self.assertIn("/api/week/save", html)
        self.assertNotIn("Справочник нагрузок", html)
        self.assertNotIn('name="activity_id"', html)
        self.assertNotIn("wklist", html)

        status, wk_raw = self._get("/api/workouts")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(wk_raw)["activities"]), 13)

        status, ch_raw = self._get("/api/chat")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(ch_raw)["messages"], [])

        with patch.object(webapp, "get_plans", return_value=[{"kind": "targets", "payload": {}}, {"kind": "week", "payload": self.plan}]):
            status, pl_raw = self._get("/api/plans")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(pl_raw)["plans"]), 1)

    def test_week_endpoint_returns_draft_and_saves_only_via_week_save(self):
        status, data = self._post_json("/api/week", {"food_preferences": "рис", "food_exclusions": "рыба"})
        self.assertEqual(status, 200)
        webapp.plan_week_from_targets.assert_called_once_with(
            self.targets, food_preferences="рис", food_exclusions="арахис, рыба"
        )
        self.assertEqual(len(get_plans("local", db_path=self.db)), 1)
        status, saved = self._post_json("/api/week/save", {"plan": data["plan"]})
        self.assertEqual(status, 200)
        self.assertTrue(saved["ok"])
        week, targets = get_plans("local", db_path=self.db)
        self.assertEqual(week["payload"]["food_exclusions"], "арахис, рыба")
        self.assertEqual(week["payload"]["food_preferences"], "рис")
        self.assertEqual(get_profile("local", db_path=self.db), self.profile)

    def test_profile_change_invalidates_week(self):
        _, data = self._post_json("/api/week", {"food_exclusions": ""})
        self.assertEqual(data["plan"]["food_exclusions"], "арахис")
        save_profile(
            "local",
            Questionnaire(30, "female", 168, 70, "maintain", "light", food_exclusions="молоко"),
            db_path=self.db,
        )
        status, _ = self._post_json("/api/week/save", {"plan": data["plan"]})
        self.assertEqual(status, 400)
        self.assertEqual(len(get_plans("local", db_path=self.db)), 1)

    def test_edit_and_delete_workout_reject_stale_or_foreign_rows(self):
        workout = build_workout_entry("jogging", 30, 70)
        key = save_workout("local", workout, db_path=self.db)
        url = "/api/entries/change"
        row = get_daily_summary("local", db_path=self.db)["workouts"][0]
        change = {"entry_id": key, "kind": "workout", "action": "edit", "amount": 15, "before": row}
        self.assertEqual(self._post_json(url, change)[0], 200)
        change["action"] = "delete"
        self.assertEqual(self._post_json(url, change)[0], 400)
        row = get_daily_summary("local", db_path=self.db)["workouts"][0]
        self.assertEqual(row["estimated_kcal"], 122.5)
        change["before"] = row
        self.assertEqual(self._post_json(url, change)[0], 200)
        save_workout("other", workout, workout_id=key, db_path=self.db)
        self.assertEqual(self._post_json(url, change)[0], 400)
        self.assertEqual(len(get_daily_summary("other", db_path=self.db)["workouts"]), 1)

    def test_web_chat_requires_current_draft_id(self):
        meal = dict(product="Яблоко", mass_g=100, calories_kcal=52, protein_g=0.3, fat_g=0.2, carbs_g=13.8)
        basis = {"mass_g": 100, "nutrients": {k: meal[k] for k in ("calories_kcal", "protein_g", "fat_g", "carbs_g")}}
        set_pending_action("local", {"kind": "meal", "payload": meal, "bases": [basis]}, db_path=self.db)
        draft = get_pending_action("local", db_path=self.db)
        for action in ("confirm", "cancel"):
            for body in ({}, {"draft_id": "old"}):
                status, _ = self._post_json("/api/chat/" + action, body)
                self.assertEqual(status, 400)
                self.assertEqual(get_pending_action("local", db_path=self.db), draft)
        status, _ = self._post_json(
            "/api/chat/confirm", {"draft_id": draft["draft_id"], "edits": {"mass_g": 200}}
        )
        self.assertEqual(status, 200)
        self.assertEqual(get_history("local", db_path=self.db)[0]["calories_kcal"], 104)

    def test_multiple_items_are_previewed_without_saving(self):
        items = MealDraft({"product": "Яйца"}, additional=(MealDraft({"product": "Тост"}),))
        raw, ctype = _multipart({"description": "яйца и тост"})
        req = Request(self.base + "/api/preview", data=raw, headers={"Content-Type": ctype})
        with patch.object(webapp, "describe_meal", return_value=items), urlopen(req) as resp:
            data = json.loads(resp.read())
        self.assertEqual(data["prediction"]["product"], "Яйца")
        self.assertEqual(data["additional"][0]["prediction"]["product"], "Тост")
        self.assertFalse(get_history("local", db_path=self.db))

    @patch("app.workouts.request_json")
    def test_workout_estimates_only_unknown_descriptions(self, estimate):
        url = "/api/workouts"
        status, data = self._post_json(url, {"description": "Бегал трусцой", "duration_min": 30})
        self.assertEqual(status, 200)
        self.assertEqual(data["workout"]["activity_id"], "jogging")
        self.assertEqual(data["workout"]["estimated_kcal"], 245)
        estimate.assert_not_called()

        estimate.return_value = {"kind": "cardio", "met": 4.5}
        custom = {"description": "Бадминтон", "duration_min": 40}
        status, data = self._post_json(url, custom)
        self.assertEqual(status, 200)
        estimate.assert_called_once()
        self.assertEqual(json.loads(estimate.call_args.args[0]), {"description": "Бадминтон", "duration_min": 40})
        self.assertEqual(data["workout"]["activity_name"], custom["description"])
        self.assertEqual(data["workout"]["activity_id"], "custom")
        self.assertEqual(data["workout"]["estimated_kcal"], 163.3)
        self.assertEqual(len(self.saved_workouts), 2)

    @patch("app.workouts.request_json")
    def test_invalid_workout_or_failed_estimate_is_not_saved(self, estimate):
        url = "/api/workouts"
        for description, duration in [("  ", 30), ("Бадминтон", 0), ("Бадминтон", 601), ("Бадминтон", True)]:
            status, _ = self._post_json(url, {"description": description, "duration_min": duration})
            self.assertEqual(status, 400)
        estimate.assert_not_called()
        entry = {"description": "Что-то делал", "duration_min": 30}
        estimate.return_value = {"kind": "unknown", "met": 0}
        status, data = self._post_json(url, entry)
        self.assertEqual(status, 400)
        self.assertIn("Уточни", data["error"])
        for invalid in [None, True, float("nan"), -1, 1000]:
            estimate.return_value = {"kind": "cardio", "met": invalid}
            status, _ = self._post_json(url, entry)
            self.assertEqual(status, 502)
        estimate.side_effect = RuntimeError("Сервис недоступен.")
        status, _ = self._post_json(url, entry)
        self.assertEqual(status, 502)
        self.assertFalse(self.saved_workouts)

    def test_profile_and_workouts_validation_errors_are_russian(self):
        status, err = self._post_json("/api/profile", b"{invalid")
        self.assertEqual(status, 400)
        self.assertIn("Некорректный JSON", err["error"])

        status, err = self._post_json(
            "/api/profile",
            {
                "age_years": 25.5,
                "sex": "female",
                "height_cm": 168,
                "weight_kg": 70,
                "goal": "maintain",
                "activity": "light",
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("корректные числа", err["error"])

        status, created = self._post_json(
            "/api/workouts", {"activity_id": "jogging", "duration_min": 30}
        )
        self.assertEqual(status, 200)
        self.assertEqual(created["workout"]["estimated_kcal"], 245.0)
        self.assertEqual(len(self.saved_workouts), 1)

    def test_runtime_errors_preserve_user_message(self):
        message = "Ответ сервиса оборвался по лимиту токенов."
        with patch.object(webapp, "plan_week_from_targets", side_effect=RuntimeError(message)):
            status, data = self._post_json("/api/week", {})
            self.assertEqual(status, 502)
            self.assertEqual(data, {"error": message})

        with patch.object(webapp, "get_profile", side_effect=RuntimeError(message)):
            with self.assertRaises(HTTPError) as ctx:
                self._get("/api/profile")
            with ctx.exception as response:
                self.assertEqual(response.code, 502)
                self.assertEqual(json.loads(response.read()), {"error": message})

    def test_internal_errors_do_not_expose_details(self):
        with patch.object(webapp, "get_profile", side_effect=sqlite3.OperationalError("private.db")):
            with self.assertRaises(HTTPError) as ctx:
                self._get("/api/profile")
            with ctx.exception as response:
                self.assertEqual(response.code, 500)
                self.assertNotIn("private.db", response.read().decode())
        with patch.object(webapp, "save_workout", side_effect=KeyError("internal_field")):
            status, data = self._post_json("/api/workouts", {"activity_id": "jogging", "duration_min": 20})
            self.assertEqual(status, 500)
            self.assertNotIn("internal_field", data["error"])

    def test_chat_forwards_valid_message_to_agent(self):
        fake = {
            "reply": "Привет!",
            "status": "reply",
            "tool_calls": [],
            "pending_action": None,
            "guard_events": [],
        }
        with patch.object(webapp, "chat_turn", return_value=fake) as mock_turn:
            raw, ctype = _multipart({"message": "Привет"})
            req = Request(self.base + "/api/chat", data=raw, headers={"Content-Type": ctype})
            with urlopen(req) as resp:
                data = json.loads(resp.read())
            self.assertEqual(data["reply"], "Привет!")
            mock_turn.assert_called_once_with("local", "Привет", grams=None)

    def test_chat_revises_open_meal_with_or_without_edit_button(self):
        def send(message, **fields):
            raw, ctype = _multipart({"message": message, **fields})
            req = Request(self.base + "/api/chat", data=raw, headers={"Content-Type": ctype})
            with urlopen(req) as resp:
                return json.loads(resp.read())

        correction = "Шакшука с беконом и цельнозерновым хлебом, маленький раф на сливках"
        model_call = {"tool_calls": [{"name": "preview_meal", "arguments": {"description": correction}}]}
        revision = {
            "product": "Шакшука с беконом, хлебом и рафом", "mass_g": 600, "mass_changed": True,
            "mass_estimated": True, "catalog_id": None, "additional_items": [],
            "per_100g": {"calories_kcal": 140, "protein_g": 6, "fat_g": 8, "carbs_g": 11},
            "ingredients": [
                {"name": "Шакшука с беконом и хлебом", "evidence": "visible", "mass_g": 400,
                 "calories_kcal": 640, "protein_g": 32, "fat_g": 40, "carbs_g": 38},
                {"name": "Раф", "evidence": "visible", "mass_g": 200,
                 "calories_kcal": 200, "protein_g": 4, "fat_g": 8, "carbs_g": 28},
            ],
        }
        with patch.object(webapp, "chat_turn", partial(webapp.chat_turn, db_path=self.db)), \
                patch("app.agent.request_agent_step", return_value=model_call) as agent, \
                patch("app.recognition.request_json", return_value=revision) as recognition:
            send("2 яйца")
            result = send(correction)
            self.assertEqual(result["tool_calls"][0]["tool"], "revise_meal")
            draft = result["pending_action"]
            self.assertEqual(draft["payload"]["calories_kcal"], 840)
            self.assertFalse(draft.get("queue"))
            amended = send("там ещё маленький раф на сливках", revise_draft_id=draft["draft_id"])
            self.assertEqual(amended["pending_action"]["payload"]["calories_kcal"], 840)
            self.assertFalse(amended["pending_action"].get("queue"))
            self.assertIn("Раф", recognition.call_args.args[0])
            agent.assert_called_once()
            with self.assertRaises(HTTPError):
                send("без хлеба", revise_draft_id=draft["draft_id"])
            self.assertEqual(recognition.call_count, 2)

    def test_weights_stats_plan_delete_and_user_isolation(self):
        status, html = self._get("/")
        self.assertEqual(status, 200)
        for token in ("data-view=\"progress\"", "missingNotice", "chatmealedits", "chaterror", "userswitch", "data-del-plan"):
            self.assertIn(token, html)

        # Weight CRUD isolated by X-FoodBalance-User (including Cyrillic user name)
        hdr = {"X-FoodBalance-User": quote("Анна"), "Content-Type": "application/json"}
        req = Request(self.base + "/api/weights", data=json.dumps({"weight_kg": 61.5, "entry_date": "2026-12-20"}).encode(), headers=hdr)
        with urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
        self.assertEqual(self._post_json("/api/weights", {"weight_kg": 70.0, "entry_date": "2026-12-20"})[0], 200)
        self.assertEqual(self._post_json("/api/weights", {"weight_kg": 5})[0], 400)

        req_get = Request(self.base + "/api/weights", headers={"X-FoodBalance-User": quote("Анна")})
        with urlopen(req_get) as resp:
            anna_weights = json.loads(resp.read())["weights"]
        self.assertEqual([w["weight_kg"] for w in anna_weights], [61.5])

        with urlopen(self.base + "/api/users") as resp:
            users = json.loads(resp.read())["users"]
        self.assertIn("local", users)
        self.assertIn("Анна", users)

        self.assertEqual(self._post_json("/api/weights/delete", {"entry_date": "2026-12-20"})[0], 200)
        with urlopen(self.base + "/api/weights") as resp:
            self.assertEqual(json.loads(resp.read())["weights"], [])

        # Period stats
        with urlopen(self.base + "/api/stats?days=7") as resp:
            stats_data = json.loads(resp.read())
        self.assertEqual(stats_data["days_count"], 7)
        self.assertEqual(len(stats_data["days"]), 7)
        with self.assertRaises(HTTPError) as ctx:
            urlopen(self.base + "/api/stats?days=abc")
        self.assertEqual(ctx.exception.code, 400)

        # Delete saved week plan preserves targets
        week_id = save_plan("local", "week", self.plan, db_path=self.db)
        self.assertEqual(self._post_json("/api/plans/delete", {"plan_id": week_id})[0], 200)
        self.assertEqual(self._post_json("/api/plans/delete", {"plan_id": week_id})[0], 400)
        self.assertEqual([p["kind"] for p in get_plans("local", db_path=self.db)], ["targets"])

    def test_cli_web_sync_today_date_preferences_and_chat_hints(self):
        status, html = self._get("/")
        self.assertEqual(status, 200)
        for token in ("todaydate", "prefsform", 'name="product"', "привычными тренировками"):
            self.assertIn(token, html)

        # /api/today accepts ?date=YYYY-MM-DD and rejects invalid format
        status, raw = self._get("/api/today?date=2026-12-03")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["date"], "2026-12-03")
        with self.assertRaises(HTTPError) as ctx:
            self._get("/api/today?date=03.12.2026")
        self.assertEqual(ctx.exception.code, 400)

        # /api/preferences changes prefs/exclusions without touching targets
        status, data = self._post_json("/api/preferences", {"food_preferences": "рыба", "food_exclusions": "арахис, молоко"})
        self.assertEqual(status, 200)
        updated = get_profile("local", db_path=self.db)
        self.assertEqual(updated.food_preferences, "рыба")
        self.assertEqual(updated.food_exclusions, "арахис, молоко")

        # /api/profile without prefs/exclusions preserves them
        status, _ = self._post_json("/api/profile", {
            "age_years": 31, "sex": "female", "height_cm": 168, "weight_kg": 70,
            "goal": "maintain", "activity": "light",
        })
        self.assertEqual(status, 200)
        after_profile = get_profile("local", db_path=self.db)
        self.assertEqual(after_profile.food_preferences, "рыба")
        self.assertEqual(after_profile.food_exclusions, "арахис, молоко")

        # /api/chat rejects image_kind without file
        raw, ctype = _multipart({"message": "оцени", "image_kind": "label"})
        req = Request(self.base + "/api/chat", data=raw, headers={"Content-Type": ctype})
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

        # /api/chat exposes pending_hint and supports text confirmation ("да")
        incomplete = {"product": None, "mass_g": None, "calories_kcal": None, "protein_g": None, "fat_g": None, "carbs_g": None}
        set_pending_action("local", {"kind": "meal", "is_label": True, "payload": incomplete, "notes": []}, db_path=self.db)
        _, ch_raw = self._get("/api/chat")
        self.assertIn("Название:", json.loads(ch_raw)["pending_hint"])

        ready = {"product": "Яблоко", "mass_g": 100, "calories_kcal": 52, "protein_g": 0.3, "fat_g": 0.2, "carbs_g": 13.8}
        set_pending_action("local", {"kind": "meal", "payload": ready, "notes": []}, db_path=self.db)
        raw_ok, ctype_ok = _multipart({"message": "да"})
        req_ok = Request(self.base + "/api/chat", data=raw_ok, headers={"Content-Type": ctype_ok})
        with urlopen(req_ok) as resp:
            confirmed = json.loads(resp.read())
        self.assertTrue(confirmed["ok"])
        self.assertIsNone(get_pending_action("local", db_path=self.db))
        self.assertEqual(get_history("local", db_path=self.db)[0]["product"], "Яблоко")
