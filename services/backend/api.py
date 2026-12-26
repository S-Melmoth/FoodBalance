"""Tiny local browser interface for FoodBalance."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import parse_qs, unquote, urlparse

from app import (
    Questionnaire,
    cancel_pending_action,
    chat_turn,
    clear_chat_session,
    confirm_pending_action,
    daily_targets,
    delete_plan,
    delete_weight,
    format_pending_summary,
    get_chat_messages,
    get_daily_summary,
    get_pending_action,
    get_period_stats,
    get_plans,
    get_profile,
    get_weight_history,
    list_users,
    list_workout_activities,
    save_prediction,
    save_weight,
    save_workout,
)
from app.drafts import (
    entry_change,
    missing_meal_info,
    preference_change,
    save_preferences,
    save_targets,
    save_week,
)
from app.agent import pending_action_from_text, revise_meal_request
from app.history import DB_PATH, apply_entry_change, get_saved_targets, transaction
from app.planning import merge_exclusions, plan_week_from_targets
from app.guardrails import check_input
from app.recognition import FoodLabel, LabelDetected, describe_meal, draft_from_label, estimate_photo, read_label
from app.portions import household_meal
from app.workouts import build_workout_entry

HOST = "127.0.0.1"
PORT = int(os.environ.get("FOODBALANCE_PORT", "8000"))

PAGE_PATH = Path(__file__).resolve().parents[1] / "web" / "index.html"


def _json(handler: BaseHTTPRequestHandler, value: object, status: int = 200) -> None:
    raw = json.dumps(value, ensure_ascii=False).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(raw)


def _parse_optional_grams(raw: str) -> float | None:
    text = raw.strip().replace(",", ".")
    if not text:
        return None
    try:
        grams = float(text)
    except ValueError:
        raise ValueError("Масса должна быть положительным числом.") from None
    if not math.isfinite(grams) or grams <= 0:
        raise ValueError("Масса должна быть положительным числом.")
    return grams


def _user_id(handler: BaseHTTPRequestHandler) -> str:
    raw = unquote(handler.headers.get("X-FoodBalance-User", "")).strip()
    if not raw:
        return "local"
    if len(raw) > 64 or not all(ch.isalnum() or ch in "-_." for ch in raw):
        raise ValueError("Имя профиля: до 64 символов (буквы, цифры, «-», «_», «.»).")
    return raw


class Handler(BaseHTTPRequestHandler):
    server_version = "FoodBalance/1.0"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _body(self) -> bytes:
        raw = self.headers.get("Content-Length", "0")
        if not raw.isascii() or not raw.isdecimal():
            raise ValueError("Некорректный Content-Length.")
        length = int(raw)
        if length > 17 * 1024 * 1024:
            raise ValueError("Запрос слишком большой.")
        return self.rfile.read(length)

    def _data(self) -> dict:
        try:
            data = json.loads(self._body() or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Некорректный JSON в запросе.") from None
        if not isinstance(data, dict):
            raise ValueError("Ожидается JSON-объект.")
        return data

    def _multipart(self, body: bytes) -> dict[str, tuple[str, bytes, str]]:
        if self.headers.get_content_type() != "multipart/form-data" or not self.headers.get_boundary():
            raise ValueError("Ожидается multipart/form-data с параметром boundary.")
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        )
        if not message.is_multipart() or message.defects:
            raise ValueError("Некорректные данные формы.")
        values = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            values[name] = (filename or "", payload, part.get_content_type())
        return values

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/health":
                _json(self, {"ok": True})
                return
            if path == "/":
                if not PAGE_PATH.is_file():
                    self.send_error(404)
                    return
                raw = PAGE_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            user = _user_id(self)
            if path == "/api/today":
                raw_date = parse_qs(parsed.query).get("date", [""])[0].strip()
                target_date = None
                if raw_date:
                    try:
                        target_date = date.fromisoformat(raw_date)
                    except ValueError:
                        raise ValueError("Укажи дату в формате ГГГГ-ММ-ДД, например 2026-12-03.") from None
                _json(self, get_daily_summary(user, target_date=target_date))
            elif path == "/api/workouts":
                _json(self, {"activities": list_workout_activities()})
            elif path == "/api/users":
                _json(self, {"users": [u for u in list_users(db_path=DB_PATH) if not u.startswith("tg:")], "current": user})
            elif path == "/api/weights":
                _json(self, {"weights": get_weight_history(user, limit=90, db_path=DB_PATH)})
            elif path == "/api/stats":
                raw_days = parse_qs(parsed.query).get("days", ["7"])[0]
                if not raw_days.isdecimal():
                    raise ValueError("Параметр days должен быть целым числом.")
                _json(self, get_period_stats(user, days=int(raw_days), db_path=DB_PATH))
            elif path == "/api/chat":
                pending = get_pending_action(user)
                _json(self, {
                    "messages": get_chat_messages(user, limit=100),
                    "pending_action": pending,
                    "pending_summary": format_pending_summary(pending),
                    "pending_hint": missing_meal_info(pending) if pending else "",
                })
            elif path == "/api/profile":
                p = get_profile(user)
                _json(self, {"profile": asdict(p) if p else None, "targets": get_saved_targets(user)})
            elif path == "/api/plans":
                plans = [p for p in get_plans(user) if p["kind"] == "week"]
                _json(self, {"plans": plans})
            else:
                _json(self, {"error": "Не найдено"}, 404)
        except ValueError as error:
            _json(self, {"error": str(error)}, 400)
        except RuntimeError as error:
            _json(self, {"error": str(error)}, 502)
        except Exception:
            self.log_error("Ошибка обработки %s %s", self.command, path)
            _json(self, {"error": "Внутренняя ошибка сервера."}, 500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            user = _user_id(self)
            if path == "/api/preview":
                fields = self._multipart(self._body())
                kind = fields.get("kind", ("", b"text", ""))[1].decode()
                grams_raw = fields.get("grams", ("", b"", ""))[1].decode()
                grams = _parse_optional_grams(grams_raw)
                if kind == "text":
                    description = fields.get("description", ("", b"", ""))[1].decode().strip()
                    draft = (household_meal(description) or describe_meal(description)).with_portion_mass(grams)
                else:
                    filename, content, content_type = fields.get("image", ("", b"", ""))
                    if not filename or not content:
                        raise ValueError("Выбери изображение.")
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png"} or content_type not in {"image/jpeg", "image/png"}:
                        raise ValueError("Нужен файл JPEG или PNG.")
                    label_data = None
                    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                        tmp.write(content)
                        tmp.flush()
                        note = fields.get("note", ("", b"", ""))[1].decode().strip()[:500]
                        extra = {"note": note} if note else {}
                        if kind == "photo":
                            try:
                                draft = estimate_photo(tmp.name, mass_g=grams, detect_label=True, **extra)
                            except LabelDetected:
                                kind = "label"
                        if kind == "label":
                            try:
                                label = read_label(tmp.name, **extra)
                            except RuntimeError:
                                label = FoodLabel(None, None, None)
                            draft, estimated_nutrients, calculation_per_100g = draft_from_label(label, grams)
                            estimate_data = None
                            if estimated_nutrients:
                                estimate_data = {
                                    "per_100g": {"mass_g": 100, **estimated_nutrients},
                                    "calculation_per_100g": calculation_per_100g,
                                    "per_serving": None,
                                }
                                serving_mass = label.per_serving.mass_g if label.per_serving else None
                                if serving_mass:
                                    estimate_data["per_serving"] = {
                                        "mass_g": serving_mass,
                                        **{key: (value * serving_mass / 100) for key, value in estimated_nutrients.items()},
                                    }
                            label_data = {
                                "product": label.product,
                                "per_100g": ({"mass_g": label.per_100g.mass_g, **label.per_100g.nutrients} if label.per_100g else None),
                                "per_serving": ({"mass_g": label.per_serving.mass_g, **label.per_serving.nutrients} if label.per_serving else None),
                                "estimate": estimate_data,
                            }
                        elif kind != "photo":
                            raise ValueError("Неизвестный тип добавления.")
                response = {
                    "prediction": draft.prediction,
                    "bases": [asdict(basis) for basis in draft.bases],
                    "notes": list(draft.notes),
                }
                if draft.additional:
                    response["additional"] = [
                        {"prediction": item.prediction, "bases": [asdict(b) for b in item.bases], "notes": item.notes}
                        for item in draft.additional
                    ]
                if kind == "label":
                    response["label"] = label_data
                _json(self, response)
            elif path == "/api/entries/change":
                data = self._data()
                with transaction(DB_PATH) as db:
                    change = entry_change(user, data.get("kind"), data.get("entry_id"),
                                          data.get("action"), data.get("amount"), db_path=db)
                    original = change["payload"]["before"]
                    if data.get("before") != original:
                        raise ValueError("Запись изменилась. Обнови дневник.")
                    apply_entry_change(db, user, change["payload"])
                _json(self, {"ok": True})
            elif path == "/api/save":
                prediction = self._data().get("prediction", {})
                save_prediction(user, prediction)
                _json(self, {"ok": True})
            elif path == "/api/profile":
                d = self._data()
                try:
                    age_raw = d["age_years"]
                    height_raw = float(d["height_cm"])
                    weight_raw = float(d["weight_kg"])
                    if isinstance(age_raw, bool) or not float(age_raw).is_integer():
                        raise ValueError
                    age_years = int(age_raw)
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Проверь возраст, рост и вес — нужны корректные числа.") from None
                update_prefs = "food_preferences" in d
                update_excl = "food_exclusions" in d
                answers = Questionnaire(
                    age_years=age_years, sex=str(d.get("sex", "")), height_cm=height_raw,
                    weight_kg=weight_raw, goal=str(d.get("goal", "")), activity=str(d.get("activity", "")),
                    food_preferences=str(d.get("food_preferences") or "").strip(),
                    food_exclusions=str(d.get("food_exclusions") or "").strip(),
                )
                targets = daily_targets(answers)
                with transaction(DB_PATH) as db:
                    save_targets(db, user, answers, update_preferences=update_prefs, update_exclusions=update_excl)
                _json(self, {"ok": True, "targets": targets})
            elif path == "/api/preferences":
                d = self._data()
                with transaction(DB_PATH) as db:
                    profile = get_profile(user, db_path=db)
                    if not profile:
                        raise ValueError("Сначала заполни форму «Мои цели».")
                    prefs = str(d.get("food_preferences") if d.get("food_preferences") is not None else profile.food_preferences).strip()
                    excl = str(d.get("food_exclusions") if d.get("food_exclusions") is not None else profile.food_exclusions).strip()
                    draft = preference_change(profile, prefs, excl)
                    save_preferences(db, user, draft["payload"])
                _json(self, {"ok": True, "food_preferences": prefs, "food_exclusions": excl})
            elif path == "/api/weights":
                d = self._data()
                try:
                    raw_weight = d["weight_kg"]
                    if isinstance(raw_weight, bool):
                        raise ValueError
                    weight_kg = float(raw_weight)
                except (KeyError, TypeError, ValueError, OverflowError):
                    raise ValueError("Вес должен быть числом от 20 до 400 кг.") from None
                entry = save_weight(user, weight_kg, entry_date=d.get("entry_date"), db_path=DB_PATH)
                _json(self, {"ok": True, "weight": entry})
            elif path == "/api/weights/delete":
                d = self._data()
                deleted = delete_weight(user, d.get("entry_date"), db_path=DB_PATH)
                _json(self, {"ok": True, "deleted": deleted})
            elif path == "/api/plans/delete":
                d = self._data()
                deleted = delete_plan(user, d.get("plan_id"), db_path=DB_PATH)
                if not deleted:
                    raise ValueError("Меню не найдено.")
                _json(self, {"ok": True})
            elif path == "/api/workouts":
                d = self._data()
                profile = get_profile(user)
                if profile is None:
                    raise ValueError("Сначала заполни форму «Мои цели» — для расчёта калорий нужен вес.")
                try:
                    if isinstance(d.get("duration_min"), bool):
                        raise ValueError
                    duration = float(d["duration_min"])
                except (KeyError, TypeError, ValueError, OverflowError):
                    raise ValueError("Длительность тренировки должна быть числом.") from None
                entry = build_workout_entry(
                    str(d.get("activity_id") or ""),
                    duration,
                    profile.weight_kg,
                    description=d.get("description", ""),
                )
                workout_id = save_workout(user, entry)
                _json(self, {"ok": True, "workout_id": workout_id, "workout": entry})
            elif path == "/api/chat":
                fields = self._multipart(self._body())
                message = fields.get("message", ("", b"", ""))[1].decode().strip()
                image_kind = fields.get("image_kind", ("", b"", ""))[1].decode().strip() or None
                grams = _parse_optional_grams(fields.get("grams", ("", b"", ""))[1].decode())
                filename, content, content_type = fields.get("image", ("", b"", ""))
                revise_id = fields.get("revise_draft_id", ("", b"", ""))[1].decode().strip()
                if image_kind and not (filename and content):
                    raise ValueError("Выбери файл изображения или смени вложение на «Без фото».")
                if revise_id:
                    if filename and content:
                        raise ValueError("Для правки состава отправь только текст.")
                    res = chat_turn(
                        user, message, expected_draft_id=revise_id,
                        direct_tool=revise_meal_request(check_input(message).text, call_id="edit"),
                    )
                elif filename and content:
                    suffix = Path(filename).suffix.lower()
                    if suffix not in {".jpg", ".jpeg", ".png"} or content_type not in {"image/jpeg", "image/png"}:
                        raise ValueError("Нужен файл JPEG или PNG.")
                    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                        tmp.write(content)
                        tmp.flush()
                        res = chat_turn(
                            user,
                            message,
                            image_path=tmp.name,
                            image_kind=image_kind or "photo",
                            grams=grams,
                        )
                else:
                    pending_now = get_pending_action(user) if message else None
                    action = pending_action_from_text(message)
                    if pending_now and action:
                        finish = cancel_pending_action if action == "cancel" else confirm_pending_action
                        res = finish(user, draft_id=pending_now["draft_id"])
                    else:
                        res = chat_turn(user, message, grams=grams)
                pending = res.get("pending_action")
                _json(self, {
                    **res,
                    "pending_summary": format_pending_summary(pending),
                    "pending_hint": missing_meal_info(pending) if pending else "",
                })
            elif path in {"/api/chat/confirm", "/api/chat/cancel"}:
                d = self._data()
                draft_id = d.get("draft_id")
                if not isinstance(draft_id, str) or not draft_id:
                    raise ValueError("Обнови чат и проверь актуальный черновик.")
                if path == "/api/chat/confirm":
                    result = confirm_pending_action(user, draft_id=draft_id, edits=d.get("edits"))
                else:
                    result = cancel_pending_action(user, draft_id=draft_id)
                _json(self, result)
            elif path == "/api/chat/reset":
                clear_chat_session(user)
                _json(self, {"ok": True})
            elif path == "/api/week":
                d = self._data()
                targets = get_saved_targets(user)
                if targets is None:
                    raise ValueError("Сначала заполни форму «Мои цели».")
                profile = get_profile(user)
                default_prefs = profile.food_preferences if profile else ""
                prefs = str(d.get("food_preferences", default_prefs) or "").strip()
                excl = merge_exclusions(profile.food_exclusions if profile else "", d.get("food_exclusions") or "")
                plan = plan_week_from_targets(targets, food_preferences=prefs, food_exclusions=excl)
                plan = {**plan, "food_preferences": prefs, "food_exclusions": excl}
                _json(self, {"ok": True, "plan": plan})
            elif path == "/api/week/save":
                plan = self._data().get("plan")
                if not isinstance(plan, dict) or not isinstance(plan.get("days"), list) or len(plan["days"]) != 7:
                    raise ValueError("Некорректный черновик меню.")
                with transaction(DB_PATH) as db:
                    save_week(db, user, plan)
                _json(self, {"ok": True})
            else:
                _json(self, {"error": "Не найдено"}, 404)
        except ValueError as error:
            _json(self, {"error": str(error)}, 400)
        except RuntimeError as error:
            _json(self, {"error": str(error)}, 502)
        except Exception:
            self.log_error("Ошибка обработки %s %s", self.command, path)
            _json(self, {"error": "Внутренняя ошибка сервера."}, 500)


def main() -> None:
    print(f"FoodBalance открыт: http://{HOST}:{PORT}")
    print("Остановить сервер: Ctrl+C")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
