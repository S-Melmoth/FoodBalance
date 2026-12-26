"""Store confirmed meals, user profiles, and plans in a per-user SQLite database."""

import json
import math
import os
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping
from contextlib import closing, contextmanager
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import TypeVar, cast
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .nutrition import NUTRIENTS, Questionnaire
from .recognition import NUMERIC_FIELDS, validate_prediction
from .records import (
    DailySummary, DayTotals, Draft, EntryChange, MealEntry, PeriodDay, PeriodStats,
    Prediction, Workout, WorkoutEntry,
)

DB_PATH = Path(os.environ.get("FOODBALANCE_DB") or Path(__file__).resolve().parent.parent / "foodbalance.sqlite3")
Database = str | Path | sqlite3.Connection
OnSaved = Callable[[sqlite3.Connection, str], None]
DEFAULT_TZ = "Europe/Moscow"

SCHEMA = """
CREATE TABLE IF NOT EXISTS food_history (
    user_id TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    product TEXT NOT NULL,
    mass_g REAL,
    calories_kcal REAL,
    protein_g REAL,
    fat_g REAL,
    carbs_g REAL,
    bases_json TEXT,
    PRIMARY KEY (user_id, entry_id)
);
CREATE INDEX IF NOT EXISTS food_history_by_user_time
    ON food_history (user_id, created_at DESC);
CREATE TABLE IF NOT EXISTS saved_plans (
    plan_id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    kind TEXT NOT NULL CHECK (kind IN ('targets', 'week')),
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS saved_plans_by_user_time
    ON saved_plans (user_id, created_at DESC);
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    age_years INTEGER NOT NULL,
    sex TEXT NOT NULL,
    height_cm REAL NOT NULL,
    weight_kg REAL NOT NULL,
    goal TEXT NOT NULL,
    activity TEXT NOT NULL,
    food_preferences TEXT NOT NULL DEFAULT '',
    food_exclusions TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS workouts (
    user_id TEXT NOT NULL,
    workout_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    kind TEXT NOT NULL CHECK (kind IN ('cardio', 'strength')),
    activity_id TEXT NOT NULL,
    activity_name TEXT NOT NULL,
    duration_min REAL NOT NULL,
    estimated_kcal REAL NOT NULL,
    met REAL,
    PRIMARY KEY (user_id, workout_id)
);
CREATE INDEX IF NOT EXISTS workouts_by_user_time
    ON workouts (user_id, created_at DESC);
CREATE TABLE IF NOT EXISTS chat_sessions (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    pending_action TEXT,
    summary TEXT NOT NULL DEFAULT '',
    summarized_through_rowid INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, session_id)
);
CREATE TABLE IF NOT EXISTS telegram_input (
    user_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    draft_id TEXT,
    answers TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_messages (
    message_id TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content TEXT NOT NULL,
    meta TEXT
);
CREATE INDEX IF NOT EXISTS chat_messages_by_session_time
    ON chat_messages (user_id, session_id, created_at ASC);
CREATE TABLE IF NOT EXISTS weight_log (
    user_id TEXT NOT NULL,
    entry_date TEXT NOT NULL,
    weight_kg REAL NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, entry_date)
);
"""


_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: set[tuple[str, int]] = set()
_COLUMN_MIGRATIONS = (
    ("food_history", "bases_json", "TEXT"),
    ("workouts", "met", "REAL"),
)


def _ensure_columns(connection: sqlite3.Connection) -> None:
    for table, column, col_type in _COLUMN_MIGRATIONS:
        existing = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


def _db_exists(db_path: Database) -> bool:
    return isinstance(db_path, sqlite3.Connection) or Path(db_path).expanduser().is_file()


@contextmanager
def _open_history(db_path: Database):
    if isinstance(db_path, sqlite3.Connection):
        # The caller owns the transaction. Running executescript here would commit it.
        yield db_path
        return
    path = Path(db_path).expanduser().resolve()
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        key = (str(path), path.stat().st_ino)
        if key not in _INITIALIZED_DBS:
            with _INIT_LOCK:
                if key not in _INITIALIZED_DBS:
                    connection.execute("PRAGMA journal_mode = WAL")
                    connection.executescript(SCHEMA)
                    _ensure_columns(connection)
                    _INITIALIZED_DBS.add(key)
        yield connection


@contextmanager
def transaction(db_path: str | Path):
    """Lock before reading the draft so two confirmations cannot consume it."""
    with _open_history(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        yield connection


def save_prediction(
    user_id: int | str,
    prediction: Prediction,
    *,
    entry_id: str | None = None,
    bases: list[dict] | None = None,
    db_path: Database = DB_PATH,
) -> str:
    """Reuse entry_id on retries to avoid duplicate meals."""
    result = validate_prediction(prediction)
    if result["product"] is None:
        raise ValueError("Для записи в историю нужно название продукта.")

    if entry_id is None:
        entry_id = uuid4().hex
    values = tuple(result[field] for field in NUMERIC_FIELDS)
    encoded_bases = json.dumps(bases, ensure_ascii=False, allow_nan=False) if bases else None
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO food_history (
                user_id, entry_id, product, mass_g, calories_kcal, protein_g, fat_g, carbs_g, bases_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (user_id, entry_id) DO NOTHING""",
            (str(user_id), entry_id, result["product"], *values, encoded_bases),
        )
    return entry_id


def get_history(
    user_id: int | str, *, limit: int = 20, db_path: Database = DB_PATH
) -> list[MealEntry]:
    """Return a user's recent entries, with the latest first and timestamps in UTC."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit должен быть положительным целым числом.")
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT entry_id, created_at, product, mass_g, calories_kcal, protein_g, fat_g, carbs_g
            FROM food_history WHERE user_id = ?
            ORDER BY created_at DESC, rowid DESC LIMIT ?""",
            (str(user_id), limit),
        )
        return [cast(MealEntry, dict(row)) for row in rows]


def local_timezone(tz_name: str = DEFAULT_TZ) -> tzinfo:
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        if tz_name == DEFAULT_TZ:
            return timezone(timedelta(hours=3))
        raise


def _utc_midnight(day: date, tz: tzinfo) -> str:
    local = datetime.combine(day, time.min, tzinfo=tz)
    return local.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _diary_rows(
    db_path: Database, user_id: int | str, first: date, last: date, tz: tzinfo
) -> tuple[list[MealEntry], list[WorkoutEntry]]:
    """Read an inclusive range of local dates using UTC timestamps in SQLite."""
    if not _db_exists(db_path):
        return [], []
    bounds = (str(user_id), _utc_midnight(first, tz), _utc_midnight(last + timedelta(days=1), tz))
    with _open_history(db_path) as db:
        meals = db.execute(
            """SELECT entry_id, created_at, product, mass_g, calories_kcal, protein_g, fat_g, carbs_g
               FROM food_history WHERE user_id = ? AND created_at >= ? AND created_at < ?
               ORDER BY created_at, rowid""",
            bounds,
        )
        workouts = db.execute(
            """SELECT workout_id, created_at, kind, activity_id, activity_name, duration_min, estimated_kcal
               FROM workouts WHERE user_id = ? AND created_at >= ? AND created_at < ?
               ORDER BY created_at, rowid""",
            bounds,
        )
        return (
            [cast(MealEntry, dict(row)) for row in meals],
            [cast(WorkoutEntry, dict(row)) for row in workouts],
        )


def _day_totals(entries: list[MealEntry], workouts: list[WorkoutEntry]) -> DayTotals:
    totals = dict.fromkeys(NUTRIENTS, 0.0)
    missing_counts = dict.fromkeys(NUTRIENTS, 0)
    for entry in entries:
        for nutrient in NUTRIENTS:
            value = entry[nutrient]
            if value is None:
                missing_counts[nutrient] += 1
            else:
                totals[nutrient] += value
    totals = {nutrient: round(value, 1) for nutrient, value in totals.items()}
    burned_kcal = round(sum(float(w["estimated_kcal"]) for w in workouts), 1)

    return {"totals": totals, "missing_counts": missing_counts, "burned_kcal": burned_kcal}


def get_daily_summary(
    user_id: int | str,
    *,
    target_date: date | None = None,
    tz_name: str = DEFAULT_TZ,
    db_path: Database = DB_PATH,
) -> DailySummary:
    tz = local_timezone(tz_name)
    day = target_date or datetime.now(tz).date()
    entries, workouts = _diary_rows(db_path, user_id, day, day, tz)
    summary = _day_totals(entries, workouts)
    targets = get_saved_targets(user_id, db_path=db_path)
    remaining = None
    if targets is not None:
        budget: dict[str, float] = dict(targets)
        budget["calories_kcal"] += summary["burned_kcal"]
        remaining = {n: round(budget[n] - summary["totals"][n], 1) for n in NUTRIENTS}
    return {
        "date": day.isoformat(),
        "entries": entries,
        "workouts": workouts,
        **summary,
        "targets": targets,
        "remaining": remaining,
    }


def save_plan(user_id: int | str, kind: str, payload: Mapping, *, db_path: Database = DB_PATH) -> str:
    plan_id = uuid4().hex
    with _open_history(db_path) as connection:
        connection.execute(
            "INSERT INTO saved_plans (plan_id, user_id, kind, payload) VALUES (?, ?, ?, ?)",
            (plan_id, str(user_id), kind, json.dumps(payload, ensure_ascii=False, allow_nan=False)),
        )
    return plan_id


def get_plans(user_id: int | str, *, db_path: Database = DB_PATH) -> list[dict]:
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT plan_id, created_at, kind, payload FROM saved_plans
            WHERE user_id = ? ORDER BY created_at DESC, rowid DESC""",
            (str(user_id),),
        )
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]


def delete_plan(
    user_id: int | str, plan_id: str, *, db_path: Database = DB_PATH
) -> bool:
    """Delete a saved weekly menu without touching daily targets."""
    if not isinstance(plan_id, str) or not plan_id.strip():
        raise ValueError("Нужен ID меню.")
    if not _db_exists(db_path):
        return False
    with _open_history(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM saved_plans WHERE user_id = ? AND plan_id = ? AND kind = 'week'",
            (str(user_id), plan_id.strip()),
        )
        return cursor.rowcount > 0


def parse_entry_date(entry_date: date | str | None, tz_name: str = DEFAULT_TZ) -> str:
    if entry_date is None:
        return datetime.now(local_timezone(tz_name)).date().isoformat()
    if isinstance(entry_date, date):
        return entry_date.isoformat()
    if isinstance(entry_date, str):
        try:
            return date.fromisoformat(entry_date.strip()).isoformat()
        except ValueError:
            raise ValueError("Укажи дату в формате ГГГГ-ММ-ДД.") from None
    raise ValueError("Укажи дату в формате ГГГГ-ММ-ДД.")


def weight_on_day(user_id: str, day: str, *, db_path: Database) -> float | None:
    if not _db_exists(db_path):
        return None
    with _open_history(db_path) as db:
        row = db.execute("SELECT weight_kg FROM weight_log WHERE user_id=? AND entry_date=?",
                         (user_id, day)).fetchone()
    return row["weight_kg"] if row else None


def save_weight(
    user_id: int | str,
    weight_kg: float,
    *,
    entry_date: date | str | None = None,
    tz_name: str = DEFAULT_TZ,
    db_path: Database = DB_PATH,
) -> dict:
    if isinstance(weight_kg, bool) or type(weight_kg) not in (int, float) or not math.isfinite(weight_kg) or not 20 <= weight_kg <= 400:
        raise ValueError("Вес должен быть числом от 20 до 400 кг.")
    day = parse_entry_date(entry_date, tz_name)
    value = round(float(weight_kg), 2)
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO weight_log (user_id, entry_date, weight_kg)
            VALUES (?, ?, ?)
            ON CONFLICT (user_id, entry_date) DO UPDATE SET
                weight_kg = excluded.weight_kg,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')""",
            (str(user_id), day, value),
        )
    return {"entry_date": day, "weight_kg": value}


def get_weight_history(
    user_id: int | str, *, limit: int = 90, db_path: Database = DB_PATH
) -> list[dict]:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit должен быть положительным целым числом.")
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT entry_date, weight_kg, updated_at
            FROM weight_log WHERE user_id = ?
            ORDER BY entry_date DESC LIMIT ?""",
            (str(user_id), limit),
        )
        return [dict(row) for row in rows]


def delete_weight(
    user_id: int | str, entry_date: date | str, *, db_path: Database = DB_PATH
) -> bool:
    day = parse_entry_date(entry_date)
    if not _db_exists(db_path):
        return False
    with _open_history(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM weight_log WHERE user_id = ? AND entry_date = ?",
            (str(user_id), day),
        )
        return cursor.rowcount > 0


_Entry = TypeVar("_Entry", MealEntry, WorkoutEntry)


def _group_by_day(rows: list[_Entry], tz: tzinfo) -> dict[date, list[_Entry]]:
    grouped: dict[date, list[_Entry]] = defaultdict(list)
    for row in rows:
        day = datetime.fromisoformat(row["created_at"]).astimezone(tz).date()
        grouped[day].append(row)
    return grouped


def get_period_stats(
    user_id: int | str,
    *,
    days: int = 7,
    end_date: date | None = None,
    tz_name: str = DEFAULT_TZ,
    db_path: Database = DB_PATH,
) -> PeriodStats:
    if type(days) is not int or not 1 <= days <= 90:
        raise ValueError("Период должен быть от 1 до 90 дней.")
    tz = local_timezone(tz_name)
    last_day = end_date or datetime.now(tz).date()
    first_day = last_day - timedelta(days=days - 1)
    entries, workouts = _diary_rows(db_path, user_id, first_day, last_day, tz)
    meals_by_day = _group_by_day(entries, tz)
    workouts_by_day = _group_by_day(workouts, tz)

    daily: list[PeriodDay] = []
    for offset in range(days):
        day = first_day + timedelta(days=offset)
        meals = meals_by_day[day]
        activities = workouts_by_day[day]
        daily.append({
            "date": day.isoformat(),
            "entries_count": len(meals),
            "workouts_count": len(activities),
            **_day_totals(meals, activities),
        })

    logged = [d for d in daily if d["entries_count"] > 0]
    averages = (
        {n: round(sum(d["totals"][n] for d in logged) / len(logged), 1) for n in NUTRIENTS}
        if logged
        else dict.fromkeys(NUTRIENTS, 0.0)
    )
    return {
        "days_count": days,
        "start_date": first_day.isoformat(),
        "end_date": last_day.isoformat(),
        "logged_days": len(logged),
        "total_workouts": sum(d["workouts_count"] for d in daily),
        "total_burned_kcal": round(sum(d["burned_kcal"] for d in daily), 1),
        "averages": averages,
        "targets": get_saved_targets(str(user_id), db_path=db_path),
        "days": daily,
    }


def list_users(*, db_path: Database = DB_PATH) -> list[str]:
    """Return known user IDs across app tables, always including 'local'."""
    users = {"local"}
    if _db_exists(db_path):
        with _open_history(db_path) as connection:
            for table in ("user_profiles", "food_history", "workouts", "saved_plans", "weight_log", "chat_sessions"):
                for row in connection.execute(f"SELECT DISTINCT user_id FROM {table}"):
                    if row[0]:
                        users.add(str(row[0]))
    return sorted(users, key=lambda u: (u != "local", u.casefold()))


def get_saved_targets(user_id: int | str, *, db_path: Database = DB_PATH) -> dict[str, int] | None:
    """Prefer confirmed targets, falling back to the targets of a confirmed menu."""
    if not _db_exists(db_path):
        return None
    with _open_history(db_path) as connection:
        row = connection.execute(
            """SELECT payload FROM saved_plans WHERE user_id = ?
            ORDER BY (kind = 'targets') DESC, created_at DESC, rowid DESC LIMIT 1""",
            (str(user_id),),
        ).fetchone()
        return json.loads(row["payload"])["daily_targets"] if row else None


def save_profile(
    user_id: int | str, answers: Questionnaire, *, db_path: Database = DB_PATH
) -> None:
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO user_profiles (
                user_id, age_years, sex, height_cm, weight_kg, goal, activity,
                food_preferences, food_exclusions
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (user_id) DO UPDATE SET
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                age_years = excluded.age_years,
                sex = excluded.sex,
                height_cm = excluded.height_cm,
                weight_kg = excluded.weight_kg,
                goal = excluded.goal,
                activity = excluded.activity,
                food_preferences = excluded.food_preferences,
                food_exclusions = excluded.food_exclusions""",
            (
                str(user_id),
                answers.age_years,
                answers.sex,
                answers.height_cm,
                answers.weight_kg,
                answers.goal,
                answers.activity,
                answers.food_preferences,
                answers.food_exclusions,
            ),
        )


def get_profile(user_id: int | str, *, db_path: Database = DB_PATH) -> Questionnaire | None:
    if not _db_exists(db_path):
        return None
    with _open_history(db_path) as connection:
        row = connection.execute(
            """SELECT age_years, sex, height_cm, weight_kg, goal, activity,
                food_preferences, food_exclusions
            FROM user_profiles WHERE user_id = ?""",
            (str(user_id),),
        ).fetchone()
        if row is None:
            return None
        return Questionnaire(
            age_years=row["age_years"],
            sex=row["sex"],
            height_cm=row["height_cm"],
            weight_kg=row["weight_kg"],
            goal=row["goal"],
            activity=row["activity"],
            food_preferences=row["food_preferences"],
            food_exclusions=row["food_exclusions"],
        )


def save_workout(
    user_id: int | str,
    workout: Workout,
    *,
    workout_id: str | None = None,
    db_path: Database = DB_PATH,
) -> str:
    """Reuse workout_id on retries to avoid duplicate workouts."""
    if workout_id is None:
        workout_id = uuid4().hex
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO workouts (
                workout_id, user_id, kind, activity_id, activity_name,
                duration_min, estimated_kcal, met
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (user_id, workout_id) DO NOTHING""",
            (
                workout_id,
                str(user_id),
                str(workout["kind"]),
                str(workout["activity_id"]),
                str(workout["activity_name"]),
                float(workout["duration_min"]),
                float(workout["estimated_kcal"]),
                float(workout["met"]) if workout.get("met") is not None else None,
            ),
        )
    return workout_id


def get_workouts(
    user_id: int | str, *, limit: int = 20, db_path: Database = DB_PATH
) -> list[WorkoutEntry]:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit должен быть положительным целым числом.")
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT workout_id, created_at, kind, activity_id, activity_name,
                duration_min, estimated_kcal, met
            FROM workouts WHERE user_id = ?
            ORDER BY created_at DESC, rowid DESC LIMIT ?""",
            (str(user_id), limit),
        )
        return [cast(WorkoutEntry, dict(row)) for row in rows]


def append_chat_message(
    user_id: int | str,
    role: str,
    content: str,
    *,
    session_id: str = "default",
    meta: dict | None = None,
    db_path: Database = DB_PATH,
) -> str:
    message_id = uuid4().hex
    encoded_meta = json.dumps(meta, ensure_ascii=False, allow_nan=False) if meta is not None else None
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO chat_messages (message_id, user_id, session_id, role, content, meta)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (message_id, str(user_id), str(session_id), role, content, encoded_meta),
        )
    return message_id


def get_chat_messages(
    user_id: int | str,
    *,
    session_id: str = "default",
    limit: int = 100,
    db_path: Database = DB_PATH,
) -> list[dict]:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit должен быть положительным целым числом.")
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT message_id, created_at, role, content, meta
            FROM (
                SELECT message_id, created_at, role, content, meta, rowid
                FROM chat_messages
                WHERE user_id = ? AND session_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
            )
            ORDER BY created_at ASC, rowid ASC""",
            (str(user_id), str(session_id), limit),
        )
        return [
            {
                "message_id": row["message_id"],
                "created_at": row["created_at"],
                "role": row["role"],
                "content": row["content"],
                "meta": json.loads(row["meta"]) if row["meta"] else None,
            }
            for row in rows
        ]


def last_dialog_message_id(db_path: Database, user_id: str, session_id: str) -> str | None:
    """Use the same roles and insertion order as the agent's context window."""
    if not _db_exists(db_path):
        return None
    with _open_history(db_path) as db:
        row = db.execute(
            """SELECT message_id FROM chat_messages
               WHERE user_id = ? AND session_id = ? AND role IN ('user', 'assistant')
               ORDER BY rowid DESC LIMIT 1""",
            (user_id, session_id),
        ).fetchone()
        return row["message_id"] if row else None


def get_chat_summary(
    user_id: int | str, *, session_id: str = "default", db_path: Database = DB_PATH
) -> tuple[str, int]:
    if not _db_exists(db_path):
        return "", 0
    with _open_history(db_path) as connection:
        row = connection.execute(
            "SELECT summary, summarized_through_rowid FROM chat_sessions WHERE user_id = ? AND session_id = ?",
            (str(user_id), str(session_id)),
        ).fetchone()
        if not row:
            return "", 0
        return str(row["summary"] or ""), int(row["summarized_through_rowid"] or 0)


def save_chat_summary(
    user_id: int | str,
    summary: str,
    through_rowid: int,
    *,
    session_id: str = "default",
    db_path: Database = DB_PATH,
) -> None:
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO chat_sessions (user_id, session_id, summary, summarized_through_rowid)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (user_id, session_id) DO UPDATE SET
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                summary = excluded.summary,
                summarized_through_rowid = excluded.summarized_through_rowid""",
            (str(user_id), str(session_id), summary.strip(), int(through_rowid)),
        )


def get_unsummarized_chat_messages(
    user_id: int | str,
    *,
    session_id: str = "default",
    after_rowid: int = 0,
    db_path: Database = DB_PATH,
) -> list[dict]:
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT rowid, message_id, created_at, role, content
            FROM chat_messages
            WHERE user_id = ? AND session_id = ? AND rowid > ? AND role IN ('user', 'assistant')
            ORDER BY rowid ASC""",
            (str(user_id), str(session_id), int(after_rowid)),
        )
        return [dict(row) for row in rows]


def get_pending_action(
    user_id: int | str, *, session_id: str = "default", db_path: Database = DB_PATH
) -> Draft | None:
    if not _db_exists(db_path):
        return None
    with _open_history(db_path) as connection:
        row = connection.execute(
            "SELECT pending_action FROM chat_sessions WHERE user_id = ? AND session_id = ?",
            (str(user_id), str(session_id)),
        ).fetchone()
        if not row or not row["pending_action"]:
            return None
        return json.loads(row["pending_action"])


def set_pending_action(
    user_id: int | str,
    action: Draft | None,
    *,
    session_id: str = "default",
    db_path: Database = DB_PATH,
) -> None:
    if action is not None and "draft_id" not in action:
        action = action.copy()
        action["draft_id"] = uuid4().hex
    encoded = json.dumps(action, ensure_ascii=False, allow_nan=False) if action is not None else None
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO chat_sessions (user_id, session_id, pending_action)
            VALUES (?, ?, ?)
            ON CONFLICT (user_id, session_id) DO UPDATE SET
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                pending_action = excluded.pending_action""",
            (str(user_id), str(session_id), encoded),
        )


def clear_chat_session(
    user_id: int | str, *, session_id: str = "default", db_path: Database = DB_PATH
) -> None:
    if not _db_exists(db_path):
        return
    with _open_history(db_path) as connection:
        connection.execute(
            "DELETE FROM chat_messages WHERE user_id = ? AND session_id = ?",
            (str(user_id), str(session_id)),
        )
        connection.execute(
            "DELETE FROM chat_sessions WHERE user_id = ? AND session_id = ?",
            (str(user_id), str(session_id)),
        )


def diary_entry(user_id: str, kind: str, entry_id: str, *, db_path: Database) -> dict:
    if not isinstance(entry_id, str) or not entry_id:
        raise ValueError("Нужен ID записи.")
    if kind == "meal":
        query = """SELECT entry_id, created_at, product, mass_g, calories_kcal, protein_g, fat_g, carbs_g
                   FROM food_history WHERE user_id = ? AND entry_id = ?"""
    elif kind == "workout":
        query = """SELECT workout_id, created_at, kind, activity_id, activity_name, duration_min, estimated_kcal
                   FROM workouts WHERE user_id = ? AND workout_id = ?"""
    else:
        raise ValueError("Нужен тип записи meal или workout.")
    with _open_history(db_path) as db:
        row = db.execute(query, (str(user_id), entry_id)).fetchone()
    if row is None:
        raise ValueError("Запись не найдена.")
    return dict(row)


def diary_bases(user_id: str, entry_id: str, *, db_path: Database) -> list[dict]:
    """Return stored nutrition bases for exact rescaling on subsequent edits."""
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as db:
        row = db.execute(
            "SELECT bases_json FROM food_history WHERE user_id = ? AND entry_id = ?",
            (str(user_id), entry_id),
        ).fetchone()
    if not row or not row["bases_json"]:
        return []
    return json.loads(row["bases_json"])


def apply_entry_change(db: sqlite3.Connection, user_id: str, change: EntryChange) -> None:
    """Reject edits if the row changed after the preview."""
    kind = change["kind"]
    key = (str(user_id), change["entry_id"])
    if diary_entry(user_id, kind, key[1], db_path=db) != change["before"]:
        raise ValueError("Запись уже изменилась. Проверь актуальные данные.")
    after = change["after"]
    if after is None:
        if kind == "meal":
            db.execute("DELETE FROM food_history WHERE user_id = ? AND entry_id = ?", key)
        else:
            db.execute("DELETE FROM workouts WHERE user_id = ? AND workout_id = ?", key)
    elif kind == "meal" and "product" in after:
        prediction = validate_prediction(after)
        db.execute(
            """UPDATE food_history SET product=?, mass_g=?, calories_kcal=?, protein_g=?, fat_g=?, carbs_g=?, bases_json=?
               WHERE user_id=? AND entry_id=?""",
            (prediction["product"], prediction["mass_g"], *(prediction[n] for n in NUTRIENTS),
             json.dumps(change["bases"], allow_nan=False), *key),
        )
    elif kind == "meal":
        db.execute(
            """UPDATE food_history SET mass_g=?, calories_kcal=?, protein_g=?, fat_g=?, carbs_g=?
               WHERE user_id=? AND entry_id=?""",
            (after["mass_g"], *(after[n] for n in NUTRIENTS), *key),
        )
    else:
        db.execute(
            "UPDATE workouts SET duration_min=?, estimated_kcal=? WHERE user_id=? AND workout_id=?",
            (after["duration_min"], after["estimated_kcal"], *key),
        )
