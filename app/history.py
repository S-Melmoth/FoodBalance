"""Store confirmed meals, user profiles, and plans in a per-user SQLite database."""

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .nutrition import NUTRIENTS, Questionnaire
from .recognition import NUMERIC_FIELDS, validate_prediction

DB_PATH = Path(__file__).resolve().parent.parent / "foodbalance.sqlite3"
Database = str | Path | sqlite3.Connection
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
    notes TEXT NOT NULL DEFAULT '',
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
"""


def _db_exists(db_path: Database) -> bool:
    return isinstance(db_path, sqlite3.Connection) or Path(db_path).expanduser().is_file()


def _migrate_workouts_pk(connection: sqlite3.Connection) -> None:
    """Upgrade legacy workouts table with global PK (workout_id) to (user_id, workout_id)."""
    pk_cols = {
        row["name"]: row["pk"]
        for row in connection.execute("PRAGMA table_info(workouts)").fetchall()
    }
    if pk_cols.get("workout_id") == 1 and not pk_cols.get("user_id"):
        connection.executescript(
            """ALTER TABLE workouts RENAME TO workouts_legacy;
            CREATE TABLE workouts (
                user_id TEXT NOT NULL,
                workout_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                kind TEXT NOT NULL CHECK (kind IN ('cardio', 'strength')),
                activity_id TEXT NOT NULL,
                activity_name TEXT NOT NULL,
                duration_min REAL NOT NULL,
                estimated_kcal REAL NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (user_id, workout_id)
            );
            INSERT INTO workouts (
                user_id, workout_id, created_at, kind, activity_id,
                activity_name, duration_min, estimated_kcal, notes
            ) SELECT
                user_id, workout_id, created_at, kind, activity_id,
                activity_name, duration_min, estimated_kcal, notes
            FROM workouts_legacy;
            DROP TABLE workouts_legacy;
            CREATE INDEX IF NOT EXISTS workouts_by_user_time
                ON workouts (user_id, created_at DESC);"""
        )


def _migrate_chat_sessions_summary(connection: sqlite3.Connection) -> None:
    cols = {row["name"] for row in connection.execute("PRAGMA table_info(chat_sessions)").fetchall()}
    if "summary" not in cols:
        connection.execute("ALTER TABLE chat_sessions ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
    if "summarized_through_rowid" not in cols:
        connection.execute("ALTER TABLE chat_sessions ADD COLUMN summarized_through_rowid INTEGER NOT NULL DEFAULT 0")


@contextmanager
def _open_history(db_path: Database):
    if isinstance(db_path, sqlite3.Connection):
        # The caller owns the transaction. Running executescript here would commit it.
        yield db_path
        return
    with closing(sqlite3.connect(Path(db_path).expanduser())) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.executescript(SCHEMA)
        _migrate_workouts_pk(connection)
        _migrate_chat_sessions_summary(connection)
        yield connection


@contextmanager
def transaction(db_path: str | Path):
    """Lock before reading the draft so two confirmations cannot consume it."""
    with _open_history(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        yield connection


def save_prediction(
    user_id: int | str,
    prediction: dict[str, str | float | None],
    *,
    entry_id: str | None = None,
    db_path: Database = DB_PATH,
) -> str:
    """Save after confirmation. Reuse entry_id on retries to avoid duplicates."""
    result = validate_prediction(prediction)
    if result["product"] is None:
        raise ValueError("Для записи в историю нужно название продукта.")

    if entry_id is None:
        entry_id = uuid4().hex
    values = tuple(result[field] for field in NUMERIC_FIELDS)
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO food_history (
                user_id, entry_id, product, mass_g, calories_kcal, protein_g, fat_g, carbs_g
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (user_id, entry_id) DO NOTHING""",
            (str(user_id), entry_id, result["product"], *values),
        )
    return entry_id


def get_history(
    user_id: int | str, *, limit: int = 20, db_path: Database = DB_PATH
) -> list[dict]:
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
        return [dict(row) for row in rows]


def local_timezone(tz_name: str = DEFAULT_TZ) -> tzinfo:
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        if tz_name == DEFAULT_TZ:
            return timezone(timedelta(hours=3))
        raise


def get_daily_summary(
    user_id: int | str,
    *,
    target_date: date | None = None,
    tz_name: str = DEFAULT_TZ,
    db_path: Database = DB_PATH,
) -> dict:
    """Summarize logged nutrition for one local day and compare with saved targets."""
    tz = local_timezone(tz_name)
    day = target_date or datetime.now(tz).date()
    start_utc = datetime.combine(day, time.min, tzinfo=tz).astimezone(timezone.utc)
    end_utc = start_utc + timedelta(days=1)
    start_iso = start_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    end_iso = end_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    entries: list[dict] = []
    workouts: list[dict] = []
    if _db_exists(db_path):
        with _open_history(db_path) as connection:
            rows = connection.execute(
                """SELECT entry_id, created_at, product, mass_g, calories_kcal, protein_g, fat_g, carbs_g
                FROM food_history
                WHERE user_id = ? AND created_at >= ? AND created_at < ?
                ORDER BY created_at ASC, rowid ASC""",
                (str(user_id), start_iso, end_iso),
            )
            entries = [dict(row) for row in rows]
            workout_rows = connection.execute(
                """SELECT workout_id, created_at, kind, activity_id, activity_name,
                    duration_min, estimated_kcal, notes
                FROM workouts
                WHERE user_id = ? AND created_at >= ? AND created_at < ?
                ORDER BY created_at ASC, rowid ASC""",
                (str(user_id), start_iso, end_iso),
            )
            workouts = [dict(row) for row in workout_rows]

    totals = dict.fromkeys(NUTRIENTS, 0.0)
    missing_counts = dict.fromkeys(NUTRIENTS, 0)
    for entry in entries:
        for nutrient in NUTRIENTS:
            value = entry.get(nutrient)
            if value is None:
                missing_counts[nutrient] += 1
            else:
                totals[nutrient] += value
    totals = {nutrient: round(value, 1) for nutrient, value in totals.items()}
    burned_kcal = round(sum(float(w["estimated_kcal"]) for w in workouts), 1)

    targets = get_saved_targets(str(user_id), db_path=db_path)
    remaining = None
    if targets is not None:
        remaining = {
            nutrient: round(
                targets[nutrient] + (burned_kcal if nutrient == "calories_kcal" else 0.0) - totals[nutrient],
                1,
            )
            for nutrient in NUTRIENTS
        }
    return {
        "date": day.isoformat(),
        "entries": entries,
        "workouts": workouts,
        "burned_kcal": burned_kcal,
        "totals": totals,
        "missing_counts": missing_counts,
        "targets": targets,
        "remaining": remaining,
    }


def save_plan(user_id: int | str, kind: str, payload: dict, *, db_path: Database = DB_PATH) -> str:
    """Save a confirmed targets or weekly menu result."""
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
    """Insert or update the user's questionnaire and food preferences."""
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
    """Return the saved questionnaire profile for the user, if any."""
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
    workout: dict[str, object],
    *,
    workout_id: str | None = None,
    db_path: Database = DB_PATH,
) -> str:
    """Save a confirmed workout entry. Reuse workout_id on retries to avoid duplicates."""
    if workout_id is None:
        workout_id = uuid4().hex
    with _open_history(db_path) as connection:
        connection.execute(
            """INSERT INTO workouts (
                workout_id, user_id, kind, activity_id, activity_name,
                duration_min, estimated_kcal, notes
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
                str(workout.get("notes", "")),
            ),
        )
    return workout_id


def get_workouts(
    user_id: int | str, *, limit: int = 20, db_path: Database = DB_PATH
) -> list[dict]:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit должен быть положительным целым числом.")
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT workout_id, created_at, kind, activity_id, activity_name,
                duration_min, estimated_kcal, notes
            FROM workouts WHERE user_id = ?
            ORDER BY created_at DESC, rowid DESC LIMIT ?""",
            (str(user_id), limit),
        )
        return [dict(row) for row in rows]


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


def last_dialog_message_id(db: sqlite3.Connection, user_id: str, session_id: str) -> str | None:
    """Use the same roles and insertion order as the agent's context window."""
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
) -> dict | None:
    if not _db_exists(db_path):
        return None
    with _open_history(db_path) as connection:
        row = connection.execute(
            "SELECT pending_action, updated_at FROM chat_sessions WHERE user_id = ? AND session_id = ?",
            (str(user_id), str(session_id)),
        ).fetchone()
        if not row or not row["pending_action"]:
            return None
        action = json.loads(row["pending_action"])
        # Legacy drafts predate UUIDs. All new versions receive a fresh UUID.
        action.setdefault("draft_id", f"legacy-{row['updated_at']}")
        return action


def set_pending_action(
    user_id: int | str,
    action: dict | None,
    *,
    session_id: str = "default",
    db_path: Database = DB_PATH,
) -> None:
    if action is not None and "draft_id" not in action:
        action = {**action, "draft_id": uuid4().hex}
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
