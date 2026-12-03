"""Store confirmed meals, user profiles, and plans in a per-user SQLite database."""

from contextlib import closing, contextmanager
from datetime import date, datetime, time, timedelta, timezone, tzinfo
import json
from pathlib import Path
import sqlite3
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .nutrition import NUTRIENTS, Questionnaire
from .recognition import NUMERIC_FIELDS, validate_prediction

DB_PATH = Path(__file__).resolve().parent.parent / "foodbalance.sqlite3"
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
"""


def _db_exists(db_path: str | Path) -> bool:
    return Path(db_path).expanduser().is_file()


@contextmanager
def _open_history(db_path: str | Path):
    with closing(sqlite3.connect(Path(db_path).expanduser())) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.executescript(SCHEMA)
        yield connection


def save_prediction(
    user_id: int | str,
    prediction: dict[str, str | float | None],
    *,
    entry_id: str | None = None,
    db_path: str | Path = DB_PATH,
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
    user_id: int | str, *, limit: int = 20, db_path: str | Path = DB_PATH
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
    db_path: str | Path = DB_PATH,
) -> dict:
    """Summarize logged nutrition for one local day and compare with saved targets."""
    tz = local_timezone(tz_name)
    day = target_date or datetime.now(tz).date()
    start_utc = datetime.combine(day, time.min, tzinfo=tz).astimezone(timezone.utc)
    end_utc = start_utc + timedelta(days=1)
    start_iso = start_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    end_iso = end_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    entries: list[dict] = []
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

    targets = get_saved_targets(str(user_id), db_path=db_path)
    remaining = (
        {nutrient: round(targets[nutrient] - totals[nutrient], 1) for nutrient in NUTRIENTS}
        if targets is not None
        else None
    )
    return {
        "date": day.isoformat(),
        "entries": entries,
        "totals": totals,
        "missing_counts": missing_counts,
        "targets": targets,
        "remaining": remaining,
    }


def save_plan(user_id: int | str, kind: str, payload: dict, *, db_path: str | Path = DB_PATH) -> str:
    """Save a confirmed targets or weekly menu result."""
    plan_id = uuid4().hex
    with _open_history(db_path) as connection:
        connection.execute(
            "INSERT INTO saved_plans (plan_id, user_id, kind, payload) VALUES (?, ?, ?, ?)",
            (plan_id, str(user_id), kind, json.dumps(payload, ensure_ascii=False, allow_nan=False)),
        )
    return plan_id


def get_plans(user_id: int | str, *, db_path: str | Path = DB_PATH) -> list[dict]:
    if not _db_exists(db_path):
        return []
    with _open_history(db_path) as connection:
        rows = connection.execute(
            """SELECT plan_id, created_at, kind, payload FROM saved_plans
            WHERE user_id = ? ORDER BY created_at DESC, rowid DESC""",
            (str(user_id),),
        )
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]


def get_saved_targets(user_id: int | str, *, db_path: str | Path = DB_PATH) -> dict[str, int] | None:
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
    user_id: int | str, answers: Questionnaire, *, db_path: str | Path = DB_PATH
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


def get_profile(user_id: int | str, *, db_path: str | Path = DB_PATH) -> Questionnaire | None:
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


def update_profile_preferences(
    user_id: int | str,
    food_preferences: str,
    food_exclusions: str,
    *,
    db_path: str | Path = DB_PATH,
) -> None:
    """Update saved food preferences and exclusions when a profile exists."""
    if not _db_exists(db_path):
        return
    with _open_history(db_path) as connection:
        connection.execute(
            """UPDATE user_profiles
            SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                food_preferences = ?,
                food_exclusions = ?
            WHERE user_id = ?""",
            (food_preferences, food_exclusions, str(user_id)),
        )
