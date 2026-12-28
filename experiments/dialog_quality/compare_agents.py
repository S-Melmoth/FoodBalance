"""Replay the saved dialog pilot with the configured agent and judge."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from app import gemma, history
from app.agent import chat_turn
from app.nutrition import Questionnaire
from experiments.dialog_quality import run_benchmark as benchmark


class PilotClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 27, 12, tzinfo=timezone.utc).astimezone(tz)


def seed(db, user, session):
    if session["profile"]:
        history.save_profile(user, Questionnaire(**session["profile"]), db_path=db)
    snapshots, days = {}, {}
    targets = None
    for turn in session["conversation"]:
        for call in turn["tool_calls"]:
            result = call["result"]
            for key in ("today", "diary"):
                if snapshot := result.get(key):
                    snapshots[snapshot["date"]] = snapshot
                    targets = snapshot.get("targets") or targets
            if stats := result.get("statistics"):
                days.update((day["date"], day) for day in stats["days"])
                targets = stats.get("targets") or targets
    if targets:
        history.save_plan(user, "targets", {"daily_targets": targets}, db_path=db)
    with history._open_history(db) as connection:
        for day in sorted(snapshots.keys() | days.keys()):
            snapshot = snapshots.get(day, {})
            entries = snapshot.get("entries", [])
            if day not in snapshots:
                parts = days[day]["entries_count"]
                entries = [
                    {"entry_id": f"{day}-{index}", "created_at": day + "T12:00:00.000Z",
                     "product": "Позиция синтетического дневника", "mass_g": None,
                     **{field: total / parts for field, total in days[day]["totals"].items()}}
                    for index in range(parts)
                ]
            for entry in entries:
                connection.execute(
                    "INSERT INTO food_history (user_id, entry_id, created_at, product, mass_g,"
                    " calories_kcal, protein_g, fat_g, carbs_g) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (user, *(entry[key] for key in ("entry_id", "created_at", "product",
                          "mass_g", "calories_kcal", "protein_g", "fat_g", "carbs_g"))),
                )
            for workout in snapshot.get("workouts", []):
                connection.execute(
                    "INSERT INTO workouts (user_id, workout_id, created_at, kind, activity_id,"
                    " activity_name, duration_min, estimated_kcal) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (user, *(workout[key] for key in ("workout_id", "created_at", "kind",
                           "activity_id", "activity_name", "duration_min", "estimated_kcal"))),
                )


def replay(session_id, session, items, directory, judge_args):
    db = Path(directory) / (session_id + ".sqlite3")
    seed(db, session_id, session)
    generated = {**session, "conversation": []}
    results = []
    for index, item in enumerate(items):
        started = monotonic()
        try:
            turn = chat_turn(session_id, item["user_message"], db_path=db)
        except Exception as error:
            results.append({"id": item["id"], "agent_error": type(error).__name__})
            results.extend({"id": later["id"], "skipped": "earlier turn failed"}
                           for later in items[index + 1:])
            break
        elapsed = round(monotonic() - started, 3)
        generated["conversation"].append({
            "user": item["user_message"], "assistant": turn["reply"],
            "tool_calls": turn["tool_calls"], "guard_events": turn["guard_events"],
        })
        result = {"id": item["id"], "seconds": elapsed, **generated["conversation"][-1]}
        try:
            result["judge"] = benchmark.call_judge(*judge_args, item, generated)
        except Exception as error:
            result["judge_error"] = type(error).__name__
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    benchmark.load_dotenv()
    key = gemma._env_value(gemma.NEURALDEEP_KEY_NAME)
    judge = os.getenv("PHOENIX_EVALUATOR_MODEL")
    model = os.getenv("NEURALDEEP_MODEL")
    if not key or not judge or not model:
        parser.error("Configure NEURALDEEP_API_KEY, NEURALDEEP_MODEL and PHOENIX_EVALUATOR_MODEL.")
    print(f"Agent: {model}; judge: {judge}", flush=True)
    base = gemma._env_value(gemma.NEURALDEEP_BASE_URL_NAME) or gemma.NEURALDEEP_BASE_URL
    args.output.parent.mkdir(exist_ok=True, parents=True)
    os.environ.pop("AI_BROKER_URL", None)
    os.environ.pop("PHOENIX_COLLECTOR_ENDPOINT", None)
    pilot = json.loads(benchmark.PILOT_PATH.read_text())
    prompt = json.loads(benchmark.PROMPT_PATH.read_text())
    judge_args = base, key, judge, prompt["system_message"], prompt["user_template"]
    env_value = gemma._env_value
    results = []
    with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=2) as pool, \
            patch.object(history, "datetime", PilotClock), \
            patch.object(gemma, "LOG_FILE", Path(directory) / "vlm.log"), \
            patch.object(gemma, "_env_value", side_effect=lambda name: None if name == gemma.KEY_NAME else env_value(name)):
        futures = {
            session_id: pool.submit(
                replay, session_id, session,
                [item for item in pilot["evaluations"] if item["session_id"] == session_id],
                directory, judge_args,
            )
            for session_id, session in pilot["sessions"].items()
        }
        for session_id, future in futures.items():
            results.extend(future.result())
            counts = Counter((row.get("judge") or {}).get("label", "error") for row in results)
            print(model, session_id, len(results), dict(counts), flush=True)
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            temporary.write_text(json.dumps({
                "agent_model": model, "judge_model": judge, "expected_turns": len(pilot["evaluations"]),
                "evaluations": results,
                "completed": sum("judge" in row for row in results),
                "errors": sum("agent_error" in row or "judge_error" in row for row in results),
                "skipped": sum("skipped" in row for row in results),
            }, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(args.output)
    if any("judge" not in row for row in results):
        raise SystemExit("Incomplete benchmark; see errors and skipped turns in the output.")


if __name__ == "__main__":
    main()
