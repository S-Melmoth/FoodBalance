"""Export Phoenix experiment runs and judge annotations as a compact JSON file."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "pilot_32_results.json"
MANUAL_REVIEW_NOTES = {
    ("training_trend", 3): "Длительность и частота сами по себе не доказывают рост выносливости.",
    ("training_sex", 2): "Объяснение слишком категорично связывает набор мышц с большим профицитом калорий и огромным объёмом тренировок.",
}


def get_json(base_url: str, experiment_id: str) -> list[dict]:
    url = f"{base_url.rstrip('/')}/v1/experiments/{experiment_id}/json"
    with urlopen(url, timeout=60) as response:
        value = json.load(response)
    if not isinstance(value, list):
        raise ValueError("Phoenix experiment export did not return a list of runs")
    return value


def export(experiment_id: str, base_url: str, output: Path) -> dict:
    rows = get_json(base_url, experiment_id)
    sessions: dict[str, dict] = {}
    evaluations: list[dict] = []

    for index, row in enumerate(rows, start=1):
        context = json.loads(row["input"]["input"])
        case_id = context["case_id"]
        turn = int(context["turn"])
        sessions[case_id] = {
            "title": context["title"],
            "category": context["category"],
            "profile": context["synthetic_user_state"].get("synthetic_profile"),
            "diary_window": context["synthetic_user_state"].get("diary_window"),
            "conversation": context["conversation_so_far"],
        }

        annotation = next(
            (item for item in row.get("annotations", []) if item.get("name") == "quality"),
            None,
        )
        if annotation is None:
            judge = None
        else:
            judge = {
                "label": annotation.get("label"),
                "score": annotation.get("score"),
                "explanation": annotation.get("explanation"),
                "model": (annotation.get("metadata") or {}).get("model"),
                "prompt_version": (annotation.get("metadata") or {}).get("prompt_version"),
            }
        evaluations.append(
            {
                "id": f"{index:02d}-{case_id}-{turn}",
                "session_id": case_id,
                "turn": turn,
                "user_message": context["conversation_so_far"][-1]["user"],
                "acceptance_criteria": context["acceptance_criteria"],
                "judge": judge,
                "manual_review": MANUAL_REVIEW_NOTES.get((case_id, turn)),
            }
        )

    labels = [item["judge"]["label"] for item in evaluations if item["judge"]]
    result = {
        "schema_version": 1,
        "source_experiment_id": experiment_id,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "judge": {
            "evaluator": "foodbalance-dialog-quality",
            "model": "qwen3.6-35b-a3b-noreason",
            "prompt_version": 3,
        },
        "summary": {
            "sessions": len(sessions),
            "turn_evaluations": len(evaluations),
            "good": labels.count("good"),
            "needs_review": labels.count("needs_review"),
            "manual_review": sum(item["manual_review"] is not None for item in evaluations),
        },
        "sessions": sessions,
        "evaluations": evaluations,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True, help="Phoenix GlobalID of the experiment")
    parser.add_argument("--phoenix-url", default="http://127.0.0.1:6006")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = export(args.experiment_id, args.phoenix_url, args.output)
    print(json.dumps({"output": str(args.output), **result["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
