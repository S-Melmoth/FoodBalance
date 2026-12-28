"""Re-run the saved 32-turn dialog-quality pilot with the configured judge prompt and model."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
PILOT_PATH = ROOT / "experiments" / "dialog_quality" / "pilot_32_results.json"
PROMPT_PATH = ROOT / "observability" / "dialog_session_evaluator.json"
DEFAULT_OUTPUT = ROOT / "experiments" / "dialog_quality" / "pilot_32_next_run.json"


def load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        value = value.removeprefix("export ")
        if "=" not in value:
            continue
        key, raw = value.split("=", 1)
        raw = raw.strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
            raw = raw[1:-1]
        os.environ.setdefault(key.strip(), raw)


def build_input(item: dict, session: dict) -> tuple[str, str]:
    conversation = session["conversation"][: item["turn"]]
    if not conversation or conversation[-1]["user"] != item["user_message"]:
        raise ValueError(f"Saved conversation does not match {item['id']}")
    context = {
        "title": session["title"],
        "category": session["category"],
        "synthetic_user_state": {"synthetic_profile": session.get("profile")},
        "diary_window": session.get("diary_window"),
        "conversation_so_far": conversation,
        "acceptance_criteria": item["acceptance_criteria"],
    }
    return json.dumps(context, ensure_ascii=False), conversation[-1]["assistant"]


def call_judge(base_url: str, api_key: str, model: str, system_message: str,
               user_template: str, item: dict, session: dict) -> dict:
    context, output = build_input(item, session)
    user_message = user_template.replace("{{input}}", context).replace("{{output}}", output)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0,
        "max_tokens": 500,
        "tools": [{
            "type": "function",
            "function": {
                "name": "quality",
                "description": "Return the session quality label and brief explanation.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "label": {"type": "string", "enum": ["good", "needs_review"]},
                        "explanation": {"type": "string"},
                    },
                    "required": ["label", "explanation"],
                },
                "strict": True,
            },
        }],
        "tool_choice": {"type": "function", "function": {"name": "quality"}},
    }
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urlopen(request, timeout=120) as response:
                body = json.load(response)
            message = body["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            if calls:
                result = json.loads(calls[0]["function"]["arguments"])
            else:
                result = json.loads(message["content"])
            if result.get("label") not in {"good", "needs_review"}:
                raise ValueError(f"Unexpected judge label for {item['id']}")
            return result
        except HTTPError as error:
            last_error = error
            if error.code not in {408, 429, 500, 502, 503, 504}:
                raise RuntimeError(f"Judge request failed for {item['id']} (HTTP {error.code})") from None
        except (URLError, TimeoutError) as error:
            last_error = error
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError(f"Judge request failed for {item['id']} after retries: {type(last_error).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        parser.error("--workers must be between 1 and 4")

    load_dotenv()
    api_key = os.getenv("NEURALDEEP_API_KEY", "").strip()
    base_url = os.getenv("NEURALDEEP_BASE_URL", "https://api.neuraldeep.ru/v1").strip()
    model = os.getenv("PHOENIX_EVALUATOR_MODEL", "").strip()
    if not api_key:
        raise SystemExit("NEURALDEEP_API_KEY is missing from .env or the process environment.")
    if not model:
        raise SystemExit("PHOENIX_EVALUATOR_MODEL is missing from .env or the process environment.")

    print(f"Judge: {model}", flush=True)
    pilot = json.loads(PILOT_PATH.read_text(encoding="utf-8"))
    prompt = json.loads(PROMPT_PATH.read_text(encoding="utf-8"))
    work = [(item, pilot["sessions"][item["session_id"]]) for item in pilot["evaluations"]]
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                call_judge, base_url, api_key, model, prompt["system_message"],
                prompt["user_template"], item, session,
            ): item
            for item, session in work
        }
        for future in as_completed(futures):
            item = futures[future]
            try:
                judge = future.result()
                error = None
                print(f"{item['id']}: {judge['label']}", flush=True)
            except Exception as failure:
                judge = None
                error = f"{type(failure).__name__}: {failure}"
                print(f"{item['id']}: ERROR {error}", flush=True)
            previous = item.get("judge") or {}
            results[item["id"]] = {
                "id": item["id"],
                "session_id": item["session_id"],
                "turn": item["turn"],
                "user_message": item["user_message"],
                "acceptance_criteria": item["acceptance_criteria"],
                "previous_judge": previous,
                "judge": {**judge, "model": model} if judge is not None else None,
                "error": error,
                "manual_review": item.get("manual_review"),
            }

    evaluations = [results[item["id"]] for item, _ in work]
    completed = [item for item in evaluations if item["judge"]]
    labels = [item["judge"]["label"] for item in completed]
    agreement = sum(
        item["judge"]["label"] == (item.get("previous_judge") or {}).get("label")
        for item in completed
    )
    result = {
        "schema_version": 1,
        "source_benchmark": str(PILOT_PATH.relative_to(ROOT)),
        "run_at": datetime.now(timezone.utc).isoformat(),
        "judge": {"evaluator": prompt["evaluator_name"], "model": model},
        "summary": {
            "sessions": len(pilot["sessions"]),
            "turn_evaluations": len(evaluations),
            "good": labels.count("good"),
            "needs_review": labels.count("needs_review"),
            "errors": len(evaluations) - len(completed),
            "agreement_with_saved_run": agreement,
            "manual_review_cases": sum(bool(item.get("manual_review")) for item in evaluations),
        },
        "evaluations": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **result["summary"]}, ensure_ascii=False))

    if len(completed) != len(evaluations):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
