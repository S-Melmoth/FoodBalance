"""Restore the three archived dialog experiments in local Phoenix."""

import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from experiments.dialog_quality.run_benchmark import PILOT_PATH, build_input
from scripts.configure_phoenix_session_evaluator import request

BASE = "http://127.0.0.1:6006"
DATASET = "foodbalance-dialog-quality-pilot-32"
FOLDER = PILOT_PATH.parent


def load_examples(pilot):
    items = pilot["evaluations"]
    examples = {}
    for item in items:
        context, reply = build_input(item, pilot["sessions"][item["session_id"]])
        examples[item["id"]] = {
            "input": {"input": context}, "output": {"output": reply},
            "metadata": {"case_id": item["id"], "session_id": item["session_id"],
                         "turn": item["turn"], "manual_review": item["manual_review"]},
        }
    if len(examples) != 32 or len(items) != 32:
        raise ValueError("Expected 32 distinct pilot turns")
    return examples


def restore_dataset(examples):
    datasets = request(BASE, "/v1/datasets?name=" + quote(DATASET))["data"]
    dataset = next((row for row in datasets if row["name"] == DATASET), None)
    if dataset is None:
        payload = {"name": DATASET, "action": "create",
                   "inputs": [row["input"] for row in examples.values()],
                   "outputs": [row["output"] for row in examples.values()],
                   "metadata": [row["metadata"] for row in examples.values()]}
        request(BASE, "/v1/datasets/upload?sync=true", "POST", payload)
        dataset = next(row for row in request(BASE, "/v1/datasets?name=" + quote(DATASET))["data"]
                       if row["name"] == DATASET)
    path = "/v1/datasets/" + quote(dataset["id"], safe="")
    data = request(BASE, path + "/examples")["data"]
    rows = data["examples"] if isinstance(data, dict) else data
    by_case = {row["metadata"].get("case_id"): row for row in rows}
    if len(rows) != len(examples) or by_case.keys() != examples.keys():
        raise ValueError("Existing dataset has different examples")
    for key, example in examples.items():
        if any(by_case[key][field] != example[field] for field in ("input", "output")):
            raise ValueError(f"Existing dataset differs at {key}")
    return path, by_case


def restore_experiment(dataset_path, examples, name, source, timestamp):
    rows = source["evaluations"]
    if len(rows) != len(examples) or {row["id"] for row in rows} != examples.keys():
        raise ValueError(f"Unexpected cases in {name}")
    agent_run = "agent_model" in source
    model = source["judge_model"] if agent_run else source["judge"]["model"]
    metadata = {"judge_model": model, "imported": True}
    if agent_run:
        metadata["agent_model"] = source["agent_model"]
    path = dataset_path + "/experiments"
    experiment = next((row for row in request(BASE, path)["data"] if row["name"] == name), None)
    if experiment is None:
        experiment = request(BASE, path, "POST", {"name": name, "metadata": metadata})["data"]
    run_path = "/v1/experiments/" + quote(experiment["id"], safe="") + "/runs"
    runs = {run["dataset_example_id"]: run for run in request(BASE, run_path)["data"]}
    incomplete = request(BASE, run_path.removesuffix("/runs") +
                         "/incomplete-evaluations?evaluation_name=quality")["data"]
    missing_quality = {item["experiment_run"]["id"] for item in incomplete}
    for row in rows:
        example = examples[row["id"]]
        output = example["output"]
        if agent_run:
            output = {"output": row["assistant"], **{k: row[k] for k in ("tool_calls", "guard_events", "seconds")}}
        run = runs.get(example["node_id"])
        if run is None:
            run = request(BASE, run_path, "POST", {
                "dataset_example_id": example["node_id"], "output": output, "repetition_number": 1,
                "start_time": timestamp, "end_time": timestamp})["data"]
        elif run["output"] != output:
            raise ValueError(f"Conflicting run for {row['id']} in {name}")
        elif run["id"] not in missing_quality:
            continue
        judge = row["judge"]
        request(BASE, "/v1/experiment_evaluations", "POST", {
            "experiment_run_id": run["id"], "name": "quality", "annotator_kind": "LLM",
            "start_time": run.get("start_time", timestamp), "end_time": run.get("end_time", timestamp),
            "result": {"label": judge["label"], "score": float(judge["label"] == "good"),
                       "explanation": judge["explanation"]},
            "metadata": {"model": judge.get("model", model), "prompt_version": judge.get("prompt_version"),
                         "imported": True}})
    print(f"{name}: {experiment['id']} ({len(rows)} turns)")


def main():
    pilot = json.loads(PILOT_PATH.read_text())
    path, examples = restore_dataset(load_examples(pilot))
    archives = [
        ("Gemma", PILOT_PATH, "exported_at"),
        ("Gemma rerun", FOLDER / "pilot_32_rerun.json", "run_at"),
        ("Qwen", FOLDER / "agent_comparison_qwen.json", None),
    ]
    for name, file, field in archives:
        source = json.loads(file.read_text())
        # The comparison archive has no clock timestamps for individual turns.
        timestamp = source[field] if field else datetime.now(timezone.utc).isoformat()
        restore_experiment(path, examples, name, source, timestamp)


if __name__ == "__main__":
    main()
