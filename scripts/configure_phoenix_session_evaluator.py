"""Create or reconcile the FoodBalance session evaluator in Phoenix."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "observability" / "dialog_session_evaluator.json"


def request(base: str, path: str, method: str = "GET", body: dict | None = None) -> dict:
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = Request(
        base.rstrip("/") + path,
        data=payload,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def optional_request(base: str, path: str) -> dict | None:
    try:
        return request(base, path)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise


def dotenv_value(name: str) -> str:
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return ""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == name:
            return value.strip().strip("\"'")
    return ""


def sync_evaluator_model(base: str, prompt_name: str, evaluator_name: str, model: str) -> None:
    prompt = request(base, f"/v1/prompts/{quote(prompt_name, safe='')}/latest")["data"]
    if prompt.get("model_name") == model:
        return
    evaluators = request(
        base, f"/v1/evaluators?name={quote(evaluator_name, safe='')}"
    ).get("data", [])
    evaluator = next((item for item in evaluators if item.get("name") == evaluator_name), None)
    if evaluator is None:
        return
    fields = (
        "description", "metadata", "model_provider", "model_name", "template",
        "template_type", "template_format", "invocation_parameters", "tools",
        "response_format", "custom_provider_id",
    )
    version = {key: prompt[key] for key in fields if key in prompt}
    version["model_name"] = model
    created = request(
        base,
        f"/v1/prompts/{quote(prompt['prompt_id'], safe='')}/versions",
        "POST",
        {"version": version},
    )["data"]
    request(
        base,
        f"/v1/evaluators/{quote(evaluator['id'], safe='')}",
        "PATCH",
        {
            "type": "llm",
            "prompt": {
                "selector": {"type": "version", "prompt_version_id": created["id"]}
            },
        },
    )


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    base = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006").rstrip("/")
    project = os.getenv("PHOENIX_PROJECT_NAME", "foodbalance")
    model = (os.getenv("PHOENIX_EVALUATOR_MODEL") or dotenv_value("PHOENIX_EVALUATOR_MODEL")).strip()
    if not model:
        raise SystemExit("Set PHOENIX_EVALUATOR_MODEL before configuring the evaluator.")

    prompt_name = config["prompt_name"]
    prompt_result = optional_request(base, f"/v1/prompts/{quote(prompt_name, safe='')}/latest")
    if prompt_result is None:
        request(
            base,
            "/v1/prompts",
            "POST",
            {
                "prompt": {
                    "name": prompt_name,
                    "description": config["prompt_description"],
                    "metadata": config["prompt_metadata"],
                },
                "version": {
                    "description": config["prompt_description"],
                    "metadata": config["prompt_metadata"],
                    "model_provider": "OPENAI",
                    "model_name": model,
                    "template": {
                        "type": "chat",
                        "messages": [
                            {"role": "system", "content": config["system_message"]},
                            {"role": "user", "content": config["user_template"]},
                        ],
                    },
                    "template_type": "CHAT",
                    "template_format": "MUSTACHE",
                    "invocation_parameters": {
                        "type": "openai",
                        "openai": {"temperature": 0.0, "max_tokens": 500},
                    },
                    "tools": {
                        "type": "tools",
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "quality",
                                    "description": "Return the session quality label and brief explanation.",
                                    "parameters": {
                                        "additionalProperties": False,
                                        "properties": {
                                            "explanation": {"type": "string"},
                                            "label": {
                                                "type": "string",
                                                "enum": ["good", "needs_review"],
                                            },
                                        },
                                        "type": "object",
                                        "required": ["label", "explanation"],
                                    },
                                    "strict": True,
                                },
                            }
                        ],
                        "tool_choice": {"type": "specific_function", "function_name": "quality"},
                        "disable_parallel_tool_calls": True,
                    },
                },
            },
        )["data"]
    evaluators = request(
        base, f"/v1/evaluators?name={quote(config['evaluator_name'], safe='')}"
    ).get("data", [])
    evaluator = next((item for item in evaluators if item.get("name") == config["evaluator_name"]), None)
    prompt = request(base, f"/v1/prompts/{quote(prompt_name, safe='')}/latest")["data"]
    if evaluator is not None:
        sync_evaluator_model(base, prompt_name, config["evaluator_name"], model)
        prompt = request(base, f"/v1/prompts/{quote(prompt_name, safe='')}/latest")["data"]
    elif prompt.get("model_name") != model:
        version_fields = (
            "description", "metadata", "model_provider", "model_name", "template",
            "template_type", "template_format", "invocation_parameters", "tools",
            "response_format", "custom_provider_id",
        )
        version = {key: prompt[key] for key in version_fields if key in prompt}
        version["model_name"] = model
        prompt = request(
            base,
            f"/v1/prompts/{quote(prompt['prompt_id'], safe='')}/versions",
            "POST",
            {"version": version},
        )["data"]
    if evaluator is None:
        evaluator = request(
            base,
            "/v1/evaluators",
            "POST",
            {
                "type": "llm",
                "name": config["evaluator_name"],
                "description": config["evaluator_description"],
                "prompt": {
                    "selector": {"type": "version", "prompt_version_id": prompt["id"]},
                },
                "output_configs": config["output_configs"],
                "input_schema": config["input_schema"],
            },
        )["data"]

    project_identifier = quote(project, safe="")
    if optional_request(base, f"/v1/projects/{project_identifier}") is None:
        request(base, "/v1/projects", "POST", {"name": project})

    project_path = f"/v1/projects/{project_identifier}/evaluators"
    bindings = request(base, project_path).get("data", [])
    binding = next((item for item in bindings if item.get("name") == config["binding_name"]), None)
    binding_fields = {
        "sampling_rate": config["sampling_rate"],
        "enabled": True,
        "tracing_enabled": True,
        "input_mapping": config["input_mapping"],
        "evaluation_delay_seconds": config["evaluation_delay_seconds"],
    }
    if binding is None:
        binding = request(
            base,
            project_path,
            "POST",
            {
                "name": config["binding_name"],
                "evaluator_id": evaluator["id"],
                "evaluation_target": config["evaluation_target"],
                **binding_fields,
            },
        )["data"]
    else:
        if binding.get("evaluation_target") != config["evaluation_target"]:
            raise RuntimeError(
                f"Binding {config['binding_name']!r} exists with target "
                f"{binding.get('evaluation_target')!r}; Phoenix does not allow changing the target."
            )
        if binding.get("evaluator_id") != evaluator["id"]:
            raise RuntimeError(
                f"Binding {config['binding_name']!r} points to a different evaluator definition."
            )
        binding = request(
            base,
            f"/v1/project_evaluators/{quote(binding['id'], safe='')}",
            "PATCH",
            binding_fields,
        )["data"]

    print(
        json.dumps(
            {
                "project": project,
                "model": model,
                "prompt_version": prompt.get("version_number"),
                "evaluator": config["evaluator_name"],
                "binding": config["binding_name"],
                "target": binding.get("evaluation_target"),
                "enabled": binding.get("enabled"),
                "evaluation_delay_seconds": binding.get("evaluation_delay_seconds"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
