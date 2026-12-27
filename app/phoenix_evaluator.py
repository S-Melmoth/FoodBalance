"""Keep the persisted Phoenix judge prompt aligned with its environment model."""

from __future__ import annotations

import json
from urllib.request import Request, urlopen


PROMPT_NAME = "foodbalance-dialog-judge"
EVALUATOR_NAME = "foodbalance-dialog-quality"
VERSION_FIELDS = (
    "description",
    "metadata",
    "model_provider",
    "model_name",
    "template",
    "template_type",
    "template_format",
    "invocation_parameters",
    "tools",
    "response_format",
    "custom_provider_id",
)


def _request(url: str, method: str = "GET", body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def sync_phoenix_evaluator_model(endpoint: str, model_name: str) -> bool:
    """Append a prompt version and point the evaluator at it when its model differs."""
    base = endpoint.rstrip("/")
    prompt = _request(f"{base}/v1/prompts/{PROMPT_NAME}/latest")["data"]
    if prompt.get("model_name") == model_name:
        return False

    evaluator_result = _request(
        f"{base}/v1/evaluators?name={EVALUATOR_NAME}"
    )["data"]
    evaluator = next(
        (item for item in evaluator_result if item.get("name") == EVALUATOR_NAME),
        None,
    )
    if evaluator is None:
        raise RuntimeError(f"Phoenix evaluator {EVALUATOR_NAME!r} was not found")

    version = {key: prompt[key] for key in VERSION_FIELDS if key in prompt}
    version["model_name"] = model_name
    created = _request(
        f"{base}/v1/prompts/{prompt['prompt_id']}/versions",
        "POST",
        {"version": version},
    )["data"]
    version_id = created["id"]
    _request(
        f"{base}/v1/evaluators/{evaluator['id']}",
        "PATCH",
        {
            "type": "llm",
            "prompt": {
                "selector": {"type": "version", "prompt_version_id": version_id}
            },
        },
    )
    return True
