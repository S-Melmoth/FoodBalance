"""Optional local Phoenix tracing. Telemetry failures never fail user requests."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from functools import lru_cache, wraps
from hashlib import sha256
from typing import Any, Callable

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _tracer():
    if not os.getenv("PHOENIX_COLLECTOR_ENDPOINT"):
        return None
    try:
        from phoenix.otel import register

        provider = register(project_name=os.getenv("PHOENIX_PROJECT_NAME", "foodbalance"))
        return provider.get_tracer("foodbalance")
    except Exception as error:
        logger.warning("Phoenix tracing unavailable (%s)", type(error).__name__)
        return None


def _json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def trace_model_request(operation: str, request: dict, invoke: Callable[[], Any]):
    tracer = _tracer()
    if tracer is None:
        return invoke()
    with tracer.start_as_current_span(f"llm.{operation}") as span:
        span.set_attribute("openinference.span.kind", "LLM")
        span.set_attribute("input.value", _json(request))
        result = invoke()
        from .gemma import get_last_model_metadata

        model = get_last_model_metadata()
        if model:
            span.set_attribute("llm.model_name", str(model.get("model", "")))
            span.set_attribute("llm.provider", str(model.get("provider", "")))
            span.set_attribute("foodbalance.model_name", str(model.get("model", "")))
            span.set_attribute("foodbalance.model_provider", str(model.get("provider", "")))
        span.set_attribute("output.value", _json(result))
        return result


def traced_tool_call(name: str, args: dict, invoke: Callable[[], Any]):
    tracer = _tracer()
    if tracer is None:
        return invoke()
    with tracer.start_as_current_span(f"agent.tool.{name}") as span:
        span.set_attribute("openinference.span.kind", "TOOL")
        span.set_attribute("input.value", _json(args))
        result = invoke()
        span.set_attribute("output.value", _json(result))
        return result


def trace_agent_turn(function):
    @wraps(function)
    def wrapped(user_id, message, *args, **kwargs):
        tracer = _tracer()
        if tracer is None:
            return function(user_id, message, *args, **kwargs)
        from .history import DB_PATH, get_profile, get_saved_targets

        session_id = str(kwargs.get("session_id", "default"))
        session_key = sha256(f"{user_id}:{session_id}".encode("utf-8")).hexdigest()[:24]
        db_path = kwargs.get("db_path", DB_PATH)
        try:
            profile = get_profile(user_id, db_path=db_path)
            targets = get_saved_targets(user_id, db_path=db_path)
        except Exception as error:
            logger.warning("Phoenix user context unavailable (%s)", type(error).__name__)
            profile = None
            targets = None
        with tracer.start_as_current_span("foodbalance.agent.turn") as span:
            span.set_attribute("openinference.span.kind", "AGENT")
            span.set_attribute("session.id", session_key)
            span.set_attribute("input.value", _json({
                "message": message,
                "image_attached": kwargs.get("image_path") is not None,
                "image_kind": kwargs.get("image_kind"),
                "user_profile": asdict(profile) if profile is not None else None,
                "daily_targets": targets,
            }))
            result = function(user_id, message, *args, **kwargs)
            span.set_attribute("output.value", _json({
                "reply": result.get("reply"),
                "status": result.get("status"),
                "tool_calls": result.get("tool_calls", []),
                "guard_events": result.get("guard_events", []),
            }))
            return result

    return wrapped
