"""LLM client with NeuralDeep primary and Google AI Studio fallback."""

import base64
from contextvars import ContextVar
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import ssl
import sys
from time import monotonic
from uuid import uuid4
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .telemetry import trace_model_request

MODEL = "gemma-4-31b-it"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
LOG_FILE = ENV_FILE.parent / "logs" / "vlm.log"
KEY_NAME = "GEMINI_API_KEY"

NEURALDEEP_KEY_NAME = "NEURALDEEP_API_KEY"
NEURALDEEP_BASE_URL_NAME = "NEURALDEEP_BASE_URL"
NEURALDEEP_MODEL_NAME = "NEURALDEEP_MODEL"
NEURALDEEP_BASE_URL = "https://api.neuraldeep.ru/v1"
# NeuralDeep hosts a dedicated no-reasoning model ID instead of Google's thinkingLevel parameter.
NEURALDEEP_MODEL = "gemma-4-31b-noreason"
DEFAULT_TIMEOUT = 60
_LAST_MODEL_METADATA: ContextVar[dict | None] = ContextVar("last_model_metadata", default=None)


def get_last_model_metadata() -> dict | None:
    return _LAST_MODEL_METADATA.get()


def set_last_model_metadata(metadata: dict | None) -> None:
    _LAST_MODEL_METADATA.set(metadata)


def _log_vlm(request_id: str, operation: str, provider: str, model: str, started: float, outcome: str) -> None:
    """Record VLM call metadata only; never log prompts, images, responses, or keys."""
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("foodbalance.vlm")
        if not logger.handlers:
            handler = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
        logger.info(
            "request_id=%s operation=%s provider=%s model=%s duration_ms=%d %s",
            request_id, operation, provider, model, round((monotonic() - started) * 1000), outcome,
        )
    except OSError:
        # Logging must never prevent a request from completing.
        pass


class ModelResponseError(RuntimeError):
    """The provider answered, but the model output could not be used."""


class ProviderError(RuntimeError):
    """Error raised when an LLM provider HTTP request or response fails."""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def _logged_request(request_id: str, operation: str, provider: str, model_name: str, started: float, request, *args, **kwargs):
    try:
        result = request(*args, **kwargs)
    except Exception as error:
        # Record the HTTP status and a coarse category; never log prompts or provider bodies.
        code = error.status_code if isinstance(error, ProviderError) else getattr(error, "code", None)
        if not isinstance(code, int):
            code = None
        message = str(error).casefold()
        cause = error.__cause__
        if code in (401, 403):
            reason = "credentials_or_permissions"
        elif any(term in message for term in ("quota", "resource_exhausted", "billing")):
            reason = "quota_or_billing"
        elif any(term in message for term in ("api key", "api_key", "unauthorized", "permission denied", "forbidden")):
            reason = "credentials_or_permissions"
        elif any(term in message for term in ("model not found", "model_not_found", "unsupported model", "unknown model")):
            reason = "model_unavailable"
        elif isinstance(cause, TimeoutError) or "timed out" in message or "timeout" in message:
            reason = "timeout"
        elif isinstance(cause, OSError) or "service unavailable" in message:
            reason = "network_or_service_unavailable"
        elif code == 429:
            reason = "rate_limited"
        elif code == 400:
            reason = "bad_request_or_model_configuration"
        elif code is not None:
            reason = "provider_http_error"
        else:
            reason = type(error).__name__
        outcome = f"status={code} reason={reason}" if isinstance(code, int) else f"reason={reason}"
        _log_vlm(request_id, operation, provider, model_name, started, outcome)
        raise
    _log_vlm(request_id, operation, provider, model_name, started, "result=ok")
    return result

MACOS_CA_FILE = Path("/etc/ssl/cert.pem")


def _env_value(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            key, _, raw_val = stripped.partition("=")
            cleaned = raw_val.strip().strip("\"'")
            if key.strip().removeprefix("export ") == name and cleaned:
                return cleaned
    return None


def _tls_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    if sys.platform == "darwin" and not ssl.get_default_verify_paths().cafile and MACOS_CA_FILE.is_file():
        context.load_verify_locations(cafile=str(MACOS_CA_FILE))
    return context


def _mask_secrets(text: str, secrets: tuple[str, ...]) -> str:
    masked = text
    for secret in secrets:
        if secret:
            masked = masked.replace(secret, "[ключ скрыт]")
    return " ".join("".join(ch for ch in masked if ch.isprintable() or ch.isspace()).split())


def _format_http_error(provider: str, error: HTTPError, secrets: tuple[str, ...]) -> str:
    message = f"{provider} вернул HTTP {error.code}."
    try:
        with error:
            body = json.loads(error.read(8192))
        detail = body.get("error", {}).get("message") if isinstance(body, dict) else None
    except (AttributeError, OSError, TypeError, ValueError):
        detail = None
    if isinstance(detail, str):
        safe = _mask_secrets(detail, secrets)
        if safe:
            return f"{message} {safe[:300]}"
    if error.code == 503:
        return f"{message} Сервис временно недоступен."
    return message


def _post_json(
    url: str,
    auth_header: tuple[str, str],
    payload: dict,
    *,
    provider: str,
    secrets: tuple[str, ...],
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    request.add_unredirected_header(*auth_header)
    try:
        with urlopen(request, timeout=timeout, context=_tls_context()) as response:
            return json.load(response)
    except HTTPError as error:
        retryable = error.code == 429 or error.code >= 500
        raise ProviderError(
            _format_http_error(provider, error, secrets),
            status_code=error.code,
            retryable=retryable,
        ) from None
    except OSError as error:
        raise ProviderError("Не удалось получить ответ. Сервис недоступен.", retryable=True) from error
    except ValueError:
        raise ProviderError("Сервис вернул некорректный ответ API.") from None


def _extract_json(text: str) -> object:
    cleaned = text.replace("\r\n", "\n").strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(lines[1:-1]).strip()
    elif cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    try:
        return json.loads(cleaned)
    except ValueError:
        match = re.search(r"```(?:json)?\s*\n(.*?)\s*```", text.replace("\r\n", "\n"), re.DOTALL | re.IGNORECASE)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except ValueError:
                pass
        raise ModelResponseError("Не удалось разобрать JSON-ответ сервиса.") from None


def _without_schema_keys(node: object, omitted: set[str]) -> object:
    if isinstance(node, list):
        return [_without_schema_keys(item, omitted) for item in node]
    if isinstance(node, dict):
        return {k: _without_schema_keys(v, omitted) for k, v in node.items() if k not in omitted}
    return node


def _google_parts(api_key: str, model: str, payload: dict, timeout: int) -> list[dict]:
    url = API_URL.replace(f"/{MODEL}:", f"/{model}:")
    completion = _post_json(
        url,
        ("X-goog-api-key", api_key),
        payload,
        provider="Google AI Studio",
        secrets=(api_key,),
        timeout=timeout,
    )
    try:
        candidate = completion["candidates"][0]
        reason = candidate.get("finishReason")
        if reason == "MAX_TOKENS":
            raise ModelResponseError("Ответ сервиса оборвался по лимиту токенов.")
        if reason not in (None, "STOP"):
            raise RuntimeError(f"Сервис завершил ответ со статусом {reason}.")
        return candidate["content"]["parts"]
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("В ответе сервиса отсутствует результат.") from None


def _neuraldeep_message(api_key: str, payload: dict, timeout: int, *, allow_tools: bool = False) -> dict:
    base_url = (_env_value(NEURALDEEP_BASE_URL_NAME) or NEURALDEEP_BASE_URL).rstrip("/")
    completion = _post_json(
        f"{base_url}/chat/completions",
        ("Authorization", f"Bearer {api_key}"),
        payload,
        provider="NeuralDeep",
        secrets=(api_key,),
        timeout=timeout,
    )
    try:
        choice = completion["choices"][0]
        reason = choice.get("finish_reason")
        if reason == "length":
            raise ModelResponseError("Ответ сервиса оборвался по лимиту токенов.")
        if reason == "tool_calls" and allow_tools:
            if not choice["message"].get("tool_calls"):
                raise RuntimeError("Сервис не вернул запрошенные вызовы инструментов.")
        elif reason not in (None, "stop"):
            raise RuntimeError(f"Сервис завершил ответ со статусом {reason}.")
        return choice["message"]
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("В ответе сервиса отсутствует результат.") from None


def _request_google(
    api_key: str,
    prompt: str | None,
    *,
    max_tokens: int | None,
    image: tuple[str, bytes] | None,
    model: str,
    system_instruction: str | None,
    response_schema: dict | None,
    thinking_level: str,
    timeout: int = DEFAULT_TIMEOUT,
) -> object:
    parts: list[dict] = []
    if image is not None:
        mime_type, data = image
        parts.append(
            {
                "inline_data": {
                    "mime_type": mime_type,
                    "data": base64.b64encode(data).decode("ascii"),
                }
            }
        )
    if prompt is not None:
        suffix = "\nВерни только JSON без Markdown и пояснений." if system_instruction is None else ""
        parts.append({"text": prompt + suffix})

    generation: dict[str, object] = {"thinkingConfig": {"thinkingLevel": thinking_level}}
    if max_tokens is not None:
        generation["maxOutputTokens"] = max_tokens
    payload: dict[str, object] = {"contents": [{"parts": parts}], "generationConfig": generation}
    if system_instruction is None:
        generation["temperature"] = 0
    else:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if response_schema is not None:
        generation.update(
            responseMimeType="application/json",
            responseJsonSchema=_without_schema_keys(response_schema, {"minItems", "maxItems"}),
        )

    parts = _google_parts(api_key, model, payload, timeout)
    try:
        model_output = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("В ответе сервиса отсутствует результат.") from None
    return _extract_json(model_output)


def _request_neuraldeep(
    api_key: str,
    prompt: str | None,
    *,
    model: str,
    max_tokens: int | None,
    image: tuple[str, bytes] | None,
    system_instruction: str | None,
    response_schema: dict | None,
    timeout: int = DEFAULT_TIMEOUT,
) -> object:
    messages: list[dict] = []
    if system_instruction is not None:
        messages.append({"role": "system", "content": system_instruction})

    text = prompt or ""
    if system_instruction is None and text:
        text += "\nВерни только JSON без Markdown и пояснений."

    if image is not None:
        mime_type, data = image
        b64 = base64.b64encode(data).decode("ascii")
        user_content: list[dict] = []
        if text:
            user_content.append({"type": "text", "text": text})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}})
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": text})

    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if response_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "FoodBalanceResponse", "schema": response_schema},
        }

    message = _neuraldeep_message(api_key, payload, timeout)
    try:
        content = message["content"]
        if not isinstance(content, str):
            raise TypeError
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("В ответе сервиса отсутствует результат.") from None
    return _extract_json(content)


def request_json(
    prompt: str | None,
    *,
    operation: str = "unspecified",
    max_tokens: int | None = None,
    image: tuple[str, bytes] | None = None,
    model: str = MODEL,
    system_instruction: str | None = None,
    response_schema: dict | None = None,
    thinking_level: str = "minimal",
    timeout: int = DEFAULT_TIMEOUT,
) -> object:
    def invoke():
        if os.getenv("AI_BROKER_URL") and not os.getenv("AI_WORKER"):
            from services.worker.tasks import submit
            return submit("json", dict(prompt=prompt, operation=operation, max_tokens=max_tokens,
                                       image=image, model=model, system_instruction=system_instruction,
                                       response_schema=response_schema, thinking_level=thinking_level,
                                       timeout=timeout))
        return _with_fallback(
            _request_neuraldeep,
            _request_google,
            prompt,
            operation=operation,
            model=model,
            thinking_level=thinking_level,
            max_tokens=max_tokens,
            image=image,
            system_instruction=system_instruction,
            response_schema=response_schema,
            timeout=timeout,
        )

    request = {
        "operation": operation,
        "prompt": prompt,
        "system_instruction": system_instruction,
        "model_requested": model,
        "max_tokens": max_tokens,
        "response_schema": response_schema,
        "image_attached": image is not None,
        "image_mime_type": image[0] if image else None,
    }
    return trace_model_request(operation, request, invoke)


def _neuraldeep_messages(messages: list[dict], system_instruction: str) -> list[dict]:
    wire_messages: list[dict] = [{"role": "system", "content": system_instruction}]
    for msg in messages:
        role = msg["role"]
        if role == "tool":
            wire_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": msg["tool_call_id"],
                    "content": msg["content"],
                }
            )
        elif role == "assistant" and msg.get("tool_calls"):
            wire_messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or None,
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                            },
                        }
                        for call in msg["tool_calls"]
                    ],
                }
            )
        else:
            wire_messages.append({"role": role, "content": msg.get("content", "")})
    return wire_messages


def _parse_neuraldeep_call(raw: dict, index: int) -> dict:
    function = raw["function"]
    call = {"id": str(raw.get("id") or f"call_{index}"), "name": str(function["name"]), "arguments": {}}
    raw_args = function.get("arguments") or "{}"
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except ValueError as error:
        call["error"] = f"Некорректный JSON аргументов: {error}"
        return call

    if isinstance(args, dict):
        call["arguments"] = args
    else:
        call["error"] = "Аргументы инструмента должны быть JSON-объектом."
    return call


def _request_neuraldeep_tools(
    api_key: str,
    messages: list[dict],
    tools: list[dict],
    *,
    model: str,
    system_instruction: str,
    max_tokens: int,
    timeout: int,
    allow_tools: bool = True,
) -> dict:
    payload: dict[str, object] = {
        "model": model,
        "messages": _neuraldeep_messages(messages, system_instruction),
        "tools": tools,
        "tool_choice": "auto" if allow_tools else "none",
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    message = _neuraldeep_message(api_key, payload, timeout, allow_tools=allow_tools)
    try:
        content = message.get("content") or ""
        if not isinstance(content, str):
            content = ""
        parsed_calls = [
            _parse_neuraldeep_call(call, index) for index, call in enumerate(message.get("tool_calls") or [])
        ]
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("В ответе сервиса отсутствует результат.") from None
    return {"content": content.strip(), "tool_calls": parsed_calls}


def _google_messages(messages: list[dict]) -> list[dict]:
    contents: list[dict] = []
    for msg in messages:
        role = msg["role"]
        if role == "tool":
            try:
                response_obj = json.loads(msg["content"])
                if not isinstance(response_obj, dict):
                    response_obj = {"result": response_obj}
            except ValueError:
                response_obj = {"result": msg["content"]}
            part = {"functionResponse": {"name": msg["name"], "response": response_obj}}
            if (
                contents
                and contents[-1]["role"] == "user"
                and any("functionResponse" in p for p in contents[-1]["parts"])
            ):
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
        elif role == "assistant":
            parts: list[dict] = []
            if msg.get("content"):
                parts.append({"text": msg["content"]})
            for call in msg.get("tool_calls") or []:
                parts.append({"functionCall": {"name": call["name"], "args": call["arguments"]}})
            if parts:
                contents.append({"role": "model", "parts": parts})
        else:
            contents.append({"role": "user", "parts": [{"text": msg.get("content", "")}]})
    return contents


def _request_google_tools(
    api_key: str,
    messages: list[dict],
    tools: list[dict],
    *,
    model: str,
    system_instruction: str,
    max_tokens: int,
    thinking_level: str,
    timeout: int,
    allow_tools: bool = True,
) -> dict:
    declarations = [
        {
            "name": tool["function"]["name"],
            "description": tool["function"]["description"],
            "parameters": _without_schema_keys(tool["function"]["parameters"], {"additionalProperties"}),
        }
        for tool in tools
    ]
    payload: dict[str, object] = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": _google_messages(messages),
        "tools": [{"functionDeclarations": declarations}],
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "temperature": 0,
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }
    if not allow_tools:
        payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
    parts = _google_parts(api_key, model, payload, timeout)
    try:
        text_parts = []
        parsed_calls = []
        # Call IDs use the original position, including skipped parts.
        for idx, part in enumerate(parts):
            if part.get("thought"):
                continue
            if part.get("text"):
                text_parts.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"]
                args = fc.get("args")
                parsed_calls.append(
                    {
                        "id": f"gcall_{idx}_{fc['name']}",
                        "name": str(fc["name"]),
                        "arguments": args if isinstance(args, dict) else {},
                    }
                )
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("В ответе сервиса отсутствует результат.") from None
    return {"content": "".join(text_parts).strip(), "tool_calls": parsed_calls}


def request_agent_step(
    messages: list[dict],
    tools: list[dict],
    *,
    system_instruction: str,
    operation: str = "dialog_agent",
    max_tokens: int = 1536,
    model: str = MODEL,
    thinking_level: str = "minimal",
    timeout: int = DEFAULT_TIMEOUT,
    allow_tools: bool = True,
) -> dict:
    """Call the LLM with native tool definitions (NeuralDeep primary, Google fallback)."""
    def invoke():
        if os.getenv("AI_BROKER_URL") and not os.getenv("AI_WORKER"):
            from services.worker.tasks import submit
            return submit("agent", dict(messages=messages, tools=tools, operation=operation,
                                        system_instruction=system_instruction, max_tokens=max_tokens,
                                        model=model, thinking_level=thinking_level, timeout=timeout,
                                        allow_tools=allow_tools))
        return _with_fallback(
            _request_neuraldeep_tools, _request_google_tools, messages, tools,
            operation=operation, model=model, thinking_level=thinking_level,
            system_instruction=system_instruction, max_tokens=max_tokens, timeout=timeout,
            allow_tools=allow_tools,
        )

    request = {
        "operation": operation,
        "messages": messages,
        "tools": tools,
        "system_instruction": system_instruction,
        "model_requested": model,
        "max_tokens": max_tokens,
        "allow_tools": allow_tools,
    }
    return trace_model_request(operation, request, invoke)


def _should_fallback(error: RuntimeError) -> bool:
    if isinstance(error, ProviderError):
        return error.retryable
    return isinstance(error.__cause__, OSError)


def _with_fallback(neuraldeep, google, *args, operation: str, model: str, thinking_level: str, **kwargs):
    """Use one request ID for both attempts, regardless of the response format."""
    _LAST_MODEL_METADATA.set(None)
    request_id = uuid4().hex[:12]
    primary_key = _env_value(NEURALDEEP_KEY_NAME)
    google_key = _env_value(KEY_NAME)
    if not primary_key and not google_key:
        raise RuntimeError(f"Укажи {KEY_NAME} или {NEURALDEEP_KEY_NAME} в файле {ENV_FILE}.")

    def try_google():
        result = _logged_request(
            request_id, operation, "Google AI Studio", model, monotonic(), google,
            google_key, *args, model=model, thinking_level=thinking_level, **kwargs,
        )
        _LAST_MODEL_METADATA.set({"provider": "Google AI Studio", "model": model})
        return result

    if not primary_key:
        return try_google()
    primary_model = _env_value(NEURALDEEP_MODEL_NAME) or NEURALDEEP_MODEL
    if operation == "weekly_menu" and primary_model == "qwen4-35b-a3b":
        # Keep the output budget for the seven-day JSON instead of a long reasoning trace.
        primary_model = "qwen4-35b-a3b-noreason"
    try:
        result = _logged_request(
            request_id, operation, "NeuralDeep", primary_model, monotonic(), neuraldeep,
            primary_key, *args, model=primary_model, **kwargs,
        )
        _LAST_MODEL_METADATA.set({"provider": "NeuralDeep", "model": primary_model})
        return result
    except RuntimeError as primary_error:
        if not google_key or not _should_fallback(primary_error):
            raise
        try:
            return try_google()
        except RuntimeError as google_error:
            secrets = (primary_key, google_key)
            first = _mask_secrets(str(primary_error), secrets)[:300]
            second = _mask_secrets(str(google_error), secrets)[:300]
            raise ProviderError(
                f"Не сработали оба провайдера. NeuralDeep: {first} Google AI Studio: {second}",
                status_code=google_error.status_code if isinstance(google_error, ProviderError) else None,
                retryable=_should_fallback(google_error),
            ) from None
