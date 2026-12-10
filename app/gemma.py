"""LLM client with Google AI Studio primary and NeuralDeep fallback."""

import base64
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

MODEL = "gemma-4-31b-it"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
LOG_FILE = ENV_FILE.parent / "logs" / "vlm.log"
KEY_NAME = "GEMINI_API_KEY"

NEURALDEEP_KEY_NAME = "NEURALDEEP_API_KEY"
NEURALDEEP_BASE_URL_NAME = "NEURALDEEP_BASE_URL"
NEURALDEEP_MODEL_NAME = "NEURALDEEP_MODEL"
NEURALDEEP_BASE_URL = "https://api.neuraldeep.ru/v1"
NEURALDEEP_MODEL = "gemma-4-31b-noreason"
DEFAULT_TIMEOUT = 120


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


def _logged_request(request_id: str, operation: str, provider: str, model_name: str, started: float, request, *args, **kwargs):
    try:
        result = request(*args, **kwargs)
    except Exception as error:
        # Record the HTTP status and a coarse category; never log prompts or provider bodies.
        code = getattr(error, "code", None)
        if not isinstance(code, int):
            match = re.search(r"\bHTTP (\d{3})\b", str(error))
            code = int(match.group(1)) if match else None
        message = str(error).casefold()
        cause = error.__cause__
        if any(term in message for term in ("quota", "resource_exhausted", "billing")):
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
        raise RuntimeError(_format_http_error(provider, error, secrets)) from None
    except OSError as error:
        raise RuntimeError("Не удалось получить ответ. Сервис недоступен.") from error
    except ValueError:
        raise RuntimeError("Сервис вернул некорректный ответ API.") from None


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
        raise RuntimeError("Не удалось разобрать JSON-ответ сервиса.") from None


def _simplify_google_schema(node: object) -> object:
    """Drop array length bounds so complex nested schemas fit Google AI Studio limits."""
    if isinstance(node, list):
        return [_simplify_google_schema(item) for item in node]
    if isinstance(node, dict):
        return {
            key: _simplify_google_schema(value)
            for key, value in node.items()
            if key not in ("minItems", "maxItems")
        }
    return node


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
    parts = []
    if image is not None:
        mime_type, data = image
        parts.append({"inline_data": {
            "mime_type": mime_type, "data": base64.b64encode(data).decode("ascii"),
        }})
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
            responseJsonSchema=_simplify_google_schema(response_schema),
        )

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
            raise RuntimeError("Ответ сервиса оборвался по лимиту токенов.")
        if reason not in (None, "STOP"):
            raise RuntimeError(f"Сервис завершил ответ со статусом {reason}.")
        model_output = "".join(
            part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought")
        ).strip()
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("В ответе сервиса отсутствует результат.") from None
    return _extract_json(model_output)


def _request_neuraldeep(
    api_key: str,
    prompt: str | None,
    *,
    max_tokens: int | None,
    image: tuple[str, bytes] | None,
    system_instruction: str | None,
    response_schema: dict | None,
    timeout: int = DEFAULT_TIMEOUT,
) -> object:
    base_url = (_env_value(NEURALDEEP_BASE_URL_NAME) or NEURALDEEP_BASE_URL).rstrip("/")
    model = _env_value(NEURALDEEP_MODEL_NAME) or NEURALDEEP_MODEL

    messages = []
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
            raise RuntimeError("Ответ сервиса оборвался по лимиту токенов.")
        if reason not in (None, "stop"):
            raise RuntimeError(f"Сервис завершил ответ со статусом {reason}.")
        content = choice["message"]["content"]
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
    request_id = uuid4().hex[:12]
    google_key = _env_value(KEY_NAME)
    neuraldeep_key = _env_value(NEURALDEEP_KEY_NAME)

    if not google_key and not neuraldeep_key:
        raise RuntimeError(f"Укажи {KEY_NAME} или {NEURALDEEP_KEY_NAME} в файле {ENV_FILE}.")

    if not google_key:
        return _logged_request(request_id, operation, "NeuralDeep", _env_value(NEURALDEEP_MODEL_NAME) or NEURALDEEP_MODEL, monotonic(), _request_neuraldeep,
            neuraldeep_key or "",
            prompt,
            max_tokens=max_tokens,
            image=image,
            system_instruction=system_instruction,
            response_schema=response_schema,
            timeout=timeout,
        )

    google_started = monotonic()
    try:
        return _logged_request(request_id, operation, "Google AI Studio", model, google_started, _request_google,
            google_key,
            prompt,
            max_tokens=max_tokens,
            image=image,
            model=model,
            system_instruction=system_instruction,
            response_schema=response_schema,
            thinking_level=thinking_level,
            timeout=timeout,
        )
    except RuntimeError as google_error:
        if not neuraldeep_key:
            raise
        fallback_model = _env_value(NEURALDEEP_MODEL_NAME) or NEURALDEEP_MODEL
        try:
            return _logged_request(request_id, operation, "NeuralDeep", fallback_model, monotonic(), _request_neuraldeep,
                neuraldeep_key,
                prompt,
                max_tokens=max_tokens,
                image=image,
                system_instruction=system_instruction,
                response_schema=response_schema,
                timeout=timeout,
            )
        except RuntimeError as fallback_error:
            secrets = tuple(key for key in (google_key, neuraldeep_key) if key)
            google_detail = _mask_secrets(str(google_error), secrets)[:300]
            fallback_detail = _mask_secrets(str(fallback_error), secrets)[:300]
            raise RuntimeError(
                f"Не сработали оба провайдера. Google AI Studio: {google_detail} NeuralDeep: {fallback_detail}"
            ) from None
