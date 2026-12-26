"""Only model calls cross the broker. Tool execution and commits stay in the backend."""
import logging
import os

from celery import Celery
from celery.exceptions import TimeoutError as ResultTimeout

from app import gemma

broker = os.environ["AI_BROKER_URL"]
queue = Celery("foodbalance", broker=broker, backend=broker)
queue.conf.update(
    accept_content=["json"], task_serializer="json", result_serializer="json",
    task_default_queue="inference", worker_prefetch_multiplier=1,
    result_expires=900, broker_transport_options={"socket_connect_timeout": 3},
    task_publish_retry=False, task_acks_late=True, worker_hijack_root_logger=False,
)


@queue.task(name="foodbalance.infer")
def infer(kind, params):
    if not os.getenv("AI_WORKER"):
        raise RuntimeError("Missing AI_WORKER")
    try:
        if kind == "json":
            value = gemma.request_json(**params)
        elif kind == "agent":
            value = gemma.request_agent_step(**params)
        else:
            raise ValueError("Unknown inference operation")
        return {"value": value, "model": gemma.get_last_model_metadata()}
    except gemma.ProviderError as exc:
        return {"error": str(exc), "status": exc.status_code, "retryable": exc.retryable}
    except gemma.ModelResponseError as exc:
        return {"invalid_response": str(exc)}
    except (RuntimeError, ValueError) as exc:
        return {"error": str(exc)}
    except Exception as exc:
        logging.error("Inference failed (%s)", type(exc).__name__)
        return {"error": "Не удалось обработать ответ модели."}


def submit(kind, params):
    # Allow both the primary and fallback provider their own timeout.
    runtime = 2 * params["timeout"] + 15
    try:
        task = infer.apply_async(
            args=(kind, params), expires=60, time_limit=runtime,
            argsrepr="(model request)", kwargsrepr="{}",
        )
        result = task.get(timeout=runtime + 60)
    except ResultTimeout:
        raise gemma.ProviderError("Истекло время ожидания модели.", retryable=True) from None
    except Exception as exc:
        logging.warning("Inference queue unavailable (%s)", type(exc).__name__)
        raise gemma.ProviderError("Сервис ИИ временно недоступен.", retryable=True) from None
    if "invalid_response" in result:
        raise gemma.ModelResponseError(result["invalid_response"])
    if "error" in result:
        raise gemma.ProviderError(result["error"], status_code=result.get("status"),
                                  retryable=result.get("retryable", False))
    gemma.set_last_model_metadata(result.get("model"))
    return result["value"]
