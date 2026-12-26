FROM python:3.11-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

FROM base AS telegram-deps
COPY services/telegram/requirements.txt requirements-telegram.txt
RUN pip install --no-cache-dir -r requirements-telegram.txt

FROM telegram-deps AS telegram
COPY services/telegram/gateway.py services/telegram/
USER nobody
CMD ["python", "-m", "services.telegram.gateway"]

FROM base AS worker
COPY services/worker/requirements.txt requirements-ai.txt
RUN pip install --no-cache-dir -r requirements-ai.txt
COPY app/ app/
COPY data/ data/
COPY services/worker/*.py services/worker/
RUN mkdir logs && chown nobody:nogroup logs
USER nobody
CMD ["celery", "-A", "services.worker.tasks:queue", "worker", "--concurrency=2", "--loglevel=WARNING", "--without-gossip", "--without-mingle"]

FROM worker AS backend
USER root
COPY --from=telegram-deps /usr/local/lib/python3.11/site-packages/ /usr/local/lib/python3.11/site-packages/
COPY services/backend/*.py services/backend/
COPY services/telegram/*.py services/telegram/
RUN mkdir /storage && chown nobody:nogroup /storage
USER nobody
CMD ["python", "-m", "services.backend.server"]
