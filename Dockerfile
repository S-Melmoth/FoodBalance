FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-telegram.txt .
RUN pip install --no-cache-dir -r requirements-telegram.txt

COPY app/ app/
COPY data/ data/
COPY telegram_bot.py telegram_queue.py telegram_ui.py ./
RUN mkdir /storage logs && chown nobody:nogroup /storage logs
USER nobody
CMD ["python", "telegram_bot.py"]
