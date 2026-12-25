"""Durable Telegram inbox for a single polling process and a pool of async workers."""

import asyncio
from functools import partial
import logging
from pathlib import Path
import sqlite3

from aiogram import Bot, Dispatcher
from aiogram.enums import ChatType
from aiogram.exceptions import (
    TelegramAPIError, TelegramNetworkError, TelegramRetryAfter, TelegramServerError,
)
from aiogram.types import Message, Update

from app.history import transaction

logger = logging.getLogger(__name__)
WORKERS = 4
TRANSIENT_ERRORS = (TelegramNetworkError, TelegramServerError, TelegramRetryAfter)


def private_user(update: Update) -> int | None:
    event = update.callback_query or update.message
    message = update.callback_query.message if update.callback_query else update.message
    if isinstance(message, Message) and message.chat.type == ChatType.PRIVATE and event.from_user:
        return event.from_user.id
    return None


class Inbox:
    """Keep each user's updates in arrival order, including across restarts."""

    def __init__(self, path: Path, bot_id: int):
        self.path = path
        self.bot_id = bot_id
        self.ready: asyncio.Queue[int] = asyncio.Queue()
        self.scheduled: set[int] = set()
        self.lock = asyncio.Lock()

    def initialize(self) -> list[int]:
        with transaction(self.path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS telegram_inbox (
                    bot_id INTEGER NOT NULL,
                    update_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    payload TEXT,
                    reply TEXT,
                    finished_at INTEGER,
                    UNIQUE (bot_id, update_id)
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS telegram_pending
                ON telegram_inbox(bot_id, user_id) WHERE finished_at IS NULL
            """)
            db.execute("DELETE FROM telegram_inbox WHERE finished_at < unixepoch() - 172800")
            rows = db.execute("""
                SELECT user_id FROM telegram_inbox
                WHERE bot_id = ? AND finished_at IS NULL
                GROUP BY user_id ORDER BY MIN(rowid)
            """, (self.bot_id,))
            return [row["user_id"] for row in rows]

    def store(self, updates: list[Update]) -> list[int]:
        users = []
        with transaction(self.path) as db:
            for update in updates:
                user = private_user(update)
                if user is None:
                    continue
                saved = db.execute("""
                    INSERT INTO telegram_inbox (bot_id, update_id, user_id, payload)
                    VALUES (?, ?, ?, ?) ON CONFLICT (bot_id, update_id) DO NOTHING
                """, (self.bot_id, update.update_id, user, update.model_dump_json(exclude_none=True)))
                if saved.rowcount:
                    users.append(user)
        return users

    def schedule(self, users: list[int]) -> None:
        for user in users:
            if user not in self.scheduled:
                self.scheduled.add(user)
                self.ready.put_nowait(user)

    def next_update(self, user: int) -> sqlite3.Row | None:
        with transaction(self.path) as db:
            return db.execute("""
                SELECT update_id, payload, reply FROM telegram_inbox
                WHERE bot_id = ? AND user_id = ? AND finished_at IS NULL
                ORDER BY rowid LIMIT 1
            """, (self.bot_id, user)).fetchone()

    def save_reply(self, update_id: int, db: sqlite3.Connection, reply: str) -> None:
        # Called inside the same transaction that publishes the turn or confirms a draft.
        db.execute(
            "UPDATE telegram_inbox SET reply = ? WHERE bot_id = ? AND update_id = ?",
            (reply, self.bot_id, update_id),
        )

    def finish(self, update_id: int) -> None:
        with transaction(self.path) as db:
            db.execute("""
                UPDATE telegram_inbox SET payload = NULL, reply = NULL, finished_at = unixepoch()
                WHERE bot_id = ? AND update_id = ?
            """, (self.bot_id, update_id))

    async def receive(self, bot: Bot, dispatcher: Dispatcher) -> None:
        offset = None
        delay = 1
        while True:
            try:
                updates = await bot.get_updates(
                    offset=offset, timeout=30, request_timeout=45,
                    allowed_updates=dispatcher.resolve_used_update_types(),
                )
            except TRANSIENT_ERRORS as error:
                logger.warning("Polling interrupted (%s)", type(error).__name__)
                await asyncio.sleep(getattr(error, "retry_after", delay))
                delay = min(delay * 2, 30)
                continue
            delay = 1
            if updates:
                async with self.lock:
                    self.schedule(await asyncio.to_thread(self.store, updates))
                # Telegram acknowledges this batch only on the next getUpdates call.
                offset = updates[-1].update_id + 1

    async def deliver(self, bot: Bot, dispatcher: Dispatcher, row: sqlite3.Row) -> None:
        update_id = row["update_id"]
        update = Update.model_validate_json(row["payload"], context={"bot": bot})
        await dispatcher.feed_update(
            bot, update, on_saved=partial(self.save_reply, update_id), saved_reply=row["reply"],
        )

    async def worker(self, bot: Bot, dispatcher: Dispatcher) -> None:
        while True:
            user = await self.ready.get()
            try:
                async with self.lock:
                    row = await asyncio.to_thread(self.next_update, user)
                    if row is None:
                        self.scheduled.remove(user)
                        continue
                await self.process(bot, dispatcher, user, row)
                self.ready.put_nowait(user)
            finally:
                self.ready.task_done()

    async def process(self, bot: Bot, dispatcher: Dispatcher, user: int, row: sqlite3.Row) -> None:
        delay = 1
        while True:
            try:
                await self.deliver(bot, dispatcher, row)
                break
            except (*TRANSIENT_ERRORS, sqlite3.OperationalError) as error:
                logger.warning("Retrying update %s (%s)", row["update_id"], type(error).__name__)
                await asyncio.sleep(getattr(error, "retry_after", delay))
                delay = min(delay * 2, 60)
                row = await asyncio.to_thread(self.next_update, user)
            except TelegramAPIError as error:
                logger.warning("Delivery failed for update %s (%s)", row["update_id"], type(error).__name__)
                break
        await asyncio.to_thread(self.finish, row["update_id"])

    async def run(self, bot: Bot, dispatcher: Dispatcher) -> None:
        self.schedule(await asyncio.to_thread(self.initialize))
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self.receive(bot, dispatcher))
            for _ in range(WORKERS):
                tasks.create_task(self.worker(bot, dispatcher))
