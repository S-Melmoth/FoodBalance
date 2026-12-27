"""Public web API and private Telegram ingress, sharing one database."""
import asyncio
import logging
import os
from threading import Thread

from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.types import Update
from aiohttp import web

from . import api as webapp
from app.history import DB_PATH
from app.phoenix_evaluator import sync_phoenix_evaluator_model
from services.telegram.handlers import create_dispatcher
from services.telegram.inbox import Inbox, WORKERS


def create_app(db_path=DB_PATH, gateway="http://bot:8082"):
    app = web.Application(client_max_size=17 * 1024 * 1024)
    lock = asyncio.Lock()
    workers = []
    inbox = bot = None

    async def receive(request):
        nonlocal inbox, bot
        try:
            data = await request.json()
            bot_id = int(data["bot_id"])
            updates = [Update.model_validate(item) for item in data["updates"]]
        except (ValueError, KeyError, TypeError):
            raise web.HTTPBadRequest() from None
        async with lock:
            if not inbox or bot_id != inbox.bot_id or any(task.done() for task in workers):
                await stop_workers()
                new = Inbox(db_path, bot_id)
                users = await asyncio.to_thread(new.initialize)
                api = TelegramAPIServer(base=f"{gateway}/{bot_id}/call/{{method}}",
                                        file=f"{gateway}/{bot_id}/file/{{path}}")
                # aiogram requires a numeric bot identity. The gateway owns the secret.
                bot = Bot(f"{bot_id}:gateway", session=AiohttpSession(api=api))
                dispatcher = create_dispatcher(db_path)
                new.schedule(users)
                workers.extend(asyncio.create_task(new.worker(bot, dispatcher)) for _ in range(WORKERS))
                inbox = new
            async with inbox.lock:
                inbox.schedule(await asyncio.to_thread(inbox.store, updates))
        return web.json_response({"ok": True})

    async def stop_workers():
        nonlocal inbox, bot
        for task in workers:
            task.cancel()
        for result in await asyncio.gather(*workers, return_exceptions=True):
            if isinstance(result, Exception):
                logging.error("Telegram worker stopped (%s)", type(result).__name__)
        workers.clear()
        if bot:
            await bot.session.close()
        inbox = bot = None

    async def lifecycle(app):
        server = webapp.ThreadingHTTPServer(("0.0.0.0", 8000), webapp.Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        yield
        await stop_workers()
        server.shutdown()
        server.server_close()

    app.cleanup_ctx.append(lifecycle)
    app.router.add_post("/updates", receive)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "")
    judge_model = os.getenv("PHOENIX_EVALUATOR_MODEL", "").strip()
    if endpoint and judge_model:
        try:
            changed = sync_phoenix_evaluator_model(endpoint, judge_model)
            logging.info(
                "Phoenix judge model %s (%s)",
                judge_model,
                "updated" if changed else "already configured",
            )
        except Exception as error:
            logging.warning("Phoenix judge model sync failed (%s)", type(error).__name__)
    web.run_app(create_app(), port=8081, access_log=None)
