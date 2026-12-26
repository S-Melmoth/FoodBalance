"""Telegram transport. Only this container holds the bot token."""
import asyncio
import logging
import os
import re

from aiohttp import ClientError, ClientSession, ClientTimeout, web

METHODS = {"sendMessage", "editMessageText", "deleteMessage", "sendChatAction",
           "answerCallbackQuery", "getFile", "getMe"}
BACKEND = "http://backend:8081/updates"


async def poll(session, token, bot_id, origin):
    offset = None
    delay = 1
    # Register first so the backend can replay an interrupted delivery.
    updates = []
    while True:
        try:
            if updates is None:
                params = {"timeout": 30, "allowed_updates": ["message", "callback_query"]}
                if offset is not None:
                    params["offset"] = offset
                async with session.post(f"{origin}/bot{token}/getUpdates", json=params) as resp:
                    data = await resp.json()
                    if not data.get("ok"):
                        logging.warning("Telegram polling failed (HTTP %s)", resp.status)
                        await asyncio.sleep(data.get("parameters", {}).get("retry_after", 5))
                        continue
                    updates = data["result"]
            async with session.post(BACKEND, json={"bot_id": bot_id, "updates": updates}) as resp:
                resp.raise_for_status()
            # Never acknowledge a batch to Telegram before its SQLite commit.
            if updates:
                offset = updates[-1]["update_id"] + 1
            updates = None
            delay = 1
        except (ClientError, TimeoutError, ValueError) as exc:
            logging.warning("Polling interrupted (%s)", type(exc).__name__)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)


async def main(origin="https://api.telegram.org"):
    token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    if not re.fullmatch(r"[0-9]+:[\w-]+", token):
        raise SystemExit("Проверь TELEGRAM_BOT_TOKEN")
    bot_id = int(token.split(":")[0])
    async with ClientSession(timeout=ClientTimeout(total=50)) as session:
        async def relay(request):
            method = request.match_info.get("method")
            if method:
                if method not in METHODS:
                    raise web.HTTPNotFound()
                url = f"{origin}/bot{token}/{method}"
            else:
                path = request.match_info["path"]
                if not re.fullmatch(r"photos/[\w-]+\.\w+", path):
                    raise web.HTTPNotFound()
                url = f"{origin}/file/bot{token}/{path}"
            try:
                async with session.request(
                    request.method, url, data=await request.read(), allow_redirects=False,
                    headers={"Content-Type": request.headers.get("Content-Type", "application/octet-stream")},
                ) as response:
                    return web.Response(status=response.status, body=await response.read(),
                                        content_type=response.content_type)
            except (ClientError, TimeoutError):
                return web.json_response({"ok": False, "error_code": 503,
                                          "description": "Telegram unavailable"}, status=503)

        app = web.Application()
        app.router.add_post(f"/{bot_id}/call/{{method}}", relay)
        app.router.add_get(f"/{bot_id}/file/{{path:.*}}", relay)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, '0.0.0.0', 8082).start()
        try:
            await poll(session, token, bot_id, origin)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
