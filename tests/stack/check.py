"""Run inside the test backend with stdin, after Compose reports healthy."""
import asyncio
import json
import os
import time
from urllib.request import urlopen

import aiohttp

from app import gemma, get_history

assert not os.getenv("TELEGRAM_BOT_TOKEN") and not os.getenv("NEURALDEEP_API_KEY")
with urlopen("http://web/", timeout=5) as response:
    assert b"FoodBalance" in response.read()
for _ in range(30):
    with urlopen("http://fixture:8090/sent", timeout=5) as response:
        if len(json.load(response)) >= 2:
            break
    time.sleep(1)
else:
    raise AssertionError("Telegram replies missing")
assert len(get_history("tg:42")) == 1
with urlopen("http://fixture:8090/sent", timeout=5) as response:
    assert len(json.load(response)) == 2
with urlopen("http://web/api/users", timeout=5) as response:
    assert "tg:42" not in json.load(response)["users"]
print("Telegram delivery, duplicate confirmation and web isolation OK")
assert gemma.request_json("test", image=("image/jpeg", b"\xff\xd8"), timeout=5) == {"image": True}
result = gemma.request_agent_step([{"role": "user", "content": "test"}], [],
                                  system_instruction="test", timeout=5)
assert result["content"] == "Ответ тестовой модели", result
try:
    gemma.request_json("simulate-overflow", timeout=5)
except gemma.ModelResponseError:
    pass
else:
    raise AssertionError("Lost model error across the task queue")
print("Redis, image, dialogue inference and model errors OK")

# The browser posts multipart forms through nginx. Exercise the full HTTP path too.


async def check_web():
    async with aiohttp.ClientSession() as client:
        async def chat(message):
            form = aiohttp.FormData()
            form.add_field("message", message, content_type="text/plain")
            async with client.post("http://web/api/chat", data=form) as response:
                result = await response.json()
                assert response.status == 200, result
                return result

        assert (await chat("Объясни разницу между завтраком и обедом"))["reply"] == "Ответ тестовой модели"
        draft = (await chat("2 яйца"))["pending_action"]
        assert not get_history("local")
        async with client.post("http://web/api/chat/confirm", json={"draft_id": draft["draft_id"]}) as response:
            assert response.status == 200, await response.text()
        assert len(get_history("local")) == len(get_history("tg:42")) == 1
        print("Web chat, AI round trip and separate diaries OK")


asyncio.run(check_web())
