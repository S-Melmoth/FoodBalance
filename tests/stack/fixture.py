"""Local substitutes for Telegram and the provider. Only used in the disposable stack."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time

sent = []
chat = {"id": 42, "type": "private"}


def update(i, text):
    return {"update_id": i, "message": {
        "message_id": i, "date": int(time.time()), "text": text, "chat": chat,
        "from": {"id": 42, "is_bot": False, "first_name": "Test"},
    }}


class Handler(BaseHTTPRequestHandler):
    def respond(self, data):
        raw = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.respond(sent)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.endswith("/getUpdates"):
            time.sleep(0.5)
            batch = [update(1, "2 яйца"), update(2, "да"), update(2, "да")]
            result = batch if not json.loads(raw).get("offset") else []
        elif self.path.endswith("/sendMessage"):
            sent.append("sent")
            result = {"message_id": len(sent), "chat": chat, "date": int(time.time())}
        elif self.path.endswith("/chat/completions"):
            data = json.loads(raw)
            if b"simulate-overflow" in raw:
                self.respond({"choices": [{"finish_reason": "length"}]})
                return
            content = "Ответ тестовой модели" if "tools" in data else json.dumps(
                {"image": b"data:image/jpeg;base64,/9g=" in raw})
            self.respond({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})
            return
        else:
            result = True
        self.respond({"ok": True, "result": result})


ThreadingHTTPServer(("0.0.0.0", 8090), Handler).serve_forever()
