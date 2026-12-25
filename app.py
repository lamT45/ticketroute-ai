"""Local browser demo for the trained classifier."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from model import ROOT, load_model, predict

MODEL = None


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            self.respond(404, b"Not found", "text/plain")
            return
        self.respond(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/predict":
            self.respond(404, b"Not found", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError()
            payload = json.loads(self.rfile.read(length))
            message = payload["text"]
            if not isinstance(message, str) or not message.strip() or len(message) > 2000:
                raise ValueError()
        except (ValueError, KeyError, TypeError):
            self.respond(400, b'{"error":"Enter 1 to 2000 characters."}', "application/json")
            return
        result = predict(MODEL, message)
        self.respond(200, json.dumps(result).encode(), "application/json")


if __name__ == "__main__":
    MODEL = load_model()
    print("TicketRoute AI: http://localhost:8000", flush=True)
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
