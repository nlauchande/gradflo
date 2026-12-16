"""A stand-in for a language model, for testing only.

It speaks just enough of the OpenAI chat API for this template and answers
by looking for keywords, so `uv run start.py check` can exercise the tracing
and evaluation code without downloading a model. To try it by hand:

    python fake_llm.py --port 5201
    LLM_BASE_URL=http://127.0.0.1:5201/v1 python evaluate.py
"""

from __future__ import annotations

import argparse
import json
import time
import socketserver
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEYWORDS = {
    "billing": ["charged", "refund", "invoice", "price", "payment", "receipt"],
    "technical": ["crash", "error", "export", "sync", "load", "notification"],
    "account": ["password", "email address", "delete my account", "log in", "admin"],
    "shipping": ["order", "tracking", "package", "delivery", "parcel", "deliver"],
}


def answer(ticket: str) -> str:
    text = ticket.lower()
    for label, words in KEYWORDS.items():
        if any(word in text for word in words):
            return label
    return "I am not sure."


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send({"status": "ok"})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ticket = request["messages"][-1]["content"]
        self._send({
            "id": "fake-1", "object": "chat.completion", "created": int(time.time()),
            "model": request.get("model", "fake"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": answer(ticket)}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })

    def log_message(self, *args) -> None:  # keep the terminal quiet
        pass


class Server(ThreadingHTTPServer):
    def server_bind(self) -> None:
        # Skip HTTPServer's reverse DNS lookup of its own address, which can
        # take tens of seconds on macOS.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=5201)
    port = parser.parse_args().port
    server = Server(("127.0.0.1", port), Handler)
    print(f"Fake LLM listening on http://127.0.0.1:{port}/v1", flush=True)
    server.serve_forever()
