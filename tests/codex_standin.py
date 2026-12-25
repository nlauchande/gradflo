"""A local stand-in for the model behind Codex, so that the real `codex`
program can be run without an OpenAI account.

It speaks just enough of the Responses API: it keeps every request it gets in a
file, one JSON object per line, and answers as the scenario says.

    python codex_standin.py <port> <requests.jsonl> [reply|tools|401|429|400]

- reply: one message.
- tools: asks for a shell command, then for a patch, then sends a message.
- a number: every request fails with that HTTP status.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USAGE = {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40},
         "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 8},
         "total_tokens": 120}
PATCH = "*** Begin Patch\n*** Add File: patched.txt\n+made by a patch\n*** End Patch\n"


def answer(scenario: str, request: dict) -> dict:
    """The one item the model sends back for this request."""
    done = [item.get("type") for item in request.get("input") or []]
    if scenario == "tools" and "function_call_output" not in done:
        return {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "exec_command",
                "arguments": json.dumps({"cmd": "echo hello > made.txt && cat made.txt"}),
                "status": "completed"}
    if scenario == "tools" and "custom_tool_call_output" not in done:
        return {"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_2",
                "name": "apply_patch", "input": PATCH, "status": "completed"}
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "Stand-in reply.", "annotations": []}]}


def serve(port: int, log: str, scenario: str) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def keep(self, body):
            with open(log, "a", encoding="utf-8") as file:
                file.write(json.dumps({"method": self.command, "path": self.path, "body": body}) + "\n")

        def do_GET(self):
            self.keep(None)
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
            self.keep(request)
            if scenario.isdigit():
                body = json.dumps({"error": {"message": f"stand-in error {scenario}",
                                             "type": "invalid_request_error", "code": None}}).encode()
                self.send_response(int(scenario))
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            item = answer(scenario, request)
            events = [
                {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
                {"type": "response.output_item.done", "output_index": 0, "item": item},
                {"type": "response.completed", "response": {
                    "id": "resp_1", "status": "completed", "output": [item], "usage": USAGE}},
            ]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for event in events:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "reply")
