"""Call one tool through an MCP client configuration, without starting a client.

    python call_tool.py .mcp.json <server> list
    python call_tool.py .mcp.json <server> predict '{"inputs": {...}, "units": {...}}'

It starts the server the way the configuration says, so a call that works here
shows that the entry in the file is right. Standard library only.
"""

import json
import os
import subprocess
import sys

if len(sys.argv) not in (4, 5):
    sys.exit(__doc__)
path, name, tool = sys.argv[1:4]
arguments = json.loads(sys.argv[4]) if len(sys.argv) == 5 else {}
with open(path, encoding="utf-8") as file:
    servers = json.load(file)["mcpServers"]
if name not in servers:
    sys.exit(f"{path} has no server {name!r}. It has: {', '.join(servers)}.")
server = servers[name]

last = ({"method": "tools/list"} if tool == "list" else
        {"method": "tools/call", "params": {"name": tool, "arguments": arguments}})
messages = [
    {"id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "gradflo-skill-test", "version": "1"}}},
    {"method": "notifications/initialized"},
    {"id": 2, **last},
]
done = subprocess.run(
    [server["command"], *server.get("args", [])], env={**os.environ, **server.get("env", {})},
    input="".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages),
    capture_output=True, encoding="utf-8")
answers = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
answer = next((a for a in answers if a.get("id") == 2), None)
if answer is None or "error" in answer:
    sys.exit(f"No answer from {name}: {answer['error']['message'] if answer else done.stderr[-2000:]}")
result = answer["result"]
print(json.dumps(result.get("structuredContent", result), indent=2))
