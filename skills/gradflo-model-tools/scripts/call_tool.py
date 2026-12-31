"""Call one tool through an MCP client configuration, without starting a client.

    uv run python call_tool.py .mcp.json <server> list
    uv run python call_tool.py .mcp.json <server> predict '{"inputs": {...}, "units": {...}}'

It starts the server the way the configuration says, so a call that works here
shows that the entry in the file is right. Run it from the gradflo project, whose
environment has the official `mcp` package.
"""

import asyncio
import json
import os
import sys

try:
    from mcp import Client, MCPError, StdioServerParameters, types
except ImportError:
    sys.exit("This Python has no `mcp` package, or an old one. Run this with `uv run python` from the "
             "gradflo project. If that is what you did, its gradflo is too old: "
             "`uv lock --upgrade-package gradflo`.")


async def call(server: dict, tool: str, arguments: dict) -> dict:
    command = StdioServerParameters(command=server["command"], args=server.get("args", []),
                                    env={**os.environ, **server.get("env", {})})
    me = types.Implementation(name="gradflo-skill-test", version="1")
    async with Client(command, client_info=me) as client:
        if tool == "list":
            tools = (await client.list_tools()).tools
            return {"tools": [t.model_dump(by_alias=True, exclude_none=True) for t in tools]}
        return (await client.call_tool(tool, arguments)).structured_content


def main() -> None:
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    path, name, tool = sys.argv[1:4]
    arguments = json.loads(sys.argv[4]) if len(sys.argv) == 5 else {}
    with open(path, encoding="utf-8") as file:
        servers = json.load(file)["mcpServers"]
    if name not in servers:
        sys.exit(f"{path} has no server {name!r}. It has: {', '.join(servers)}.")
    answer = problem = None
    try:
        answer = asyncio.run(call(servers[name], tool, arguments))
    except* (MCPError, OSError) as group:  # the client puts what went wrong in groups
        problem = group
        while isinstance(problem, BaseExceptionGroup):
            problem = problem.exceptions[0]
    if problem:
        sys.exit(f"No answer from {name}: {problem}")
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    main()
