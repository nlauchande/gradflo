"""Call a server with the `mcp` package's own client.

Run by a Python that has `mcp` installed, which gradflo's environment does not.
Reads {"command", "args", "calls": [{"name", "arguments"}]} as JSON on stdin and
writes {"tools", "results"} on stdout.
"""

import asyncio
import json
import sys

from mcp import Client, StdioServerParameters


async def main() -> None:
    job = json.load(sys.stdin)
    async with Client(StdioServerParameters(command=job["command"], args=job["args"])) as client:
        tools = await client.list_tools()
        results = []
        for call in job["calls"]:
            result = await client.call_tool(call["name"], call["arguments"])
            results.append({"is_error": result.is_error, "content": result.structured_content,
                            "text": result.content[0].text})
    json.dump({"tools": [t.name for t in tools.tools], "results": results}, sys.stdout)


asyncio.run(main())
