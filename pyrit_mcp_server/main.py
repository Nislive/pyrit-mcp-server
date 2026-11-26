"""
PyRIT Red Teaming MCP Server — entry point.

A modular MCP server exposing Microsoft PyRIT (1.2.1) as 31 MCP tools
for authorized AI security testing.

Usage:
    python -m pyrit_mcp_server.main
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("PyRIT Red Teaming Server")

# Register all tool modules on the single MCPServer instance
from pyrit_mcp_server.tools import (
    attacks,
    converters,
    datasets,
    memory_tools,
    scenarios,
    scoring,
    targets,
)

targets.register(mcp)
attacks.register(mcp)
scoring.register(mcp)
converters.register(mcp)
scenarios.register(mcp)
datasets.register(mcp)
memory_tools.register(mcp)


if __name__ == "__main__":
    mcp.run()
