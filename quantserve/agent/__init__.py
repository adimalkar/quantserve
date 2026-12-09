"""Token-efficient agent integrations: progressive-disclosure SKILL.md and 3-tool MCP server."""
from quantserve.agent.mcp_server import (
    MCP_TOOLS,
    QuantServeMCPServer,
    format_compact_inspect,
    format_compact_summary,
    run_stdio_mcp_server,
)
from quantserve.agent.skill import install_skill

__all__ = [
    "MCP_TOOLS",
    "QuantServeMCPServer",
    "format_compact_inspect",
    "format_compact_summary",
    "run_stdio_mcp_server",
    "install_skill",
]
