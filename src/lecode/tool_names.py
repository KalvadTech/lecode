"""Tool-name spelling: the two accepted forms of an MCP tool name."""

from __future__ import annotations


def mcp_parts(tool_name: str) -> tuple[str, str] | None:
    """Split an MCP tool name into (server, tool); None for non-MCP tools."""
    if tool_name.startswith("mcp:"):
        parts = tool_name.split(":", 2)
        if len(parts) == 3 and parts[1] and parts[2]:
            return parts[1], parts[2]
        return None
    if tool_name.startswith("mcp__"):
        rest = tool_name[5:]
        if "__" in rest:
            server, tool = rest.split("__", 1)
            if server and tool:
                return server, tool
    return None


def normalize_mcp_name(tool_name: str) -> str:
    """Canonical ``mcp:<server>:<tool>`` form (underscores in server → dashes)."""
    parts = mcp_parts(tool_name)
    if parts is None:
        return tool_name
    return f"mcp:{parts[0].replace('_', '-')}:{parts[1]}"
