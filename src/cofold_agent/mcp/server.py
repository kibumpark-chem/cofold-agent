"""``cofold-agent-mcp`` — the same tools, over MCP.

The registry is the single definition: a tool's MCP schema is its Pydantic
input model, and its MCP result is the serialised
:class:`~cofold_agent.types.ToolResult`. Nothing is restated here, so the MCP
surface cannot drift from the Python API or the CLI.

Two deliberate choices about failure. A tool that fails returns its typed error
as ordinary content with ``isError`` set, rather than raising, because the error
*is* the answer — a planner needs to read ``MISSING_DEPENDENCY`` and choose
something else, not see a transport exception. And the ``mcp`` package is an
optional extra, so the descriptor and dispatch logic below are importable and
testable without it; only :func:`main` needs it installed.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .. import __version__
from ..config import load_cluster_config
from ..errors import CofoldError, MissingDependencyError
from ..paths import Workspace
from ..runmode import RunMode, default_run_mode
from ..tools import TOOL_REGISTRY, ToolContext, run_tool

SERVER_NAME = "cofold-agent"
WORKSPACE_ENV = "COFOLD_WORKSPACE"


def build_tool_descriptors() -> list[dict[str, Any]]:
    """One descriptor per registered tool, in MCP's shape."""
    return [
        {
            "name": spec.name,
            "description": spec.summary,
            "inputSchema": spec.input_model.model_json_schema(),
        }
        for spec in sorted(TOOL_REGISTRY.values(), key=lambda s: s.name)
    ]


def build_context(
    cluster_config: str | None = None,
    workspace: str | None = None,
    run_mode: RunMode | None = None,
) -> ToolContext:
    """The context MCP calls run in, from the cluster config and environment."""
    config = load_cluster_config(cluster_config, allow_missing=True)
    override = workspace or os.environ.get(WORKSPACE_ENV)
    if override:
        roots = [
            path
            for path in (
                config.paths.af3_repo,
                config.paths.orthopair_repo,
                config.paths.default_msa_cache,
            )
            if path is not None
        ]
        sandbox = Workspace(override, roots)
    else:
        sandbox = config.workspace()
    sandbox.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=sandbox, run_mode=run_mode or default_run_mode(), config=config)


def call_tool(
    name: str, arguments: dict[str, Any] | None, context: ToolContext
) -> tuple[str, bool]:
    """Run one tool. Returns ``(json_text, is_error)``.

    A failure comes back as content, not an exception: the typed error is what
    the caller needs in order to choose a different action.
    """
    try:
        result = run_tool(name, arguments or {}, context)
    except CofoldError as exc:
        payload = {
            "ok": False,
            "error": {"code": exc.code.value, "message": exc.message, "details": exc.details},
        }
        return json.dumps(payload, indent=2, default=str), True
    return result.model_dump_json(indent=2), not result.ok


def _require_mcp():
    try:
        import mcp.server.stdio  # noqa: F401,PLC0415
        from mcp.server import Server  # noqa: PLC0415
        from mcp.types import TextContent, Tool  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the extra
        raise MissingDependencyError(
            "the MCP server needs the 'mcp' package; install cofold-agent[mcp]",
            package="mcp",
        ) from exc
    return Server, Tool, TextContent


def build_server(context: ToolContext | None = None):
    """Build the MCP server object, wiring the registry to its handlers.

    The ``mcp`` package changed its handler API between 1.x (``@server.list_tools()``
    decorators returning bare lists) and 2.x (``on_list_tools=`` / ``on_call_tool=``
    constructor callbacks returning ``ListToolsResult`` / ``CallToolResult``).
    Both are supported, selected by capability rather than by version string, so
    this works across the window without pinning either side.
    """
    Server, Tool, TextContent = _require_mcp()
    active = context or build_context()

    def tools() -> list:
        return [Tool(**descriptor) for descriptor in build_tool_descriptors()]

    if hasattr(Server, "list_tools"):  # mcp 1.x: decorator handlers
        server = Server(SERVER_NAME, version=__version__)

        @server.list_tools()
        async def list_tools_v1() -> list:
            return tools()

        @server.call_tool()
        async def call_tool_v1(name: str, arguments: dict[str, Any] | None) -> list:
            text, _ = call_tool(name, arguments, active)
            return [TextContent(type="text", text=text)]

        return server

    # mcp 2.x: handlers are constructor callbacks over typed request params.
    from mcp import types as mcp_types  # noqa: PLC0415

    async def on_list_tools(_ctx: Any, _params: Any) -> Any:
        return mcp_types.ListToolsResult(tools=tools())

    async def on_call_tool(_ctx: Any, params: Any) -> Any:
        text, is_error = call_tool(params.name, params.arguments, active)
        return mcp_types.CallToolResult(
            content=[TextContent(type="text", text=text)], is_error=is_error
        )

    return Server(
        SERVER_NAME,
        version=__version__,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs mcp
    """Serve the tools over stdio."""
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(
        prog="cofold-agent-mcp",
        description="Expose cofold-agent's tools over the Model Context Protocol.",
    )
    parser.add_argument("--cluster-config", metavar="PATH")
    parser.add_argument("--workspace", metavar="DIR")
    parser.add_argument("--run-mode", choices=[mode.value for mode in RunMode])
    parser.add_argument("--list", action="store_true", help="print the tool descriptors and exit")
    args = parser.parse_args(argv)

    if args.list:
        print(json.dumps(build_tool_descriptors(), indent=2))
        return 0

    context = build_context(
        args.cluster_config, args.workspace, RunMode(args.run_mode) if args.run_mode else None
    )
    server = build_server(context)

    async def serve() -> None:
        import mcp.server.stdio

        async with mcp.server.stdio.stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(serve())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
