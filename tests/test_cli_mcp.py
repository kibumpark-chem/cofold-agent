"""The CLI and the MCP server, both generated from the tool registry.

The property under test is that there is one definition, not three: a tool
registered once appears in all three surfaces with the same schema, and a
failure comes back as a typed result rather than a traceback.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cofold_agent.cli import build_parser, main
from cofold_agent.errors import ErrorCode
from cofold_agent.mcp.server import build_tool_descriptors, call_tool
from cofold_agent.paths import Workspace
from cofold_agent.runmode import RunMode
from cofold_agent.tools import TOOL_REGISTRY, ToolContext


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    workspace = Workspace(tmp_path / "work")
    workspace.root.mkdir(parents=True, exist_ok=True)
    return ToolContext(workspace=workspace, run_mode=RunMode.DRY_RUN)


# --------------------------------------------------------------- one definition
def test_every_registered_tool_has_a_subcommand():
    import argparse

    parser = build_parser()
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    for name in TOOL_REGISTRY:
        assert name in subparsers.choices, f"{name} has no CLI subcommand"


def test_every_registered_tool_has_an_mcp_descriptor():
    descriptors = {d["name"] for d in build_tool_descriptors()}
    assert descriptors == set(TOOL_REGISTRY)


def test_mcp_descriptors_use_the_tools_own_schema():
    for descriptor in build_tool_descriptors():
        spec = TOOL_REGISTRY[descriptor["name"]]
        assert descriptor["inputSchema"] == spec.input_model.model_json_schema()
        assert descriptor["description"] == spec.summary


def test_cli_and_mcp_agree_on_schemas(capsys):
    for name in TOOL_REGISTRY:
        assert main(["schema", name]) == 0
        from_cli = json.loads(capsys.readouterr().out)
        from_mcp = next(d for d in build_tool_descriptors() if d["name"] == name)
        assert from_cli["input_schema"] == from_mcp["inputSchema"]


def test_descriptors_are_json_serialisable():
    json.dumps(build_tool_descriptors())


# ----------------------------------------------------------------------- the CLI
def test_tools_listing(capsys):
    assert main(["tools"]) == 0
    output = capsys.readouterr().out
    for name in TOOL_REGISTRY:
        assert name in output


def test_tools_listing_as_json(capsys):
    assert main(["tools", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {entry["name"] for entry in payload} == set(TOOL_REGISTRY)


def test_an_unknown_tool_for_schema_is_a_usage_error(capsys):
    assert main(["schema", "no_such_tool"]) == 2
    assert "unknown tool" in capsys.readouterr().err


def test_no_command_prints_help(capsys):
    assert main([]) == 2
    assert "usage:" in capsys.readouterr().out


def test_a_tool_failure_is_typed_json_and_a_nonzero_exit(tmp_path, capsys):
    workspace = tmp_path / "w"
    exit_code = main(
        [
            "--workspace",
            str(workspace),
            "score_complex_interface",
            "--set",
            f"structure={workspace / 'absent.cif'}",
        ]
    )
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == ErrorCode.NOT_FOUND.value
    assert payload["provenance"]["tool"] == "score_complex_interface"


def test_a_successful_call_prints_a_tool_result(tmp_path, capsys):
    out = tmp_path / "res" / "_pipeline" / "state"
    out.mkdir(parents=True)
    exit_code = main(
        [
            "--workspace",
            str(tmp_path / "res"),
            "--run-mode",
            "replay",
            "monitor_slurm_job",
            "--set",
            f"out_dir={tmp_path / 'res'}",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["provenance"]["run_mode"] == "replay"


def test_set_parses_json_values_and_falls_back_to_strings(tmp_path, capsys):
    workspace = tmp_path / "w"
    main(
        [
            "--workspace",
            str(workspace),
            "score_complex_interface",
            "--set",
            f"structure={workspace / 'absent.cif'}",
            "--set",
            "sasa_points=50",
            "--set",
            "predictor=af2",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False  # the file is absent; the parsing is what matters
    assert payload["error"]["code"] == ErrorCode.NOT_FOUND.value


def test_input_can_come_from_a_file(tmp_path, capsys):
    workspace = tmp_path / "w"
    document = tmp_path / "in.json"
    document.write_text(json.dumps({"structure": str(workspace / "absent.cif")}))
    assert (
        main(["--workspace", str(workspace), "score_complex_interface", "--input", f"@{document}"])
        == 1
    )
    assert json.loads(capsys.readouterr().out)["error"]["code"] == ErrorCode.NOT_FOUND.value


def test_malformed_input_json_is_a_usage_error(tmp_path, capsys):
    assert (
        main(
            ["--workspace", str(tmp_path / "w"), "score_complex_interface", "--input", "{not json"]
        )
        == 2
    )
    assert "error:" in capsys.readouterr().err


def test_invalid_input_is_a_typed_validation_failure(tmp_path, capsys):
    assert (
        main(["--workspace", str(tmp_path / "w"), "score_complex_interface", "--input", "{}"]) == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == ErrorCode.INVALID_INPUT.value
    assert payload["error"]["details"]["errors"]


def test_config_command_reports_the_resolved_settings(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COFOLD_CLUSTER_CONFIG", raising=False)
    assert main(["config"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scheduler"]["min_poll_interval_s"] == 60
    assert "gpu_tiers_error" in payload, "no site config, so tiers cannot be read"


def test_config_reads_gpu_tiers_from_the_site_ini(cluster_toml, tmp_path, capsys):
    assert main(["--cluster-config", str(cluster_toml), "config"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [tier["name"] for tier in payload["gpu_tiers"]] == [
        "small_slice",
        "standard",
        "oversize",
    ]


# ------------------------------------------------------------------- the MCP side
def test_mcp_call_returns_a_tool_result(context, tmp_path):
    text, is_error = call_tool(
        "score_complex_interface",
        {"structure": str(context.workspace.root / "absent.cif")},
        context,
    )
    payload = json.loads(text)
    assert is_error is True
    assert payload["ok"] is False
    assert payload["error"]["code"] == ErrorCode.NOT_FOUND.value


def test_mcp_reports_an_unknown_tool_as_content_not_an_exception(context):
    # A planner needs to read the error and choose something else, not see a
    # transport-level failure.
    text, is_error = call_tool("no_such_tool", {}, context)
    payload = json.loads(text)
    assert is_error is True
    assert payload["ok"] is False
    assert "unknown tool" in payload["error"]["message"]


def test_mcp_success_is_not_flagged_as_an_error(context, tmp_path):
    results = tmp_path / "res" / "_pipeline" / "state"
    results.mkdir(parents=True)
    local = ToolContext(
        workspace=Workspace(tmp_path / "res"), run_mode=RunMode.REPLAY, config=context.config
    )
    text, is_error = call_tool("monitor_slurm_job", {"out_dir": str(tmp_path / "res")}, local)
    assert is_error is False
    assert json.loads(text)["ok"] is True


def test_mcp_arguments_may_be_omitted(context):
    text, is_error = call_tool("score_complex_interface", None, context)
    assert is_error is True
    assert json.loads(text)["error"]["code"] == ErrorCode.INVALID_INPUT.value


def test_the_mcp_package_is_optional():
    # The descriptor and dispatch paths must work without the extra installed,
    # which is what makes them testable here at all.
    import importlib

    module = importlib.import_module("cofold_agent.mcp.server")
    assert module.build_tool_descriptors()


async def test_the_mcp_server_answers_a_real_protocol_session(context):
    # Regression test with a history: `build_server` was written against the
    # `mcp` 1.x decorator API and every other test here exercised only the
    # descriptor and dispatch helpers, so the suite stayed green while the
    # server itself could not be constructed at all. This drives a genuine
    # initialize / tools/list / tools/call exchange over in-memory streams, so
    # the handler wiring is covered, not just the pieces around it.
    memory = pytest.importorskip("mcp.shared.memory")
    anyio = pytest.importorskip("anyio")
    from functools import partial

    from mcp import ClientSession

    from cofold_agent.mcp.server import build_server

    server = build_server(context)
    expected = {spec.name for spec in TOOL_REGISTRY.values()}

    async with memory.create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(
                partial(
                    server.run,
                    server_read,
                    server_write,
                    server.create_initialization_options(),
                    raise_exceptions=True,
                )
            )
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()

                listed = await session.list_tools()
                assert {tool.name for tool in listed.tools} == expected
                for tool in listed.tools:
                    # by_alias keeps this readable across mcp 1.x/2.x, which
                    # differ on whether the field is inputSchema or input_schema.
                    schema = tool.model_dump(by_alias=True)["inputSchema"]
                    assert schema["type"] == "object"
                    assert tool.description

                # A typed failure must arrive as readable content, not as a
                # transport error: a planner has to be able to act on it.
                called = await session.call_tool(
                    "score_complex_interface",
                    {"structure": str(context.workspace.root / "absent.cif")},
                )
                payload = json.loads(called.content[0].text)
                assert called.model_dump(by_alias=True)["isError"] is True
                assert payload["error"]["code"] == ErrorCode.NOT_FOUND.value
            tasks.cancel_scope.cancel()


def test_a_path_outside_the_workspace_is_refused_by_the_cli(tmp_path, capsys):
    # The sandbox applies to the CLI exactly as it does to the Python API:
    # naming a file outside the workspace is refused before anything reads it.
    assert (
        main(
            [
                "--workspace",
                str(tmp_path / "w"),
                "score_complex_interface",
                "--set",
                "structure=/etc/passwd",
            ]
        )
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == ErrorCode.PATH_ESCAPE.value
