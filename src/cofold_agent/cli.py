"""``cofold`` — the command line, generated from the tool registry.

Every tool is exposed by the same mechanism that exposes it to Python and to
MCP: its name, its Pydantic input model and its output model. Nothing here
restates a tool's arguments, so a tool cannot drift out of sync with its own
command.

Output is the serialised :class:`~cofold_agent.types.ToolResult` — the same
object the Python API returns — so a failure is a typed error in the JSON
rather than a traceback on stderr, and the exit code says which it was.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .config import ENV_VAR, load_cluster_config
from .errors import CofoldError
from .runmode import RunMode, default_run_mode
from .tools import TOOL_REGISTRY, ToolContext, run_tool

EXIT_OK = 0
EXIT_TOOL_FAILED = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cofold",
        description=(
            "Diagnose, run, steer and verify protein complex structure predictions. "
            "Every subcommand takes its arguments as JSON validated against the tool's "
            "own schema."
        ),
    )
    parser.add_argument("--version", action="version", version=f"cofold-agent {__version__}")
    parser.add_argument(
        "--cluster-config",
        metavar="PATH",
        help=f"site configuration (default: ${ENV_VAR}, ./cofold.cluster.toml, "
        f"~/.config/cofold-agent/cluster.toml)",
    )
    parser.add_argument(
        "--workspace",
        metavar="DIR",
        help="override the workspace from the cluster config",
    )
    parser.add_argument(
        "--run-mode",
        choices=[mode.value for mode in RunMode],
        help="default: $COFOLD_RUN_MODE, else dry_run",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    listing = sub.add_parser("tools", help="list the registered tools")
    listing.add_argument("--json", action="store_true", help="machine-readable output")

    schema = sub.add_parser("schema", help="print a tool's input and output JSON schema")
    schema.add_argument("tool", help="tool name")

    describe = sub.add_parser("config", help="show the resolved cluster configuration")
    describe.add_argument("--json", action="store_true")

    evaluation = sub.add_parser("eval", help="the evaluation harness")
    eval_sub = evaluation.add_subparsers(dest="eval_command", metavar="SUBCOMMAND")
    targets = eval_sub.add_parser("targets", help="list the manifest targets")
    targets.add_argument("--manifest", metavar="PATH")
    fetch = eval_sub.add_parser("fetch", help="download sequences and reference structures")
    fetch.add_argument("--manifest", metavar="PATH")
    fetch.add_argument("--references", metavar="DIR")
    fetch.add_argument("--sequences", metavar="DIR", help="default eval/sequences")
    fetch.add_argument("--force", action="store_true")
    run = eval_sub.add_parser("run", help="run conditions over the manifest")
    run.add_argument("--manifest", metavar="PATH")
    run.add_argument(
        "--mode",
        choices=["live", "replay"],
        default="replay",
        help="replay serves recorded outcomes; its report is stamped as not a benchmark",
    )
    run.add_argument("--fixtures", metavar="DIR", help="cassette directory for replay")
    run.add_argument("--references", metavar="DIR")
    run.add_argument(
        "--sequences",
        metavar="DIR",
        help="where `cofold eval fetch` put the FASTA files (default eval/sequences)",
    )
    run.add_argument("--out", metavar="DIR", default="eval_report")
    run.add_argument("--condition", action="append", default=[])
    run.add_argument("--target", action="append", default=[])
    run.add_argument("--provider", help="required for the agent conditions")
    run.add_argument("--model")
    run.add_argument(
        "--gpu-tier",
        metavar="NAME",
        help="force every submission onto one tier from the cluster config "
        "(default: the pipeline picks the smallest that fits, which on some "
        "sites is a test partition)",
    )
    run.add_argument(
        "--no-inspect",
        action="store_true",
        help="skip inspect_target_and_msa; the agent conditions plan without diagnostics",
    )
    budget_group = run.add_argument_group(
        "budget",
        "Per-run caps. Every condition gets the same ones. Defaults are the "
        "library defaults, which are deliberately generous; a benchmark sweep "
        "should set them down.",
    )
    budget_group.add_argument("--max-iterations", type=int, default=4)
    budget_group.add_argument("--max-gpu-hours", type=float, metavar="HOURS")
    budget_group.add_argument("--max-llm-tokens", type=int, metavar="N")
    budget_group.add_argument("--max-wall-clock-s", type=float, metavar="SECONDS")
    budget_group.add_argument("--max-variants-per-step", type=int, metavar="N")

    for name, spec in sorted(TOOL_REGISTRY.items()):
        tool = sub.add_parser(name, help=spec.summary, description=spec.summary)
        tool.add_argument(
            "--input",
            metavar="JSON",
            help="tool input as a JSON object, or @path to read it from a file, or - to read stdin",
        )
        tool.add_argument(
            "--set",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="set one field; VALUE is parsed as JSON when possible. Repeatable.",
        )
        tool.add_argument("--compact", action="store_true", help="single-line JSON output")

    return parser


def _load_input(raw: str | None) -> dict[str, Any]:
    if raw is None:
        return {}
    if raw == "-":
        text = sys.stdin.read()
    elif raw.startswith("@"):
        text = Path(raw[1:]).expanduser().read_text()
    else:
        text = raw
    text = text.strip()
    if not text:
        return {}
    document = json.loads(text)
    if not isinstance(document, dict):
        raise ValueError("tool input must be a JSON object")
    return document


def _apply_overrides(payload: dict[str, Any], assignments: list[str]) -> dict[str, Any]:
    """Apply ``--set key=value``, with dotted keys for nested fields."""
    for assignment in assignments:
        if "=" not in assignment:
            raise ValueError(f"--set expects KEY=VALUE, got {assignment!r}")
        key, raw_value = assignment.split("=", 1)
        try:
            value: Any = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        target = payload
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return payload


FALLBACK_WORKSPACE = Path(".cofold_workspace")
"""Used when nothing is configured, so offline work needs no cluster config.

A replay run or a dry run touches no cluster; refusing to start one because
`paths.workspace` is unset would make the repo unverifiable on a laptop. A run
that actually submits still needs a real workspace, and says so when it reaches
the tool that needs it."""


def _context(
    args: argparse.Namespace,
    *,
    run_mode: RunMode | None = None,
    extra_read_roots: Sequence[Path] = (),
) -> ToolContext:
    from .paths import Workspace

    config = load_cluster_config(args.cluster_config, allow_missing=True)
    roots = [
        path
        for path in (
            config.paths.af3_repo,
            config.paths.orthopair_repo,
            config.paths.default_msa_cache,
            *extra_read_roots,
        )
        if path is not None
    ]
    chosen = args.workspace or config.paths.workspace or FALLBACK_WORKSPACE
    workspace = Workspace(chosen, roots)
    workspace.root.mkdir(parents=True, exist_ok=True)
    mode = RunMode(args.run_mode) if args.run_mode else (run_mode or default_run_mode())
    return ToolContext(workspace=workspace, run_mode=mode, config=config)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return EXIT_USAGE

    if args.command == "tools":
        if args.json:
            print(json.dumps([spec.describe() for spec in TOOL_REGISTRY.values()], indent=2))
        else:
            width = max(len(name) for name in TOOL_REGISTRY)
            for name, spec in sorted(TOOL_REGISTRY.items()):
                print(f"{name:<{width}}  {spec.summary}")
        return EXIT_OK

    if args.command == "schema":
        spec = TOOL_REGISTRY.get(args.tool)
        if spec is None:
            print(
                f"unknown tool {args.tool!r}; registered: {', '.join(sorted(TOOL_REGISTRY))}",
                file=sys.stderr,
            )
            return EXIT_USAGE
        print(json.dumps(spec.describe(), indent=2))
        return EXIT_OK

    if args.command == "config":
        try:
            config = load_cluster_config(args.cluster_config, allow_missing=True)
        except CofoldError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        payload = config.model_dump(mode="json")
        try:
            payload["gpu_tiers"] = [tier.model_dump(mode="json") for tier in config.gpu_tiers()]
        except CofoldError as exc:
            payload["gpu_tiers_error"] = str(exc)
        print(json.dumps(payload, indent=2))
        return EXIT_OK

    if args.command == "eval":
        return _evaluation(args)

    try:
        payload = _apply_overrides(_load_input(args.input), args.set)
        context = _context(args)
    except (CofoldError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    result = run_tool(args.command, payload, context)
    indent = None if args.compact else 2
    print(result.model_dump_json(indent=indent))
    return EXIT_OK if result.ok else EXIT_TOOL_FAILED


def _evaluation(args: argparse.Namespace) -> int:
    """The `cofold eval` subcommands."""
    import asyncio

    from .evaluation import load_manifest, run_harness, write_report
    from .evaluation.conditions import ALL_CONDITIONS, ConditionName
    from .evaluation.harness import HarnessSettings
    from .evaluation.manifest import DEFAULT_FIXTURES, DEFAULT_REFERENCES

    command = getattr(args, "eval_command", None)
    if not command:
        print("choose a subcommand: targets, fetch, run", file=sys.stderr)
        return EXIT_USAGE

    try:
        manifest = load_manifest(getattr(args, "manifest", None))
    except CofoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if command == "targets":
        for target in manifest.targets:
            marker = "interacts" if target.expected_interaction else "DECOY"
            reference = target.reference_pdb or "-"
            print(f"{target.id:<26} {target.target_class.value:<22} {marker:<10} ref={reference}")
        return EXIT_OK

    if command == "fetch":
        from .evaluation.fetch import fetch_all

        references = Path(args.references) if args.references else DEFAULT_REFERENCES
        report = fetch_all(
            manifest,
            references_dir=references,
            sequences_dir=Path(args.sequences) if args.sequences else None,
            force=args.force,
        )
        print(report.summary())
        for name, reason in sorted(report.failures.items()):
            print(f"  FAILED {name}: {reason}", file=sys.stderr)
        return EXIT_OK if report.ok else EXIT_TOOL_FAILED

    # command == "run"
    from .evaluation.fetch import load_sequences

    mode = RunMode(args.mode)
    # A live sweep gets no cassette directory at all, so there is nothing for
    # it to fall back to. --fixtures alongside --mode live is a contradiction,
    # not a preference, and saying so beats quietly honouring one of them.
    if mode.may_submit and args.fixtures:
        print(
            "error: --fixtures is for replay; --mode live submits real jobs and "
            "never serves recorded outcomes",
            file=sys.stderr,
        )
        return EXIT_USAGE
    fixtures = None if mode.may_submit else (Path(args.fixtures or DEFAULT_FIXTURES))
    references = Path(args.references) if args.references else DEFAULT_REFERENCES
    conditions = (
        tuple(ConditionName(c) for c in args.condition) if args.condition else ALL_CONDITIONS
    )

    client = None
    if any(c.uses_llm for c in conditions):
        if not args.provider:
            print(
                "error: the agent conditions need --provider (no default, so a run "
                "cannot silently bill a backend nobody chose)",
                file=sys.stderr,
            )
            return EXIT_USAGE
        from .llm import build_client

        client = build_client(args.provider, args.model)

    # Pre-flight: the agent conditions build a TargetSpec, which needs the
    # sequences. Saying so here beats one opaque error per run buried in a CSV.
    sequences = Path(args.sequences) if args.sequences else None
    resolved = load_sequences(manifest, sequences)
    wanted = [t for t in resolved.targets if not args.target or t.id in set(args.target)]
    missing = [target.id for target in wanted if any(not chain.sequence for chain in target.chains)]
    if missing and any(c.uses_llm for c in conditions):
        print(
            f"error: {len(missing)} target(s) have no sequence yet, and the agent "
            f"conditions need one to build an input: {', '.join(missing[:5])}"
            + (" ..." if len(missing) > 5 else "")
            + "\nRun `cofold eval fetch` first, or pass only the non-agent conditions "
            "(--condition default_af3 --condition heuristic).",
            file=sys.stderr,
        )
        return EXIT_USAGE
    if args.provider == "mock":
        print(
            "note: --provider mock exercises the plumbing only; the agent conditions "
            "need scripted replies to do anything meaningful.",
            file=sys.stderr,
        )

    from .agents.budget import Budget

    # Only the caps that were named are overridden, so an unset flag keeps the
    # library default rather than silently becoming zero or unlimited.
    caps = {
        "max_iterations": args.max_iterations,
        "max_gpu_hours": args.max_gpu_hours,
        "max_llm_tokens": args.max_llm_tokens,
        "max_wall_clock_s": args.max_wall_clock_s,
        "max_variants_per_step": args.max_variants_per_step,
    }
    settings = HarnessSettings(
        mode=mode,
        conditions=conditions,
        budget=Budget(**{k: v for k, v in caps.items() if v is not None}),
        target_ids=tuple(args.target),
        cassette_dir=fixtures,
        references_dir=references,
        gpu_tier=args.gpu_tier,
        inspect_targets=not args.no_inspect,
    )
    # `--mode live` is a statement that this sweep submits jobs, so it decides
    # the tool-layer run mode too. Leaving that to the separate --run-mode flag
    # (which defaults to the safe dry_run) meant a live sweep wrote every AF3
    # input and then refused to submit it, once per target.
    if mode.may_submit and args.run_mode and not RunMode(args.run_mode).may_submit:
        print(
            f"error: --mode live submits jobs, but --run-mode {args.run_mode} may not. "
            f"Drop --run-mode, or use --mode replay to rehearse without submitting.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    try:
        # Reference structures live in the repo, outside the workspace. Without
        # this they are refused as a path escape and the *whole* score is lost,
        # not just DockQ -- every target that has a reference scores nothing.
        context = _context(
            args,
            run_mode=RunMode.LIVE if mode.may_submit else None,
            extra_read_roots=(references,),
        )
    except CofoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    # A mistyped tier should fail here, not once per submission hours into a sweep.
    if args.gpu_tier:
        try:
            known = [tier.name for tier in context.config.gpu_tiers()]
        except CofoldError as exc:
            print(f"error: --gpu-tier needs a readable cluster config: {exc}", file=sys.stderr)
            return EXIT_USAGE
        if args.gpu_tier not in known:
            print(
                f"error: unknown --gpu-tier {args.gpu_tier!r}; this cluster config "
                f"defines {', '.join(known)}",
                file=sys.stderr,
            )
            return EXIT_USAGE

    result = asyncio.run(
        run_harness(
            settings=settings,
            context=context,
            manifest=load_sequences(manifest, sequences),
            client=client,
        )
    )
    paths = write_report(result, args.out)
    print(f"{len(result.records)} runs -> {paths['markdown']} and {paths['csv']}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
