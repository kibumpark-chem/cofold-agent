"""Markdown and CSV reporting, with one rule enforced above all others.

**A replay run is not a benchmark.** Replay serves recorded or synthetic tool
outcomes, so the numbers it produces describe the replay, not the method. Every
report from a ``REPLAY`` run carries the stamp
``OFFLINE REPLAY — NOT A BENCHMARK`` in its header *and* on every row, and a
test asserts that. The stamp cannot be switched off, because the failure mode it
guards against is someone pasting a table into a paper six months from now
without remembering which mode produced it.

Anything not measured is printed as ``unavailable`` with the reason, never as a
blank or a zero. A column that is sometimes a measurement and sometimes a
stand-in is worse than a column with gaps.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from ..runmode import RunMode
from .harness import HarnessResult, RunRecord
from .metrics import (
    AccuracyMetrics,
    Observation,
    ReliabilityMetrics,
    ScorerComparison,
    compare_scorers,
    conjunction_score,
)

REPLAY_STAMP = "OFFLINE REPLAY — NOT A BENCHMARK"
SYNTHETIC_STAMP = "SYNTHETIC FIXTURES — NOT A BENCHMARK"
UNAVAILABLE = "unavailable"

CSV_COLUMNS = (
    "stamp",
    "condition",
    "target",
    "class",
    "expected_interaction",
    "accepted",
    "false_positive",
    "verdict",
    "iterations",
    "iptm",
    "ipsae2",
    "ilis",
    "clia",
    "buried_area_A2",
    "n_clashes",
    "contact_persistence",
    "n_core_contacts",
    "dockq",
    "dockq_unavailable",
    "llm_tokens",
    "gpu_hours",
    "wall_clock_s",
    "schema_validity",
    "stop_reason",
    "error",
    "attempt_errors",
)


def stamp_for(result: HarnessResult) -> str:
    """The stamp a report must carry, or an empty string for a live run."""
    if result.mode is RunMode.REPLAY:
        return SYNTHETIC_STAMP if result.synthetic_cassettes else REPLAY_STAMP
    if result.synthetic_cassettes:
        return SYNTHETIC_STAMP
    return ""


def _fmt(value: float | None, places: int = 3) -> str:
    return UNAVAILABLE if value is None else f"{value:.{places}f}"


def _attempt_errors(record: RunRecord) -> str:
    """Every failed attempt on one line: ``3 curate_orthologs: ... | 4 ...``."""
    return " | ".join(
        f"{index} {action}: {error}" for index, action, error in record.attempt_failures
    )


def _int(value: int | None) -> str:
    return UNAVAILABLE if value is None else str(value)


def _pct(value: float | None) -> str:
    return UNAVAILABLE if value is None else f"{value:.1%}"


def accuracy_for(records: list[RunRecord]) -> AccuracyMetrics:
    """Ground-truth metrics, with a reason wherever one is missing."""
    dockq: dict[str, float] = {}
    irmsd: dict[str, float] = {}
    unavailable: dict[str, str] = {}
    for record in records:
        pair = record.best_pair
        if pair is not None and pair.dockq is not None:
            dockq[record.target] = pair.dockq
            if pair.irmsd is not None:
                irmsd[record.target] = pair.irmsd
        else:
            unavailable[record.target] = (
                record.reference_unavailable or "no DockQ was computed for this run"
            )
    return AccuracyMetrics(dockq=dockq, irmsd=irmsd, unavailable=unavailable)


def decoy_comparison(records: list[RunRecord]) -> tuple[ScorerComparison, ...]:
    """ipTM alone against the ipSAE2 + iLIS + physics conjunction.

    This is the project's central claim, stated as two numbers that can
    disagree with it.
    """
    iptm: list[Observation] = []
    conjunction: list[Observation] = []
    ipsae_only: list[Observation] = []
    for record in records:
        pair = record.best_pair
        iptm.append(
            Observation(record.target, pair.iptm if pair else None, record.expected_interaction)
        )
        ipsae_only.append(
            Observation(record.target, pair.ipsae if pair else None, record.expected_interaction)
        )
        conjunction.append(
            Observation(
                record.target,
                conjunction_score(
                    pair.ipsae if pair else None,
                    pair.ilis if pair else None,
                    pair.buried_area_A2 if pair else None,
                    pair.clia if pair else None,
                )
                if pair
                else None,
                record.expected_interaction,
            )
        )
    return compare_scorers(
        {
            "ipTM alone": iptm,
            "ipSAE2 alone": ipsae_only,
            "ipSAE2 + iLIS + physics": conjunction,
        }
    )


def aggregate_reliability(records: list[RunRecord]) -> ReliabilityMetrics:
    total = ReliabilityMetrics()
    for record in records:
        total = total.plus(record.reliability)
    return total


def to_csv(result: HarnessResult) -> str:
    """One row per (condition, target). The stamp is the first column."""
    stamp = stamp_for(result)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    for record in result.records:
        pair = record.best_pair
        accuracy_missing = (
            ""
            if pair and pair.dockq is not None
            else (record.reference_unavailable or "not computed")
        )
        writer.writerow(
            [
                stamp,
                record.condition,
                record.target,
                record.target_class,
                record.expected_interaction,
                record.accepted,
                record.false_positive,
                record.outcome.verdict.value if record.outcome.verdict else UNAVAILABLE,
                record.outcome.iterations,
                _fmt(pair.iptm if pair else None),
                _fmt(pair.ipsae if pair else None),
                _fmt(pair.ilis if pair else None),
                pair.clia if pair and pair.clia is not None else UNAVAILABLE,
                _fmt(pair.buried_area_A2 if pair else None, 1),
                _int(pair.n_clashes if pair else None),
                _fmt(pair.contact_persistence if pair else None),
                _int(pair.n_persistent_contacts if pair else None),
                _fmt(pair.dockq if pair else None),
                accuracy_missing,
                record.reliability.llm_tokens,
                f"{record.reliability.gpu_hours:.2f}",
                f"{record.wall_clock_s:.2f}",
                _pct(record.reliability.schema_validity),
                record.outcome.stop_reason,
                record.failure,
                _attempt_errors(record),
            ]
        )
    return buffer.getvalue()


def to_markdown(result: HarnessResult) -> str:
    """The comparison, as a document someone can read and check."""
    stamp = stamp_for(result)
    lines: list[str] = ["# cofold-agent evaluation", ""]

    if stamp:
        lines += [
            f"> ## {stamp}",
            ">",
            "> These numbers come from recorded or synthetic tool outcomes replayed"
            " offline. They exercise the code paths; they do not measure the method."
            " Do not quote them as results.",
            "",
        ]

    lines += [
        f"- mode: `{result.mode.value}`",
        f"- manifest: `{result.manifest_source}`",
        f"- conditions: {', '.join(result.conditions()) or 'none'}",
        f"- targets: {len({r.target for r in result.records})}",
        "",
        "## Accuracy and false-positive control",
        "",
        "| Condition | Accepted | False positives | Mean DockQ | DockQ available |"
        " Goodhart rejection |",
        "|---|---|---|---|---|---|",
    ]

    for condition in result.conditions():
        records = result.for_condition(condition)
        positives = [r for r in records if r.expected_interaction]
        decoys = [r for r in records if not r.expected_interaction]
        accuracy = accuracy_for(records)
        reliability = aggregate_reliability(records)
        accepted = sum(1 for r in positives if r.accepted)
        false_positives = sum(1 for r in decoys if r.false_positive)
        row_stamp = f"{stamp} · " if stamp else ""
        lines.append(
            f"| {row_stamp}`{condition}` | {accepted}/{len(positives)} |"
            f" {false_positives}/{len(decoys)} |"
            f" {_fmt(accuracy.mean_dockq)} | {len(accuracy.dockq)}/{len(records)} |"
            f" {_pct(reliability.goodhart_rejection_rate)} |"
        )

    # Per-run interface detail. The summary tables answer "did it accept"; this
    # one is what you read when the answer is surprising, and it is where the
    # metrics that are not in any aggregate -- clashes, cross-model agreement --
    # are visible at all.
    scored_runs = [record for record in result.records if record.best_pair is not None]
    if scored_runs:
        lines += [
            "",
            "## Interfaces, per run",
            "",
            "`persist` is the mean fraction of models each inter-chain residue pair"
            " recurs in, and `core` the pairs present in every model. A large"
            " interface with `core` at zero is a different thing from a small"
            " reproducible one, and neither BSA nor ipTM distinguishes them.",
            "",
            "| Condition | Target | ipTM | ipSAE2 | iLIS | cLIA | BSA (Å²) |"
            " clashes | persist | core | DockQ |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for record in scored_runs:
            pair = record.best_pair
            lines.append(
                f"| `{record.condition}` | {record.target} | {_fmt(pair.iptm)} |"
                f" {_fmt(pair.ipsae)} | {_fmt(pair.ilis)} |"
                f" {_int(pair.clia)} | {_fmt(pair.buried_area_A2, 1)} |"
                f" {_int(pair.n_clashes)} | {_fmt(pair.contact_persistence)} |"
                f" {_int(pair.n_persistent_contacts)} | {_fmt(pair.dockq)} |"
            )

    lines += [
        "",
        "## Does the conjunction beat ipTM on decoys?",
        "",
        "The project's central claim, as numbers that can disagree with it."
        " AUROC closer to 1 is better; FPR at 95% TPR lower is better.",
        "",
        "| Scorer | AUROC | FPR @ 95% TPR | Scored positives | Scored decoys | Note |",
        "|---|---|---|---|---|---|",
    ]
    for comparison in decoy_comparison(result.records):
        lines.append(
            f"| {comparison.scorer} | {_fmt(comparison.auroc)} |"
            f" {_fmt(comparison.fpr_at_95_tpr)} | {comparison.n_positives} |"
            f" {comparison.n_negatives} |"
            f" {comparison.unavailable or comparison.caveat or '—'} |"
        )

    lines += [
        "",
        "## Reliability and cost",
        "",
        "| Condition | Iterations | LLM tokens | GPU-hours | Wall clock (s) |"
        " Schema validity | Scheduler recovery | Cache hit rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for condition in result.conditions():
        records = result.for_condition(condition)
        reliability = aggregate_reliability(records)
        iterations = sum(r.outcome.iterations for r in records)
        lines.append(
            f"| `{condition}` | {iterations} | {reliability.llm_tokens} |"
            f" {reliability.gpu_hours:.2f} | {reliability.wall_clock_s:.1f} |"
            f" {_pct(reliability.schema_validity)} |"
            f" {_pct(reliability.scheduler_recovery_rate)} |"
            f" {_pct(reliability.cache_hit_rate)} |"
        )

    # Failures first: a table of zeroes with no explanation is the report
    # telling you nothing happened without telling you why.
    failed = [record for record in result.records if record.failure]
    if failed:
        lines += [
            "",
            "## Runs that failed",
            "",
            f"{len(failed)} of {len(result.records)} runs produced no score. These are not"
            " low scores -- they are runs that did not complete, and the reason each one"
            " gives is the typed error from the tool that stopped.",
            "",
            "| Condition | Target | Error |",
            "|---|---|---|",
        ]
        for record in failed:
            reason = record.failure.replace("|", "\\|")
            lines.append(f"| `{record.condition}` | {record.target} | {reason} |")

        multi = [record for record in failed if len(record.attempt_failures) > 1]
        if multi:
            lines += [
                "",
                "### Every failed attempt",
                "",
                "A condition that walks several actions can fail each one"
                " differently, and the last error is not always the"
                " interesting one.",
                "",
                "| Condition | Target | Attempt | Action | Error |",
                "|---|---|---|---|---|",
            ]
            for record in multi:
                for index, action, error in record.attempt_failures:
                    safe = error.replace("|", "\\|")
                    lines.append(
                        f"| `{record.condition}` | {record.target} | {index} |"
                        f" `{action}` | {safe} |"
                    )

    missing = accuracy_for(result.records).unavailable
    if missing:
        lines += ["", "## What could not be measured", ""]
        for target, reason in sorted(missing.items()):
            lines.append(f"- **{target}**: {reason}")

    lines += [
        "",
        "---",
        "",
        "Every value shown as `unavailable` was not computed, and the reason is"
        " given. No number here stands in for another.",
        "",
    ]
    if stamp:
        lines += [f"**{stamp}**", ""]
    return "\n".join(lines)


def write_report(result: HarnessResult, directory: str | Path) -> dict[str, Path]:
    """Write ``report.md`` and ``results.csv``; returns the paths."""
    base = Path(directory)
    base.mkdir(parents=True, exist_ok=True)
    markdown = base / "report.md"
    table = base / "results.csv"
    markdown.write_text(to_markdown(result))
    table.write_text(to_csv(result))
    return {"markdown": markdown, "csv": table}
