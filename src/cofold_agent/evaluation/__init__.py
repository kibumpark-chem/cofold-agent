"""The evaluation harness: manifest, five conditions, metrics, report.

The Python lives here rather than in a top-level ``eval/`` package because
``eval`` is a builtin's name and awkward to ship as an importable module. The
data it reads — the manifest, replay fixtures, fetched references — stays under
``eval/``, which is what the CLI points at.
"""

from __future__ import annotations

from .conditions import ALL_CONDITIONS, Condition, ConditionName, ConditionRequest, build
from .harness import HarnessResult, HarnessSettings, RunRecord, run_harness
from .manifest import Manifest, ManifestTarget, TargetClass, load_manifest
from .metrics import Observation, ReliabilityMetrics, auroc, compare_scorers, fpr_at_tpr
from .replay import CassetteStore
from .report import REPLAY_STAMP, SYNTHETIC_STAMP, to_csv, to_markdown, write_report

__all__ = [
    "ALL_CONDITIONS",
    "REPLAY_STAMP",
    "SYNTHETIC_STAMP",
    "CassetteStore",
    "Condition",
    "ConditionName",
    "ConditionRequest",
    "HarnessResult",
    "HarnessSettings",
    "Manifest",
    "ManifestTarget",
    "Observation",
    "ReliabilityMetrics",
    "RunRecord",
    "TargetClass",
    "auroc",
    "build",
    "compare_scorers",
    "fpr_at_tpr",
    "load_manifest",
    "run_harness",
    "to_csv",
    "to_markdown",
    "write_report",
]
