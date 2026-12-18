"""cofold-agent — evaluation-driven multi-agent co-folding.

A deterministic, schema-validated tool layer over AlphaFold 3 (through the
``alphafold3-from-fasta`` pipeline) and OrthoPairMSA, a typed state machine that
drives it, and an ablation harness that measures whether the agent layer helps.

Nothing site-specific lives in this package; see :mod:`cofold_agent.config`.
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

from .errors import CofoldError, ErrorCode
from .runmode import RunMode
from .types import ChainKind, ChainSpec, Provenance, TargetSpec, ToolResult, TypedError

__all__ = [
    "__version__",
    "ChainKind",
    "ChainSpec",
    "CofoldError",
    "ErrorCode",
    "Provenance",
    "RunMode",
    "TargetSpec",
    "ToolResult",
    "TypedError",
]
