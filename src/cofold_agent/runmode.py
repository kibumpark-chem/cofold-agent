"""Run modes.

Every tool is handed a ``RunMode``. It decides whether the tool may touch the
cluster, the network or the filesystem outside the workspace:

``LIVE``
    Do the real thing: submit jobs, run subprocesses, fetch from the network.
``DRY_RUN``
    Build and validate every artifact, report the plan, submit nothing. This is
    what ``af3 check`` maps to.
``RECORD``
    Behave like ``LIVE`` but also write each call's inputs and outputs to a
    cassette, so the call can be replayed later.
``REPLAY``
    Serve every call from a recorded cassette. No cluster, no network, no
    subprocesses. The test suite and the offline eval conditions run here.

The mode is passed explicitly rather than read from a global, so two runs in one
process cannot interfere. :func:`default_run_mode` exists only to let the CLI
pick a default from the environment.
"""

from __future__ import annotations

import os
from enum import Enum

ENV_VAR = "COFOLD_RUN_MODE"


class RunMode(str, Enum):
    LIVE = "live"
    DRY_RUN = "dry_run"
    RECORD = "record"
    REPLAY = "replay"

    @property
    def may_submit(self) -> bool:
        """True if this mode may submit scheduler jobs or run external tools."""
        return self in (RunMode.LIVE, RunMode.RECORD)

    @property
    def may_use_network(self) -> bool:
        """True if this mode may make network requests."""
        return self in (RunMode.LIVE, RunMode.RECORD)

    @property
    def is_offline(self) -> bool:
        """True if this mode must work with no cluster and no network."""
        return self in (RunMode.DRY_RUN, RunMode.REPLAY)


def default_run_mode() -> RunMode:
    """Run mode from ``$COFOLD_RUN_MODE``, defaulting to ``DRY_RUN``.

    The default is deliberately the safe one: an unconfigured invocation plans
    but does not spend GPU time.
    """
    raw = os.environ.get(ENV_VAR)
    if not raw:
        return RunMode.DRY_RUN
    try:
        return RunMode(raw.strip().lower())
    except ValueError:
        valid = ", ".join(m.value for m in RunMode)
        raise ValueError(f"{ENV_VAR}={raw!r} is not a run mode; choose one of: {valid}") from None
