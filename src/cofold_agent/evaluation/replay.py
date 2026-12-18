"""Recorded tool outcomes, so a condition can be re-run without a cluster.

A cassette is one JSON file per (target, condition, step), keyed by a hash of
the request. ``RECORD`` writes them from a live run; ``REPLAY`` serves them
back. That is what lets all five conditions be compared on identical inputs
without spending GPU-hours per comparison.

Every file carries ``"synthetic": true`` when it was hand-written rather than
recorded from a real run. The report refuses to present synthetic replay as a
benchmark, and the marker is how it tells.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..errors import NotFoundError
from ..types import canonical_hash

CASSETTE_SUFFIX = ".json"
SYNTHETIC_KEY = "synthetic"


class CassetteStore:
    """Reads and writes recorded tool outcomes."""

    def __init__(self, directory: str | Path, *, synthetic: bool = False) -> None:
        self.directory = Path(directory)
        self.synthetic = synthetic

    def key(self, target: str, condition: str, step: str, payload: Any = None) -> str:
        return f"{target}__{condition}__{step}__{canonical_hash(payload or {}, length=8)}"

    def path(self, target: str, condition: str, step: str, payload: Any = None) -> Path:
        return self.directory / f"{self.key(target, condition, step, payload)}{CASSETTE_SUFFIX}"

    def has(self, target: str, condition: str, step: str, payload: Any = None) -> bool:
        return self.path(target, condition, step, payload).is_file()

    def read(self, target: str, condition: str, step: str, payload: Any = None) -> dict:
        path = self.path(target, condition, step, payload)
        if not path.is_file():
            raise NotFoundError(
                f"no recorded outcome for {target}/{condition}/{step}. Record one with "
                f"`--mode record` against a live cluster, or add a fixture.",
                path=str(path),
            )
        return json.loads(path.read_text())

    def write(
        self, target: str, condition: str, step: str, data: dict, payload: Any = None
    ) -> Path:
        path = self.path(target, condition, step, payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {**data, SYNTHETIC_KEY: self.synthetic}
        path.write_text(json.dumps(document, indent=1, default=str))
        return path

    def any_synthetic(self) -> bool:
        """True if any cassette here was hand-written rather than recorded."""
        for path in sorted(self.directory.glob(f"*{CASSETTE_SUFFIX}")):
            try:
                if json.loads(path.read_text()).get(SYNTHETIC_KEY):
                    return True
            except (OSError, ValueError):
                continue
        return False

    def count(self) -> int:
        return len(list(self.directory.glob(f"*{CASSETTE_SUFFIX}")))
