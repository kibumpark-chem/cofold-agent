"""Workspace-rooted path validation.

An LLM chooses *what* to run but never *where*. Every path that reaches a tool
goes through :class:`Workspace`, which resolves it (following symlinks) and
refuses anything landing outside the directories the run is allowed to touch:

* **the workspace** — the one writable root, from the cluster config;
* **read roots** — directories that may be read but never written: the
  ``af3fasta`` and ``OrthoPairMSA`` checkouts, an existing results folder, a
  shared monomer MSA cache.

Resolution follows symlinks on purpose. A symlink inside the workspace pointing
at ``/etc`` is an escape, and resolving it is also what the container runtime
needs: it refuses to bind a directory reached through a symlink that leaves the
mount, so downstream job scripts must be handed real paths anyway.

Paths that do not exist yet are allowed — tools must be able to name their
outputs — but the existing part of the chain is still resolved, so a dangling
name under a symlinked parent cannot smuggle a write outside the root.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from .errors import InvalidInputError, NotFoundError, PathEscapeError


def real(path: str | os.PathLike[str]) -> Path:
    """Absolute path with ``~`` expanded and every existing symlink resolved.

    Non-existent trailing components are kept as given (``strict=False``).
    """
    return Path(os.path.expanduser(os.fspath(path))).resolve()


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


class Workspace:
    """The set of directories a run may touch.

    Args:
        root: The single writable root. Created on demand by :meth:`ensure_dir`.
        read_roots: Directories that may be read but not written.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        read_roots: Iterable[str | os.PathLike[str]] = (),
    ) -> None:
        self.root = real(root)
        seen: dict[Path, None] = {}
        for r in read_roots:
            seen[real(r)] = None
        self.read_roots: tuple[Path, ...] = tuple(seen)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Workspace(root={str(self.root)!r}, read_roots={len(self.read_roots)})"

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _check_syntax(candidate: str | os.PathLike[str]) -> str:
        text = os.fspath(candidate)
        if not isinstance(text, str):  # pragma: no cover - os.fspath contract
            raise InvalidInputError("path must be a string or PathLike")
        if not text.strip():
            raise InvalidInputError("path is empty")
        if "\x00" in text:
            raise InvalidInputError("path contains a NUL byte")
        return text

    def _resolve(
        self,
        candidate: str | os.PathLike[str],
        allowed: Sequence[Path],
        *,
        must_exist: bool,
        what: str,
    ) -> Path:
        text = self._check_syntax(candidate)
        # A relative path is relative to the workspace, never to the process's
        # current directory, which a tool has no business depending on.
        base = Path(text)
        resolved = real(base if base.is_absolute() or text.startswith("~") else self.root / base)

        if not any(_is_within(resolved, root) for root in allowed):
            raise PathEscapeError(
                f"{what} {text!r} resolves to {resolved}, which is outside every directory "
                f"this run may use",
                requested=text,
                resolved=str(resolved),
                allowed=[str(p) for p in allowed],
            )
        if must_exist and not resolved.exists():
            raise NotFoundError(f"{what} does not exist: {resolved}", path=str(resolved))
        return resolved

    # ------------------------------------------------------------ public API
    def resolve(self, candidate: str | os.PathLike[str], *, must_exist: bool = False) -> Path:
        """Resolve a path that will be **written**. Must land inside :attr:`root`."""
        return self._resolve(candidate, (self.root,), must_exist=must_exist, what="output path")

    def resolve_readable(
        self, candidate: str | os.PathLike[str], *, must_exist: bool = True
    ) -> Path:
        """Resolve a path that will be **read**. May land in the root or a read root."""
        allowed = (self.root, *self.read_roots)
        return self._resolve(candidate, allowed, must_exist=must_exist, what="input path")

    def ensure_dir(self, candidate: str | os.PathLike[str]) -> Path:
        """Resolve a writable directory path and create it (with parents)."""
        path = self.resolve(candidate)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def contains(self, candidate: str | os.PathLike[str]) -> bool:
        """True if ``candidate`` resolves inside the writable root."""
        try:
            self.resolve(candidate)
        except (PathEscapeError, InvalidInputError, NotFoundError):
            return False
        return True

    def can_read(self, candidate: str | os.PathLike[str]) -> bool:
        """True if ``candidate`` exists and this run is allowed to read it."""
        try:
            self.resolve_readable(candidate)
        except (PathEscapeError, InvalidInputError, NotFoundError):
            return False
        return True

    def with_read_root(self, extra: str | os.PathLike[str]) -> Workspace:
        """A copy of this workspace with one more readable directory."""
        return Workspace(self.root, (*self.read_roots, real(extra)))
