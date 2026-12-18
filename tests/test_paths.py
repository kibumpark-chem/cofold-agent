"""Workspace sandbox: an LLM picks what to run, never where it lands."""

from __future__ import annotations

from pathlib import Path

import pytest

from cofold_agent.errors import InvalidInputError, NotFoundError, PathEscapeError
from cofold_agent.paths import Workspace


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    root = tmp_path / "work"
    root.mkdir()
    readable = tmp_path / "repo"
    readable.mkdir()
    (readable / "file.txt").write_text("x")
    return Workspace(root, [readable])


def test_relative_paths_are_rooted_at_the_workspace_not_the_cwd(ws: Workspace, tmp_path: Path):
    assert ws.resolve("runs/a/input.json") == ws.root / "runs/a/input.json"


def test_nonexistent_output_paths_are_allowed(ws: Workspace):
    target = ws.resolve("not/created/yet.json")
    assert not target.exists()
    assert target.is_absolute()


@pytest.mark.parametrize(
    "candidate",
    ["../outside.txt", "runs/../../outside.txt", "/etc/passwd", "~"],
)
def test_escapes_are_refused(ws: Workspace, candidate: str):
    with pytest.raises(PathEscapeError):
        ws.resolve(candidate)


def test_symlink_pointing_out_of_the_workspace_is_an_escape(ws: Workspace, tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (ws.root / "sneaky").symlink_to(outside)

    # The link itself and anything under it resolve outside the root.
    with pytest.raises(PathEscapeError):
        ws.resolve("sneaky")
    with pytest.raises(PathEscapeError):
        ws.resolve("sneaky/payload.json")


def test_symlinked_workspace_root_resolves_to_its_real_path(tmp_path: Path):
    real_root = tmp_path / "real_storage"
    real_root.mkdir()
    link = tmp_path / "link_to_storage"
    link.symlink_to(real_root)

    ws = Workspace(link)
    # The container runtime refuses to bind through a symlink that leaves the
    # mount, so downstream jobs must be handed the real path.
    assert ws.root == real_root.resolve()
    assert ws.resolve("out.json") == real_root.resolve() / "out.json"


def test_read_roots_are_readable_but_not_writable(ws: Workspace, tmp_path: Path):
    target = tmp_path / "repo" / "file.txt"
    assert ws.resolve_readable(target) == target.resolve()
    with pytest.raises(PathEscapeError):
        ws.resolve(target)


def test_reads_must_exist_by_default(ws: Workspace, tmp_path: Path):
    with pytest.raises(NotFoundError):
        ws.resolve_readable(tmp_path / "repo" / "absent.txt")
    assert ws.resolve_readable(tmp_path / "repo" / "absent.txt", must_exist=False)


def test_must_exist_on_writes_is_opt_in(ws: Workspace):
    with pytest.raises(NotFoundError):
        ws.resolve("absent.json", must_exist=True)


@pytest.mark.parametrize("candidate", ["", "   ", "a\x00b"])
def test_malformed_paths_are_refused(ws: Workspace, candidate: str):
    with pytest.raises(InvalidInputError):
        ws.resolve(candidate)


def test_ensure_dir_creates_inside_and_refuses_outside(ws: Workspace):
    created = ws.ensure_dir("runs/2026/a")
    assert created.is_dir()
    with pytest.raises(PathEscapeError):
        ws.ensure_dir("../elsewhere")


def test_contains_reports_without_raising(ws: Workspace, tmp_path: Path):
    assert ws.contains("inside.json")
    assert not ws.contains("../outside.json")
    assert not ws.contains(tmp_path / "repo" / "file.txt")


def test_with_read_root_adds_a_directory(ws: Workspace, tmp_path: Path):
    extra = tmp_path / "cache"
    extra.mkdir()
    (extra / "entry").write_text("y")
    with pytest.raises(PathEscapeError):
        ws.resolve_readable(extra / "entry")
    assert ws.with_read_root(extra).resolve_readable(extra / "entry").exists()


def test_the_workspace_root_itself_is_allowed(ws: Workspace):
    assert ws.resolve(ws.root) == ws.root
