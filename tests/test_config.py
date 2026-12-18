"""Cluster config: resolution order, poll-interval policy, GPU-tier discovery.

Nothing here names a real cluster. Tier names come from a fixture .ini, which is
the whole point: cofold-agent must work at a site whose tiers it has never seen.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cofold_agent.config import (
    DEFAULT_MIN_POLL_INTERVAL_S,
    ENV_VAR,
    MIN_POLL_INTERVAL_FLOOR_S,
    ClusterConfig,
    candidate_config_paths,
    find_cluster_config,
    load_cluster_config,
    parse_gpu_tiers,
    parse_slurm_duration,
)
from cofold_agent.errors import ConfigError


# --------------------------------------------------------------------- resolution order
def test_resolution_order_is_explicit_env_cwd_user(tmp_path: Path):
    order = candidate_config_paths(
        explicit="/x/explicit.toml", env={ENV_VAR: "/x/env.toml"}, cwd=tmp_path
    )
    assert [p.name for p in order] == [
        "explicit.toml",
        "env.toml",
        "cofold.cluster.toml",
        "cluster.toml",
    ]
    assert order[2].parent == tmp_path


def test_env_var_is_used_when_no_explicit_path(cluster_toml: Path, tmp_path: Path):
    found = find_cluster_config(env={ENV_VAR: str(cluster_toml)}, cwd=tmp_path)
    assert found == cluster_toml


def test_cwd_config_is_found(cluster_toml: Path, tmp_path: Path):
    in_cwd = tmp_path / "cofold.cluster.toml"
    in_cwd.write_text(cluster_toml.read_text())
    assert find_cluster_config(env={}, cwd=tmp_path) == in_cwd


def test_explicit_path_that_does_not_exist_is_an_error_not_a_fallthrough(
    cluster_toml: Path, tmp_path: Path
):
    # Falling through to a different config would silently use the wrong site.
    with pytest.raises(ConfigError, match="not found"):
        find_cluster_config(
            explicit=tmp_path / "typo.toml", env={ENV_VAR: str(cluster_toml)}, cwd=tmp_path
        )


def test_missing_config_raises_unless_explicitly_allowed(tmp_path: Path):
    empty = tmp_path / "nowhere"
    empty.mkdir()
    with pytest.raises(ConfigError, match="no cluster config found"):
        load_cluster_config(env={}, cwd=empty)
    cfg = load_cluster_config(allow_missing=True, env={}, cwd=empty)
    assert cfg.source is None
    assert cfg.paths.af3_repo is None


# --------------------------------------------------------------------------- parsing
def test_loads_paths_and_scheduler(cluster_toml: Path, site_tree: dict[str, Path], tmp_path: Path):
    cfg = load_cluster_config(cluster_toml, env={}, cwd=tmp_path)
    assert cfg.source == cluster_toml
    assert cfg.paths.af3_repo == site_tree["af3_repo"].resolve()
    assert cfg.paths.workspace == site_tree["workspace"].resolve()
    assert cfg.scheduler.min_poll_interval_s == 120


def test_empty_string_path_means_unset(tmp_path: Path, site_tree: dict[str, Path]):
    path = tmp_path / "c.toml"
    path.write_text(f'[paths]\nworkspace = "{site_tree["workspace"]}"\ndefault_msa_cache = ""\n')
    cfg = load_cluster_config(path, env={}, cwd=tmp_path)
    assert cfg.paths.default_msa_cache is None
    with pytest.raises(ConfigError, match="paths.af3_config is not set"):
        cfg.paths.require("af3_config")


def test_unedited_example_placeholder_is_refused(tmp_path: Path):
    path = tmp_path / "c.toml"
    path.write_text('[paths]\nworkspace = "/path/to/scratch/cofold-agent"\n')
    with pytest.raises(ConfigError, match="placeholder"):
        load_cluster_config(path, env={}, cwd=tmp_path)


def test_the_committed_example_is_valid_toml_but_refuses_to_load(tmp_path: Path):
    example = Path(__file__).resolve().parents[1] / "configs" / "cluster.example.toml"
    assert example.is_file(), "configs/cluster.example.toml must be committed"
    with pytest.raises(ConfigError, match="placeholder"):
        load_cluster_config(example, env={}, cwd=tmp_path)


@pytest.mark.parametrize(
    "body, match",
    [
        ("[nonsense]\nx = 1\n", "unknown top-level section"),
        ('[paths]\nwrkspace = "/tmp/x"\n', "unknown key"),
        ("[scheduler]\nmax_jobs = 4\n", "unknown key"),
        ("[paths]\nworkspace = 7\n", "must be a string"),
        ("this is not toml = = =\n", "not valid TOML"),
    ],
)
def test_malformed_configs_are_rejected_with_a_specific_message(
    tmp_path: Path, body: str, match: str
):
    path = tmp_path / "c.toml"
    path.write_text(body)
    with pytest.raises(ConfigError, match=match):
        load_cluster_config(path, env={}, cwd=tmp_path)


# ------------------------------------------------------------------- poll interval policy
def test_default_poll_interval_when_unspecified(tmp_path: Path, site_tree: dict[str, Path]):
    path = tmp_path / "c.toml"
    path.write_text(f'[paths]\nworkspace = "{site_tree["workspace"]}"\n')
    cfg = load_cluster_config(path, env={}, cwd=tmp_path)
    assert cfg.scheduler.min_poll_interval_s == DEFAULT_MIN_POLL_INTERVAL_S
    assert cfg.scheduler.warnings == ()


def test_below_the_floor_is_clamped_up_and_warns(tmp_path: Path):
    path = tmp_path / "c.toml"
    path.write_text("[scheduler]\nmin_poll_interval_s = 0.5\n")
    with pytest.warns(UserWarning, match="clamped up"):
        cfg = load_cluster_config(path, env={}, cwd=tmp_path)
    assert cfg.scheduler.min_poll_interval_s == MIN_POLL_INTERVAL_FLOOR_S
    assert cfg.scheduler.warnings


def test_below_recommended_warns_but_is_honoured(tmp_path: Path):
    path = tmp_path / "c.toml"
    path.write_text("[scheduler]\nmin_poll_interval_s = 30\n")
    with pytest.warns(UserWarning, match="below the recommended"):
        cfg = load_cluster_config(path, env={}, cwd=tmp_path)
    assert cfg.scheduler.min_poll_interval_s == 30


def test_a_stricter_site_interval_is_kept_verbatim(tmp_path: Path):
    path = tmp_path / "c.toml"
    path.write_text("[scheduler]\nmin_poll_interval_s = 180\n")
    cfg = load_cluster_config(path, env={}, cwd=tmp_path)
    assert cfg.scheduler.min_poll_interval_s == 180
    assert cfg.scheduler.warnings == ()


@pytest.mark.parametrize("value", ["fast", "nan", "inf"])
def test_non_numeric_poll_interval_is_rejected(tmp_path: Path, value: str):
    path = tmp_path / "c.toml"
    path.write_text(f'[scheduler]\nmin_poll_interval_s = "{value}"\n')
    with pytest.raises(ConfigError, match="min_poll_interval_s"):
        load_cluster_config(path, env={}, cwd=tmp_path)


# ------------------------------------------------------------------------- GPU tiers
def test_tiers_come_from_the_site_ini_in_file_order(af3_site_ini: Path):
    tiers = parse_gpu_tiers(af3_site_ini)
    assert [t.name for t in tiers] == ["small_slice", "standard", "oversize"]


def test_tier_fields_are_parsed(af3_site_ini: Path):
    tiers = {t.name: t for t in parse_gpu_tiers(af3_site_ini)}
    small = tiers["small_slice"]
    assert small.max_tokens == 2048
    assert small.max_time_s == 12 * 3600
    assert small.partitions == ("gpu_debug",)
    assert small.max_jobs == 2
    assert not small.unified_memory

    standard = tiers["standard"]
    assert standard.partitions == ("gpu_a", "gpu_b")
    assert standard.max_time_s == 3 * 86400

    oversize = tiers["oversize"]
    assert oversize.max_tokens is None, "max_tokens = 0 means unlimited"
    assert oversize.unified_memory


def test_holds_uses_the_configured_limit(af3_site_ini: Path):
    tiers = {t.name: t for t in parse_gpu_tiers(af3_site_ini)}
    assert tiers["small_slice"].holds(2048)
    assert not tiers["small_slice"].holds(2560)
    assert tiers["oversize"].holds(100_000)


def test_config_exposes_tiers_and_lookup(cluster_toml: Path, tmp_path: Path):
    cfg = load_cluster_config(cluster_toml, env={}, cwd=tmp_path)
    assert [t.name for t in cfg.gpu_tiers()] == ["small_slice", "standard", "oversize"]
    assert cfg.tier("standard").max_tokens == 5120


def test_unknown_tier_names_the_available_ones(cluster_toml: Path, tmp_path: Path):
    cfg = load_cluster_config(cluster_toml, env={}, cwd=tmp_path)
    with pytest.raises(ConfigError) as excinfo:
        cfg.tier("gpu_that_does_not_exist")
    assert "small_slice" in str(excinfo.value)


def test_missing_or_tierless_site_ini_is_a_clear_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="af3 site config not found"):
        parse_gpu_tiers(tmp_path / "absent.ini")
    empty = tmp_path / "no_tiers.ini"
    empty.write_text("[defaults]\nseeds = 1\n")
    with pytest.raises(ConfigError, match="no \\[gpu.NAME\\] sections"):
        parse_gpu_tiers(empty)


@pytest.mark.parametrize(
    "text, seconds",
    [("12:00:00", 43200), ("3-00:00:00", 259200), ("30:00", 1800), ("45", 2700), ("1-02", 93600)],
)
def test_slurm_durations(text: str, seconds: int):
    assert parse_slurm_duration(text) == seconds


def test_bad_duration_is_rejected():
    with pytest.raises(ConfigError):
        parse_slurm_duration("soon")


# --------------------------------------------------------------------------- workspace
def test_workspace_includes_the_repos_as_read_only(
    cluster_toml: Path, site_tree: dict[str, Path], tmp_path: Path
):
    cfg = load_cluster_config(cluster_toml, env={}, cwd=tmp_path)
    ws = cfg.workspace()
    assert ws.root == site_tree["workspace"].resolve()
    assert site_tree["af3_repo"].resolve() in ws.read_roots
    assert site_tree["orthopair_repo"].resolve() in ws.read_roots
    assert site_tree["default_msa_cache"].resolve() in ws.read_roots


def test_workspace_requires_the_path_to_be_configured():
    with pytest.raises(ConfigError, match="paths.workspace is not set"):
        ClusterConfig().workspace()
