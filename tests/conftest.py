"""Shared fixtures.

Every fixture is synthetic and rooted in ``tmp_path``. No test reads a real
cluster path, a real repo checkout, or a real results folder: the suite must
pass on a laptop with no scheduler, no GPU and no network.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Deliberately generic tier names. Real sites use their own; cofold-agent must
# never assume any particular one exists.
AF3_SITE_INI = """\
[alphafold]
container = /opt/images/alphafold3.sif
runtime = singularity
run_alphafold = /app/alphafold/run_alphafold.py
databases = /data/alphafold_databases
weights = ~/af3_weights
json_version = 4
extra_binds =

[defaults]
output = af3_results
seeds = 1
samples = 5
msa_cache = auto

[slurm]
extra_sbatch =
mail_type = END

[msa]
partition = cpu_short
cpus = 8
mem = 32G
time = 12:00:00
max_parallel = 20
extra_sbatch =

[summary]
partition = cpu_short
cpus = 1
mem = 4G
time = 00:30:00
extra_sbatch =

[gpu.small_slice]
label = Example small GPU slice
partition = gpu_debug
max_tokens = 2048
max_time = 12:00:00
max_jobs = 2
speed = 2.8
unified_memory = no
cpus = 4
mem = 24G
gres = gpu:1

[gpu.standard]
label = Example full GPU
partition = gpu_a,gpu_b
max_tokens = 5120
max_time = 3-00:00:00
max_jobs = 40
speed = 1.0
unified_memory = no
cpus = 8
mem = 64G
gres = gpu:1

[gpu.oversize]
label = Example big-memory GPU
partition = gpu_b
max_tokens = 0
max_time = 3-00:00:00
max_jobs = 10
speed = 0.9
unified_memory = yes
unified_memory_fraction = 2.5
cpus = 8
mem = 256G
gres = gpu:1
"""


@pytest.fixture
def af3_site_ini(tmp_path: Path) -> Path:
    """A synthetic ``af3fasta`` site .ini defining three generic GPU tiers."""
    path = tmp_path / "site.ini"
    path.write_text(AF3_SITE_INI)
    return path


@pytest.fixture
def site_tree(tmp_path: Path, af3_site_ini: Path) -> dict[str, Path]:
    """A synthetic site: two read-only repo stubs and a writable workspace."""
    af3_repo = tmp_path / "alphafold3-from-fasta"
    orthopair_repo = tmp_path / "OrthoPairMSA"
    workspace = tmp_path / "work"
    cache = tmp_path / "shared_msa_cache"
    for directory in (af3_repo, orthopair_repo, workspace, cache):
        directory.mkdir()
    return {
        "af3_repo": af3_repo,
        "af3_config": af3_site_ini,
        "orthopair_repo": orthopair_repo,
        "workspace": workspace,
        "default_msa_cache": cache,
    }


@pytest.fixture
def cluster_toml(tmp_path: Path, site_tree: dict[str, Path]) -> Path:
    """A valid cluster config pointing at the synthetic site."""
    path = tmp_path / "cluster.toml"
    path.write_text(
        "[paths]\n"
        f'af3_repo = "{site_tree["af3_repo"]}"\n'
        f'af3_config = "{site_tree["af3_config"]}"\n'
        f'orthopair_repo = "{site_tree["orthopair_repo"]}"\n'
        f'workspace = "{site_tree["workspace"]}"\n'
        f'default_msa_cache = "{site_tree["default_msa_cache"]}"\n'
        "\n[scheduler]\n"
        "min_poll_interval_s = 120\n"
    )
    return path
