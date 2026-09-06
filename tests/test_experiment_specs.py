"""Keeps experiments/*.yaml honest.

An experiment manifest that references a deleted script, or a claim with no
paper section behind it, is worse than no manifest: it looks like a
reproduction path while silently being a dead end. These tests are cheap and
catch that at commit time.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SPECS = sorted((REPO_ROOT / "experiments").glob("E*.yaml"))

REQUIRED_KEYS = {"id", "title", "claim", "tier", "paper_ref", "steps"}
VALID_TIERS = {"smoke", "full"}

# Matches "python scripts/foo.py", "bash scripts/foo.sh", "pytest tests/foo.py"
REFERENCED_PATH = re.compile(r"(?:python|bash|pytest)\s+((?:scripts|tests|paper)/[\w./-]+)")


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _commands(spec: dict) -> list[str]:
    out = list(spec.get("setup", [])) + list(spec.get("verify", []))
    out += [step["run"] for step in spec.get("steps", []) if "run" in step]
    return out


def test_experiment_manifest_is_not_empty() -> None:
    assert SPECS, "experiments/ contains no E*.yaml specifications"


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_spec_has_the_required_fields(path: Path) -> None:
    missing = REQUIRED_KEYS - _load(path).keys()
    assert not missing, f"{path.name} missing {sorted(missing)}"


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_tier_is_recognised(path: Path) -> None:
    spec = _load(path)
    assert spec["tier"] in VALID_TIERS
    for step in spec["steps"]:
        assert step.get("tier", spec["tier"]) in VALID_TIERS


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_id_matches_filename(path: Path) -> None:
    assert path.stem.startswith(_load(path)["id"] + "_")


def test_ids_are_unique() -> None:
    ids = [_load(p)["id"] for p in SPECS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_dependencies_refer_to_existing_experiments(path: Path) -> None:
    known = {_load(p)["id"] for p in SPECS}
    for dep in _load(path).get("depends_on", []):
        assert dep in known, f"{path.name} depends on unknown experiment {dep}"


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_every_referenced_script_exists(path: Path) -> None:
    """The check that actually earns this file its place."""
    for command in _commands(_load(path)):
        for referenced in REFERENCED_PATH.findall(command):
            assert (REPO_ROOT / referenced).exists(), (
                f"{path.name} references missing path: {referenced}"
            )


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_declared_outputs_land_under_results(path: Path) -> None:
    for out in _load(path).get("outputs", []):
        assert out.startswith("results/"), f"{path.name}: output {out} is outside results/"


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_smoke_tier_outputs_that_are_declared_are_committed(path: Path) -> None:
    """A smoke experiment runs in CI, so anything it claims to produce should
    already be in the repository for a reviewer to inspect."""
    spec = _load(path)
    if spec["tier"] != "smoke":
        pytest.skip("full-tier experiment; outputs are produced by the operator")
    for out in spec.get("outputs", []):
        assert (REPO_ROOT / out).exists(), f"{path.name}: declared output {out} not committed"
