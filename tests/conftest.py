"""Shared fixtures: access to the read-only old repository used as the reference."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "third_party" / "old-repo" / "drone-radio-flight"
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def old_mission():
    """The old `mission` module (skips if the reference clone is missing)."""
    if not (OLD / "mission.py").exists():
        pytest.skip("reference clone third_party/old-repo not found")
    # Do not write __pycache__ into the read-only clone.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(OLD))
    try:
        import mission
    finally:
        sys.path.remove(str(OLD))
        sys.dont_write_bytecode = previous
    return mission
