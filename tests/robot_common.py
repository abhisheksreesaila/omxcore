"""Shared bits for the robotics tests (tests/test_robot_*.py): run in the robotics env (`pixi run -e robotics pytest ...`)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "build" / "robotics" / "index.parquet"
SO100 = "lerobot/svla_so100_pickplace"

torch = pytest.importorskip("torch", reason="robotics env only")
