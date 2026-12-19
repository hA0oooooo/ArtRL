"""Experiment entry points. Reuse the fork's standalone Nebula modules."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nebula"))
