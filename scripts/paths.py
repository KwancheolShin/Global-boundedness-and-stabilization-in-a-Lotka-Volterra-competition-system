"""Keep fresh integrations separate from the archived data."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "recomputed"
OUT.mkdir(exist_ok=True)
