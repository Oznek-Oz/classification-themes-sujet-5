"""Compatibility entry point for the MLSUM exploration notebook."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explore_mlsum import run_exploration


if __name__ == "__main__":
    run_exploration()
