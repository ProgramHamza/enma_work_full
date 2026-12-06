"""Make the repository root importable for the tests."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "ENMAmiddle" / "deploy"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
