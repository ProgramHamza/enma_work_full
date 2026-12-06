"""Make the code in src/ and the evaluation scripts in tests/ importable for the tests."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT / "src", REPO_ROOT / "tests", REPO_ROOT / "src" / "ENMAmiddle" / "deploy"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
