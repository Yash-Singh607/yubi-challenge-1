"""Zero-setup launcher for Windows/Linux without needing PYTHONPATH or editable install."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from bond_engine.cli import app  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("run")
    app()
