#!/usr/bin/env python3
"""CLI entry point for pii-bench (run from the repository root).

Usage:
    PYTHONPATH=../pii-gateway/src python evaluate.py --rules all
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pii_bench.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
