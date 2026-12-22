"""Allow ``python -m pii_bench`` with ``PYTHONPATH=src``."""

from __future__ import annotations

from pii_bench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
