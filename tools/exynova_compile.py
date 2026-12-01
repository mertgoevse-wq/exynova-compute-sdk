#!/usr/bin/env python3
"""Entry point for the ExyNova model compiler (see compiler/exynova_compile)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.exynova_compile.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
