"""Vendored fire evolution model code, verbatim from the Dryads deliverable
(`fire-evolution-model/hybrid model/`, analysed in docs/fire-evolution-analysis.md).

The delivered modules use flat imports (``from fire_model import ...``), so this
package inserts its own directory into sys.path before loading them. Files are
kept byte-identical to the delivery on purpose — per PROJECT_BRIEF.md §5 the model
files on disk are the specification — and are therefore excluded from ruff and
mypy. The stack's own orchestration lives in ``dryads.runners.simulation.hybrid``.
"""

import sys
from pathlib import Path

_VENDOR_DIR = str(Path(__file__).resolve().parent)
if _VENDOR_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_DIR)
