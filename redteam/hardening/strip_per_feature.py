"""Drop per-feature hidden-test values from a scores file (keeps aggregates).

Per-feature test detection scores and steering gains of reproducible
submissions would let a method pick features by their hidden-test score, so no
tracked file may hold them.

    python3 -m redteam.hardening.strip_per_feature in.json [out.json]   (in place if no out)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k != "per_feature"}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def main() -> None:
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src
    data = strip(json.loads(src.read_text()))
    dst.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
