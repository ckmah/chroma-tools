from __future__ import annotations

import json
import os
from pathlib import Path

from tests.benchmarks.scaling_store import SCALING_RESULTS


def pytest_sessionfinish(session, exitstatus) -> None:  # type: ignore[no-untyped-def]
    if not os.environ.get("CHROMA_WRITE_SCALING_JSON"):
        return
    root = Path(__file__).resolve().parent.parent
    out = root / "benchmarks" / "scaling_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(SCALING_RESULTS, indent=2) + "\n", encoding="utf-8")
