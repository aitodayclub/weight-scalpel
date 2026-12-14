"""Fast standalone rebuilder for Experiment 01 Academic HTML Dashboard.

Extracts the already-computed Exp 01 payload (including the 172k neuron soft-atlas
binary grid & top-neuron tables) from the existing dashboard or saved JSON artifacts,
hydrates all 15 showcase questions with exact dataset provenance + expected ground-truth
reference answers, and re-renders `results/exp01_activation_probing/weight_scalpel_dashboard.html`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from weight_scalpel.common.logging import get_logger
from weight_scalpel.exp01_activation_probing.dashboard import render_dashboard_html

logger = get_logger("exp01_build_dashboard")


def _extract_embedded_payload(html_path: Path) -> dict[str, Any] | None:
    if not html_path.exists():
        return None
    txt = html_path.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});\n", txt, flags=re.S)
    if not m:
        return None
    raw = m.group(1).replace("<\\/script>", "</script>")
    return json.loads(raw)


def main() -> None:
    out_dir = Path("results/exp01_activation_probing")
    html_path = out_dir / "weight_scalpel_dashboard.html"
    payload = _extract_embedded_payload(html_path)
    if payload is None:
        report = json.loads((out_dir / "probing_report.json").read_text(encoding="utf-8"))
        showcases = json.loads((out_dir / "showcase_traces.json").read_text(encoding="utf-8"))
        payload = {**report, "showcases": showcases}
    render_dashboard_html(payload, html_path)
    logger.info("Rebuilt Exp 01 Academic HTML Dashboard -> %s", html_path)


if __name__ == "__main__":
    main()
