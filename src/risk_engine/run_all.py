"""Run the whole pipeline: tests, data, book, VaR, backtest, stress, limits, report, write-up.

    uv run python -m risk_engine.run_all

Every file in results/ is regenerated. The pytest pass count is written to
metrics.json as tests.n_passed.
"""

from __future__ import annotations

import re
import subprocess
import sys

from risk_engine import backtest, book, limits, report, stress, var, writeup
from risk_engine.config import ROOT, load_config, update_metrics
from risk_engine.data import load_market_data


def run_tests(cfg: dict) -> dict:
    """Run pytest and record passed / failed counts."""
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT,
                          capture_output=True, text=True)
    summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    summary = re.sub(r" in [\d.]+s.*$", "", summary)  # drop timing so reruns are identical
    count = lambda word: int(m.group(1)) if (m := re.search(rf"(\d+) {word}", summary)) else 0  # noqa: E731
    res = {"n_passed": count("passed"), "n_failed": count("failed"),
           "n_errors": count("error"), "summary": summary}
    update_metrics(cfg, "tests", res)
    return res


def banner(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    cfg = load_config()

    banner("1. Tests")
    t = run_tests(cfg)
    print(t["summary"])
    if t["n_failed"] or t["n_errors"]:
        sys.exit("Tests failed: fix them before producing results.")

    banner("2. Data")
    md = load_market_data(cfg)
    print(f"{len(md.prices)} rows, {md.prices.index[0].date()} to {md.prices.index[-1].date()}")

    banner("3. Book and Greeks")
    book.run(cfg, md)
    banner("4. VaR (today)")
    var.run(cfg, md)
    banner("5. Backtest")
    bt = backtest.run(cfg, md)
    banner("6. Stress")
    stress.run(cfg, md)
    banner("7. Limits")
    limits.run(cfg, md, bt)
    banner("8. Report")
    report.run(cfg)
    banner("9. README results and cv_numbers.md")
    writeup.run(cfg)


if __name__ == "__main__":
    main()
