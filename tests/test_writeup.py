"""Tests that the README and cv_numbers.md are generated from metrics.json."""

import json

import pytest

from risk_engine.config import ROOT
from risk_engine.writeup import README, cv_markdown, limitations_from_readme, money, readme_results

METRICS = ROOT / "results" / "metrics.json"


@pytest.fixture(scope="module")
def metrics():
    if not METRICS.exists():
        pytest.skip("metrics.json not generated yet")
    m = json.loads(METRICS.read_text())
    m.setdefault("tests", {"n_passed": 0})
    return m


def test_readme_lists_required_limitations():
    text = " ".join(limitations_from_readme(README.read_text())).lower()
    for phrase in ("realised vol as a proxy for implied vol", "zero dividends",
                   "constant risk-free rate", "no transaction costs",
                   "no skew or term structure", "single fixed book structure"):
        assert phrase in text, phrase


def test_cv_numbers_come_from_metrics(metrics):
    md = cv_markdown(metrics, ["a limitation"])
    bt, h, p = metrics["backtest"], metrics["backtest"]["historical"], metrics["backtest"]["parametric"]
    assert f"{metrics['book']['n_positions']}-position" in md
    assert f"backtested over {bt['n_obs']} days" in md
    assert f"{h['breaches']} breaches vs {h['expected']:.1f} expected (historical)" in md
    assert f"{p['breaches']} vs {p['expected']:.1f} (parametric)" in md
    assert f"worst loss {money(abs(metrics['stress']['worst_pnl']))}" in md
    assert f"flagging {metrics['limits']['n_current_breaches']} limit breaches" in md
    assert f"({metrics['tests']['n_passed']} tests)" in md


def test_cv_limitations_match_readme(metrics):
    lims = limitations_from_readme(README.read_text())
    md = cv_markdown(metrics, lims)
    section = md.split("## 3. Limitations (matches README)")[1].split("## ")[0]
    assert [ln[2:] for ln in section.strip().splitlines()] == lims


def test_readme_results_block_has_markers(metrics):
    block = readme_results(metrics)
    assert block.startswith("<!-- RESULTS:START -->") and block.endswith("<!-- RESULTS:END -->")
    text = README.read_text()
    assert "<!-- RESULTS:START -->" in text and "<!-- RESULTS:END -->" in text
