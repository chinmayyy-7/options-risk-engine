"""Generate results/cv_numbers.md and the README results section from metrics.json.

Nothing here computes a result: every number is read from metrics.json and
only formatted. The limitations list in cv_numbers.md is copied from the
README's "Assumptions and limitations" section, so the two always match.
"""

from __future__ import annotations

import json
import re
from typing import Any

from risk_engine.config import ROOT, load_config, results_dir

README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def pval(p: float) -> str:
    return f"{p:.3f}" if p >= 1e-3 else f"{p:.1e}"


def limitations_from_readme(text: str) -> list[str]:
    """Bullets of the README 'Assumptions and limitations' section, one string each."""
    m = re.search(r"## Assumptions and limitations\n(.*?)(?=\n## |\Z)", text, re.S)
    if not m:
        raise ValueError("README has no 'Assumptions and limitations' section")
    bullets = re.split(r"\n- ", "\n" + m.group(1).strip())
    return [" ".join(b.split()) for b in bullets if b.strip()]


def finding(m: dict[str, Any]) -> str:
    """One honest sentence on the strongest finding, worded from the numbers."""
    v, h, p = m["var"], m["backtest"]["historical"], m["backtest"]["parametric"]
    ratio = v["mean_ratio_param_to_hist"]
    verb = "understated" if ratio < 1 else "overstated"
    return (
        f"For this short-gamma, short-vega book, parametric delta-normal VaR {verb} risk "
        f"relative to historical simulation: it averaged {ratio:.2f}x historical VaR "
        f"(lower on {v['share_days_param_below_hist']:.0%} of days) and was breached "
        f"{p['breaches']} times against {p['expected']:.1f} expected (Kupiec p = "
        f"{pval(p['kupiec_p'])}, Basel {p['traffic_light']}), while historical VaR had "
        f"{h['breaches']} breaches (Kupiec p = {pval(h['kupiec_p'])}, Basel "
        f"{h['traffic_light']}) but failed the Christoffersen independence test "
        f"(p = {pval(h['christoffersen_p'])}) because its breaches clustered."
    )


def cv_markdown(m: dict[str, Any], limitations: list[str]) -> str:
    bk, bt, st, lm, t, d = (m[k] for k in ("book", "backtest", "stress", "limits", "tests", "data"))
    h, p = bt["historical"], bt["parametric"]
    und = bk["underlyings"]
    und_text = ", ".join(und[:-1]) + " and " + und[-1]
    worst = (f"{money(st['worst_pnl'])} at spot {st['worst_spot']:+.0%}, "
             f"vol {st['worst_vol'] * 100:+.0f} pts")
    bullets = [
        f"Built a risk engine for a {bk['n_positions']}-position equity options book on "
        f"{und_text}: Black-Scholes pricing with delta, gamma, vega and theta aggregated by "
        f"underlying; volatility input from 30-day realised vol; validated with put-call "
        f"parity and finite-difference Greek tests ({t['n_passed']} tests).",
        f"Calculated 1-day 99% VaR by historical simulation (full revaluation) and parametric "
        f"delta-normal; backtested over {bt['n_obs']} days with Kupiec tests: "
        f"{h['breaches']} breaches vs {h['expected']:.1f} expected (historical) and "
        f"{p['breaches']} vs {p['expected']:.1f} (parametric).",
        f"Ran spot and vol stress grid ({st['n_cells']} scenarios; worst loss "
        f"{money(abs(st['worst_pnl']))}) and built an automated report flagging "
        f"{lm['n_current_breaches']} limit breaches by utilisation.",
    ]
    rows = [
        ("[N]-position book", "book.n_positions", bk["n_positions"]),
        ("[underlyings]", "book.underlyings", ", ".join(und)),
        ("Backtest days", "backtest.n_obs", bt["n_obs"]),
        ("Historical breaches vs expected", "backtest.historical.breaches / expected",
         f"{h['breaches']} vs {h['expected']}"),
        ("Parametric breaches vs expected", "backtest.parametric.breaches / expected",
         f"{p['breaches']} vs {p['expected']}"),
        ("Kupiec p-values", "backtest.{historical,parametric}.kupiec_p",
         f"{pval(h['kupiec_p'])} (historical), {pval(p['kupiec_p'])} (parametric)"),
        ("Christoffersen p-values", "backtest.*.christoffersen_p",
         f"{pval(h['christoffersen_p'])} (historical), {pval(p['christoffersen_p'])} (parametric)"),
        ("Basel zone (last 250 days)", "backtest.*.traffic_light",
         f"{h['traffic_light']} (historical, {h['breaches_last_250']} breaches), "
         f"{p['traffic_light']} (parametric, {p['breaches_last_250']} breaches)"),
        ("Mean parametric / historical VaR", "var.mean_ratio_param_to_hist",
         f"{m['var']['mean_ratio_param_to_hist']:.3f}"),
        ("Worst stress cell", "stress.worst_pnl, worst_spot, worst_vol", worst),
        ("Greek approximation error", "stress.taylor_mean_abs_error, taylor_max_abs_error",
         f"mean {money(st['taylor_mean_abs_error'])}, max {money(st['taylor_max_abs_error'])}"),
        ("Limit breach days", "limits.breach_days",
         "; ".join(f"{k} {v}" for k, v in lm["breach_days"].items())),
        ("Limits in breach today", "limits.n_current_breaches",
         f"{lm['n_current_breaches']} of {lm['n_limits']} ({', '.join(lm['current_breaches'])})"),
        ("Tests passed", "tests.n_passed", t["n_passed"]),
        ("Data window", "data.start, data.end, data.n_rows",
         f"{d['start']} to {d['end']}, {d['n_rows']} rows"),
    ]
    table = "\n".join(f"| {a} | `{b}` | {c} |" for a, b, c in rows)
    lims = "\n".join(f"- {x}" for x in limitations)
    bl = "\n".join(f"- {b}" for b in bullets)
    return f"""# CV numbers

Generated by `risk_engine.writeup` from `results/metrics.json`. Do not edit by hand:
rerun `uv run python -m risk_engine.run_all`.

## 1. CV bullets

{bl}

## 2. Strongest finding

{finding(m)}

## 3. Limitations (matches README)

{lims}

## Source of every number

| CV placeholder | metrics.json key | Value |
|---|---|---|
{table}
"""


def readme_results(m: dict[str, Any]) -> str:
    bk, vt, bt, st, lm, t, d, v = (m[k] for k in
                                    ("book", "var_today", "backtest", "stress", "limits", "tests",
                                     "data", "var"))
    h, p = bt["historical"], bt["parametric"]
    named = ", ".join(f"{k} {money(x)}" for k, x in st["named"].items())
    return f"""{START}
*Generated from `results/metrics.json` by `risk_engine.writeup`. Book as of {bk['as_of']};
data {d['start']} to {d['end']} ({d['n_rows']} trading days); {t['n_passed']} tests passed.*

**Today's book**

| Measure | Value |
|---|---|
| Positions | {bk['n_positions']} on {', '.join(bk['underlyings'])} |
| Net dollar delta | {money(bk['net_dollar_delta'])} |
| Net dollar gamma per 1% move | {money(bk['net_dollar_gamma_1pct'])} |
| Net vega per vol point | {money(bk['net_vega_per_vol_pt'])} |
| Net theta per day | {money(bk['net_theta_per_day'])} |
| Historical VaR 99% / ES 97.5% | {money(vt['hist_var_99'])} / {money(vt['hist_es_975'])} |
| Parametric VaR 99% / ES 97.5% | {money(vt['param_var_99'])} / {money(vt['param_es_975'])} |
| Worst stress cell | {money(st['worst_pnl'])} (spot {st['worst_spot']:+.0%}, vol {st['worst_vol'] * 100:+.0f} pts) |
| Named scenarios | {named} |
| Taylor (Greek) error vs full revaluation | mean {money(st['taylor_mean_abs_error'])}, max {money(st['taylor_max_abs_error'])} |
| Limits in breach / warning | {lm['n_current_breaches']} / {lm['n_current_warnings']} of {lm['n_limits']} |

**Backtest, {bt['start']} to {bt['end']} ({bt['n_obs']} days)**

| | Historical | Parametric |
|---|---|---|
| Breaches vs expected | {h['breaches']} vs {h['expected']} | {p['breaches']} vs {p['expected']} |
| Kupiec p-value | {pval(h['kupiec_p'])} | {pval(p['kupiec_p'])} |
| Christoffersen p-value | {pval(h['christoffersen_p'])} | {pval(p['christoffersen_p'])} |
| Conditional coverage p-value | {pval(h['cc_p'])} | {pval(p['cc_p'])} |
| Basel zone, last 250 days | {h['traffic_light']} ({h['breaches_last_250']}) | {p['traffic_light']} ({p['breaches_last_250']}) |
| Mean VaR 99% | {money(v['mean_hist_var_99'])} | {money(v['mean_param_var_99'])} |

**Finding.** {finding(m)}

![Backtest P&L against VaR](results/figures/backtest_pnl_vs_var.png)
![Historical vs parametric VaR](results/figures/var_comparison.png)
![Stress heatmap](results/figures/stress_heatmap.png)
![Dollar Greeks by underlying](results/figures/greeks_by_underlying.png)
{END}"""


def run(cfg: dict[str, Any] | None = None) -> None:
    cfg = cfg or load_config()
    m = json.loads((results_dir(cfg) / "metrics.json").read_text())
    text = README.read_text()
    if START not in text or END not in text:
        raise ValueError("README is missing the RESULTS markers")
    text = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: readme_results(m),
                  text, flags=re.S)
    README.write_text(text)
    out = results_dir(cfg) / "cv_numbers.md"
    out.write_text(cv_markdown(m, limitations_from_readme(text)))
    print(f"Wrote {out} and updated README results section")


if __name__ == "__main__":
    run()
