"""Build results/limit_report.html (one self-contained page) and the PNG figures.

Every number on the page is read from results/metrics.json or the CSV tables
written by the other modules; nothing is computed or typed here except
formatting.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from risk_engine.config import load_config, results_dir  # noqa: E402

# Palette (dataviz reference palette, light mode).
HIST = "#257de0"        # categorical slot 1: historical VaR
PARAM = "#f47230"       # categorical slot 2: parametric VaR
PNL = "#9c9c9c"         # neutral: realised P&L
BREACH = "#dc3c3d"      # status critical: breaches
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"OK": "#0aac23", "warning": "#fbb315", "breach": "#dc3c3d"}
STATUS_ICON = {"OK": "&#10003;", "warning": "!", "breach": "&#10005;"}
# Diverging: red (loss) <- gray (zero) -> blue (gain)
DIVERGING = LinearSegmentedColormap.from_list(
    "loss_gain", ["#a72a2b", "#ec4647", "#f6b3b3", "#efefef", "#9dc8f7", "#257de0", "#0e3d7e"]
)


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _dollars(x: float, _pos: Any = None) -> str:
    """Compact dollars with the sign first: -$194k, -$1.2k, $586."""
    sign, a = ("−" if x < 0 else ""), abs(x)
    if a >= 10_000:
        return f"{sign}${a / 1000:,.0f}k"
    if a >= 1_000:
        return f"{sign}${a / 1000:,.1f}k"
    return f"{sign}${a:,.0f}"


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_backtest(bt: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, (name, col, br, c) in zip(axes, [
        ("Historical simulation", "hist_var", "hist_breach", HIST),
        ("Parametric delta-normal", "param_var", "param_breach", PARAM),
    ]):
        ax.plot(bt.index, bt["pnl"], color=PNL, linewidth=0.8, label="Daily P&L")
        ax.plot(bt.index, -bt[col], color=c, linewidth=2, label="−VaR 99% (forecast)")
        b = bt[bt[br] == 1]
        ax.scatter(b.index, b["pnl"], s=40, color=BREACH, edgecolor="white", linewidth=1.5,
                   zorder=3, label=f"Breach ({len(b)})")
        ax.set_title(name, loc="left", fontsize=11, color=INK)
        ax.yaxis.set_major_formatter(_dollars)
        ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=3)
        _style(ax)
    fig.suptitle("Backtest: daily P&L against the VaR forecast", x=0.01, ha="left",
                 fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_var_compare(bt: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(bt.index, bt["hist_var"], color=HIST, linewidth=2)
    ax.plot(bt.index, bt["param_var"], color=PARAM, linewidth=2)
    # Direct labels at the line ends (two series, well apart).
    for col, c, lab in (("hist_var", HIST, "Historical"), ("param_var", PARAM, "Parametric")):
        ax.annotate(lab, (bt.index[-1], bt[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_title("1-day 99% VaR forecast over time", loc="left", fontsize=12, color=INK)
    ax.yaxis.set_major_formatter(_dollars)
    ax.margins(x=0.08)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_stress(grid: pd.DataFrame, path: Path, title: str) -> None:
    z = grid.to_numpy() / 1000
    lim = np.abs(z).max()
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    im = ax.imshow(z, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(z.shape[1]), [f"{v * 100:+.0f}" for v in grid.columns])
    ax.set_yticks(range(z.shape[0]), [f"{s:+.0%}" for s in grid.index])
    ax.set_xlabel("Vol shift (vol points)", color=INK2)
    ax.set_ylabel("Spot shock", color=INK2)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z[i, j]:,.1f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(z[i, j]) > 0.55 * lim else INK)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("P&L ($ thousands)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_greeks(greeks: pd.DataFrame, path: Path) -> None:
    g = greeks.drop(index="Total")
    panels = [("dollar_delta", "Dollar delta"), ("dollar_gamma_1pct", "Dollar gamma per 1%"),
              ("vega_per_vol_pt", "Vega per vol point"), ("theta_per_day", "Theta per day")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (col, title) in zip(axes, panels):
        vals = g[col]
        ax.bar(g.index, vals, color=HIST, width=0.6)
        ax.axhline(0, color=AXIS, linewidth=1)
        for x, v in enumerate(vals):
            ax.annotate(_dollars(v), (x, v), xytext=(0, 3 if v >= 0 else -3),
                        textcoords="offset points", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.yaxis.set_major_formatter(_dollars)
        ax.margins(y=0.18)
        _style(ax)
    fig.suptitle("Dollar Greeks by underlying (today's book)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _img(path: Path, alt: str) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'


def _money(x: float) -> str:
    return f"−${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def _p(x: float) -> str:
    return f"{x:.3g}" if x >= 1e-3 else f"{x:.1e}"


def _table(head: list[str], rows: list[list[str]], cls: str = "") -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def _heat_cell(v: float, lim: float) -> str:
    rgba = DIVERGING(TwoSlopeNorm(0, -lim, lim)(v))
    bg = "#%02x%02x%02x" % tuple(int(255 * c) for c in rgba[:3])
    fg = "#ffffff" if abs(v) > 0.55 * lim else INK
    return f'<span class="heat" style="background:{bg};color:{fg}">{v / 1000:,.1f}</span>'


CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;
margin:0;line-height:1.45}
main{max-width:1100px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:40px 0 8px}
.sub{color:#666;margin:0 0 24px} .note{color:#666;font-size:13px;margin:6px 0 0}
section{background:#fff;border:1px solid rgba(11,11,11,.10);border-radius:10px;padding:8px 20px 20px;
margin-top:16px}
table{border-collapse:collapse;font-size:14px;margin-top:8px;font-variant-numeric:tabular-nums}
th{color:#666;font-weight:600;text-align:right;padding:6px 12px;border-bottom:1px solid #c2c2c2}
td{text-align:right;padding:6px 12px;border-bottom:1px solid #e7e7e7}
th:first-child,td:first-child{text-align:left}
tr.total td{font-weight:600}
.chip{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.dot{width:18px;height:18px;border-radius:50%;display:inline-flex;align-items:center;
justify-content:center;color:#fff;font-size:11px}
.heat{display:block;padding:6px 10px;border-radius:4px}
table.heatmap td{padding:2px} img{max-width:100%;margin-top:12px}
.kpis{display:flex;gap:16px;flex-wrap:wrap;margin-top:12px}
.kpi{flex:1;min-width:180px;border:1px solid rgba(11,11,11,.10);border-radius:8px;padding:12px 16px}
.kpi .v{font-size:24px;font-weight:600} .kpi .l{color:#666;font-size:13px}
"""


def build_html(cfg: dict[str, Any]) -> Path:
    out = results_dir(cfg)
    tables, figs = out / "tables", out / "figures"
    m = json.loads((out / "metrics.json").read_text())
    greeks = pd.read_csv(tables / "greeks_by_underlying.csv", index_col=0)
    grid = pd.read_csv(tables / "stress_grid_total.csv", index_col=0)
    grid.columns = grid.columns.astype(float)
    named = pd.read_csv(tables / "stress_named.csv", index_col=0)["pnl"]
    lim = pd.read_csv(tables / "limits.csv", index_col=0)
    d, bk, vt, vs, bt, st, lm = (m[k] for k in
                                 ("data", "book", "var_today", "var", "backtest", "stress", "limits"))

    # Greeks
    g_rows = []
    for u, r in greeks.iterrows():
        g_rows.append([u, _money(r.value), _money(r.dollar_delta), _money(r.dollar_gamma_1pct),
                       _money(r.vega_per_vol_pt), _money(r.theta_per_day)])
    g_html = _table(["Underlying", "Value", "$ Delta", "$ Gamma / 1%", "Vega / vol pt",
                     "Theta / day"], g_rows).replace("<tr><td>Total", '<tr class="total"><td>Total')

    # VaR
    var_html = _table(
        ["", "Historical (full reval)", "Parametric (delta-normal)"],
        [["VaR 99%, today", _money(vt["hist_var_99"]), _money(vt["param_var_99"])],
         ["ES 97.5%, today", _money(vt["hist_es_975"]), _money(vt["param_es_975"])],
         ["Ratio parametric / historical, today", "", f'{vt["ratio_param_to_hist"]:.3f}'],
         ["Mean VaR 99% over backtest", _money(vs["mean_hist_var_99"]),
          _money(vs["mean_param_var_99"])],
         ["Mean ratio parametric / historical", "", f'{vs["mean_ratio_param_to_hist"]:.3f}']],
    )

    # Backtest
    def zone(z: str) -> str:
        c = {"green": STATUS["OK"], "yellow": STATUS["warning"], "red": STATUS["breach"]}[z]
        return f'<span class="chip"><span class="dot" style="background:{c}"></span>{z}</span>'

    h, p = bt["historical"], bt["parametric"]
    bt_html = _table(
        ["", "Historical", "Parametric"],
        [["Breaches / expected", f'{h["breaches"]} / {h["expected"]}',
          f'{p["breaches"]} / {p["expected"]}'],
         ["Breach rate", f'{h["breach_rate"]:.2%}', f'{p["breach_rate"]:.2%}'],
         ["Kupiec LR (p-value)", f'{h["kupiec_lr"]:.2f} ({_p(h["kupiec_p"])})',
          f'{p["kupiec_lr"]:.2f} ({_p(p["kupiec_p"])})'],
         ["Christoffersen LR (p-value)", f'{h["christoffersen_lr"]:.2f} ({_p(h["christoffersen_p"])})',
          f'{p["christoffersen_lr"]:.2f} ({_p(p["christoffersen_p"])})'],
         ["Conditional coverage LR (p-value)", f'{h["cc_lr"]:.2f} ({_p(h["cc_p"])})',
          f'{p["cc_lr"]:.2f} ({_p(p["cc_p"])})'],
         ["Basel zone, last 250 days", f'{zone(h["traffic_light"])} ({h["breaches_last_250"]})',
          f'{zone(p["traffic_light"])} ({p["breaches_last_250"]})']],
    )
    interp = "".join(f'<p class="note"><b>{k.title()}:</b> {html.escape(bt[k]["interpretation"])}</p>'
                     for k in ("historical", "parametric"))

    # Stress heatmap table
    zmax = float(np.abs(grid.to_numpy()).max())
    s_rows = [[f"{s:+.0%}"] + [_heat_cell(v, zmax) for v in grid.loc[s]] for s in grid.index]
    s_html = _table(["Spot \\ vol"] + [f"{v * 100:+.0f} pts" for v in grid.columns], s_rows, "heatmap")
    named_html = _table(["Scenario", "P&L"], [[k, _money(v)] for k, v in named.items()])

    # Limits
    def chip(s: str) -> str:
        return (f'<span class="chip"><span class="dot" style="background:{STATUS[s]};'
                f'color:{"#0b0b0b" if s == "warning" else "#fff"}">{STATUS_ICON[s]}</span>{s}</span>')

    l_rows = [[k.replace("_", " "), _money(r.limit), _money(r.current), f"{r.utilisation:.0%}",
               chip(r.status), f"{int(r.breach_days)}"] for k, r in lim.iterrows()]
    l_html = _table(["Limit", "Limit value", "Current", "Utilisation", "Status",
                     "Backtest days over limit"], l_rows)

    kpi = lambda v, l: f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'  # noqa: E731
    tests = m.get("tests", {})
    kpis = "".join([
        kpi(_money(vt["hist_var_99"]), "Historical VaR 99%, 1 day"),
        kpi(_money(st["worst_pnl"]), f'Worst stress cell (spot {st["worst_spot"]:+.0%}, '
                                     f'vol {st["worst_vol"] * 100:+.0f} pts)'),
        kpi(f'{lm["n_current_breaches"]} / {lm["n_limits"]}', "Limits in breach today"),
        kpi(f'{tests.get("n_passed", "–")}', "Unit tests passed"),
    ])

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Options book risk and limit report</title><style>{CSS}</style></head>
<body><main>
<h1>Options book risk and limit report</h1>
<p class="sub">{bk["n_positions"]}-position book on {", ".join(bk["underlyings"])} as of {bk["as_of"]}.
Data {d["start"]} to {d["end"]} ({d["n_rows"]} days). Backtest {bt["start"]} to {bt["end"]}
({bt["n_obs"]} days).</p>
<div class="kpis">{kpis}</div>

<h2>Greeks</h2><section>{g_html}
<p class="note">Net short gamma: {bk["short_gamma"]}. Net short vega: {bk["short_vega"]}.</p>
{_img(figs / "greeks_by_underlying.png", "Bar charts of dollar Greeks by underlying")}</section>

<h2>Value-at-Risk and Expected Shortfall</h2><section>{var_html}
{_img(figs / "var_comparison.png", "Historical and parametric VaR over time")}</section>

<h2>VaR backtest</h2><section>{bt_html}{interp}
{_img(figs / "backtest_pnl_vs_var.png", "Daily P&L against negative VaR with breaches")}</section>

<h2>Stress tests</h2><section>
<p class="note">Instantaneous shocks applied to all underlyings at once, $ thousands.
Worst cell {_money(st["worst_pnl"])}. Greek (Taylor) approximation error: mean
{_money(st["taylor_mean_abs_error"])}, max {_money(st["taylor_max_abs_error"])}.</p>
{_img(figs / "stress_heatmap.png", "Heatmap of stress P&L by spot shock and vol shift")}
<details><summary class="note">Show the grid as a table</summary>{s_html}</details>
{named_html}</section>

<h2>Limit utilisation</h2><section>{l_html}
<p class="note">Rule: {html.escape(lm["rule"])}. Status: OK below 80%, warning 80–100%,
breach above 100%. Limits are calibrated on the same history they are checked against.</p>
</section>
</main></body></html>
"""
    path = out / "limit_report.html"
    path.write_text(page)
    return path


def run(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_config()
    out = results_dir(cfg)
    tables, figs = out / "tables", out / "figures"
    figs.mkdir(exist_ok=True)
    bt = pd.read_csv(tables / "backtest_daily.csv", index_col=0, parse_dates=True)
    greeks = pd.read_csv(tables / "greeks_by_underlying.csv", index_col=0)
    grid = pd.read_csv(tables / "stress_grid_total.csv", index_col=0)
    grid.columns = grid.columns.astype(float)
    as_of = json.loads((out / "metrics.json").read_text())["stress"]["as_of"]

    fig_backtest(bt, figs / "backtest_pnl_vs_var.png")
    fig_var_compare(bt, figs / "var_comparison.png")
    fig_stress(grid, figs / "stress_heatmap.png", f"Stress P&L, total book ($k), {as_of}")
    fig_greeks(greeks, figs / "greeks_by_underlying.png")
    path = build_html(cfg)
    print(f"Wrote {path}")
    return path


if __name__ == "__main__":
    run()
