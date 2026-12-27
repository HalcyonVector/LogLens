"""Build the static results page (docs/index.html) from data/dashboard/*.json.

One self-contained HTML file: charts are plain HTML/CSS rows and inline SVG,
with a little vanilla JavaScript for tooltips, the metric toggle, the session
drill-down and the theme switch. Every number comes from the pipeline's
exported aggregates; nothing here touches raw data.

Usage: python scripts/build_dashboard.py
"""

from __future__ import annotations

import html
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dashboard"
OUT = ROOT / "docs" / "index.html"
ASSETS = Path(__file__).resolve().parent / "dashboard"  # the page's stylesheet and script, inlined at build time
REPO = "https://github.com/HalcyonVector/LogLens"


def load(name: str) -> dict:
    return json.loads((DATA / f"hdfs_{name}.json").read_text())


EV = load("evaluation")
BASE = load("baselines")
LSTM = load("lstm")
LOGBERT = load("logbert")
ABL = load("ablation")
PIPE = load("pipeline")
DRILL = load("drilldown")
PARSING = load("parsing")
SWEEP = load("parse_sweep")

CSS = (ASSETS / "page.css").read_text(encoding="utf-8")
JS = (ASSETS / "page.js").read_text(encoding="utf-8")

BEST = EV["best_lstm"]

# Display name, family. Family picks the colour everywhere on the page.
META = {
    "pca": ("PCA, Xu et al. 2009", "count"),
    "iforest": ("Isolation Forest", "count"),
    "lightgbm": ("LightGBM (sees labels)", "supervised"),
    "seq_lookup": ("Sequence lookup + novelty", "naive"),
    "warn_rule": ("Any WARN line", "naive"),
    "deeplog_topg": ("DeepLog LSTM, top-g", "sequence"),
    "deeplog_end_topg": ("LSTM + END, top-g", "sequence"),
    "deeplog_end_logprob": ("LSTM + END, log-prob", "sequence"),
    "deeplog_end_tuned_logprob": ("LSTM + END, tuned, log-prob", "sequence"),
    "logbert_topg": ("LogBERT-lite, top-g", "sequence"),
    "logbert_end_logprob": ("LogBERT-lite + END, log-prob", "sequence"),
}
FAMILY_LABEL = {
    "count": "Count model",
    "sequence": "Sequence model",
    "supervised": "Supervised reference",
    "naive": "Rule or lookup",
}


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def n(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def tip(title: str, rows: list[tuple[str, str]]) -> str:
    """Tooltip payload, read by the page script with textContent only."""
    return esc(json.dumps({"t": title, "r": rows}))


def dur(seconds: float) -> str:
    s = float(seconds)
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


# ------------------------------------------------------------------ numbers --

M = EV["models"]
pca, best = M["pca"], M[BEST]
ov = EV["overlap"]["pca_vs_best_lstm"]
EV_TPL = {t["event_id"]: t for t in EV["templates"]}
gap_best = LSTM["deeplog_end_tuned"]["leakage_gap"]["nll"]["adjusted_gap_points"]
gap_pca = BASE["leakage_gap"]["pca"]["adjusted_gap_points"]
dup = BASE["duplication"]
tout = EV["timeout"]
ops = EV["operations"]
lat = EV["latency"]


# ------------------------------------------------------------------ charts --


def leaderboard() -> str:
    seeds = [v["nll_score"]["f1"] for v in LOGBERT["logbert_end"]["results"]["chrono"]["seeds"].values()]
    lb_lo, lb_hi = min(seeds), max(seeds)
    order = sorted(M, key=lambda k: -M[k]["f1"])
    rows = []
    for metric, lo, hi in (("f1", 0.5, 1.0), ("pr_auc", 0.4, 1.0)):
        body = []
        for k in order:
            m = M[k]
            name, fam = META[k]
            v, (c0, c1) = m[metric], m["ci"][metric]
            x = lambda t, lo=lo, hi=hi: 100 * (max(lo, min(hi, t)) - lo) / (hi - lo)
            cut = v < lo
            t = tip(
                name,
                [
                    ("F1", f"{m['f1']:.3f}  [{m['ci']['f1'][0]:.3f} to {m['ci']['f1'][1]:.3f}]"),
                    ("PR-AUC", f"{m['pr_auc']:.3f}"),
                    ("Precision", f"{m['precision']:.3f}"),
                    ("Recall", f"{m['recall']:.3f}"),
                    ("False alarms", n(m["fp"])),
                    ("Missed anomalies", n(m["fn"])),
                ],
            )
            body.append(
                f'<div class="lb-row{" is-best" if k in ("pca", BEST) else ""}" tabindex="0" data-tip="{t}">'
                f'<div class="lb-name"><span class="key fam-{fam}"></span>{esc(name)}</div>'
                f'<div class="lb-track">'
                f'<span class="lb-ci fam-{fam}" style="left:{x(c0):.2f}%;width:{max(0.6, x(c1) - x(c0)):.2f}%"></span>'
                f'<span class="lb-dot fam-{fam}{" is-cut" if cut else ""}" style="left:{x(v):.2f}%"></span></div>'
                f'<div class="lb-val num">{v:.3f}</div></div>'
            )
        ticks = "".join(
            f'<span style="left:{100 * (t - lo) / (hi - lo):.2f}%">{t:.1f}</span>'
            for t in [lo + i * 0.1 for i in range(int(round((hi - lo) / 0.1)) + 1)]
        )
        rows.append(
            f'<div class="lb" data-metric="{metric}"{" hidden" if metric != "f1" else ""}>'
            f'{"".join(body)}<div class="lb-axis"><div></div><div class="lb-ticks">{ticks}</div><div></div></div></div>'
        )
    table = "".join(
        f"<tr><td>{esc(META[k][0])}</td><td class=num>{M[k]['f1']:.3f}</td>"
        f"<td class=num>{M[k]['ci']['f1'][0]:.3f} to {M[k]['ci']['f1'][1]:.3f}</td>"
        f"<td class=num>{M[k]['pr_auc']:.3f}</td><td class=num>{M[k]['precision']:.3f}</td>"
        f"<td class=num>{M[k]['recall']:.3f}</td><td class=num>{n(M[k]['fp'])}</td></tr>"
        for k in order
    )
    return f"""
<div class="toggle" role="tablist" aria-label="Metric">
  <button role="tab" aria-selected="true" data-show="f1">F1 at the validation threshold</button>
  <button role="tab" aria-selected="false" data-show="pr_auc">PR-AUC</button>
</div>
{"".join(rows)}
<p class="note">Bars are 95% bootstrap intervals (1,000 resamples of the 172,519 test sessions). LSTM and LogBERT rows are seed 0, whose per-event scores are saved; the README gives 3-seed means, and LogBERT's seeds spread widely ({lb_lo:.3f} to {lb_hi:.3f} for its END variant). Scores below the axis start are pinned to its left edge.</p>
<details><summary>Table</summary><div class="tbl"><table><thead><tr><th>Model</th><th>F1</th><th>95% interval</th><th>PR-AUC</th><th>Precision</th><th>Recall</th><th>False alarms</th></tr></thead><tbody>{table}</tbody></table></div></details>"""


def waffle(key: str, other: str) -> str:
    ov = EV["overlap"][key]
    groups = [
        ("both", ov["both"], "Both catch it", "w-both"),
        ("only_a", ov["only_a"], "Only PCA", "w-pca"),
        ("only_b", ov["only_b"], f"Only {other}", "w-lstm"),
        ("neither", ov["neither"], "Neither", "w-none"),
    ]
    cells = []
    for _key, count, label, cls in groups:
        t = tip(label, [("Test anomalies", n(count)), ("Share", pct(count / ov["anomalies"]))])
        cells.append(
            f'<span class="w {cls}" style="--n:{count}" data-tip="{t}" tabindex="0" aria-label="{esc(label)}: {count}"></span>'
        )
    squares = []
    for _key, count, _label, cls in groups:
        squares.extend([cls] * count)
    svg_cells = []
    cols = 62
    for i, cls in enumerate(squares):
        r, c = divmod(i, cols)
        svg_cells.append(f'<rect class="{cls}" x="{c * 8}" y="{r * 8}" width="6" height="6" rx="1"/>')
    rows_n = math.ceil(len(squares) / cols)
    legend = "".join(
        f'<li><span class="sw {cls}"></span><b class="num">{n(count)}</b> {esc(label)}</li>'
        for _, count, label, cls in groups
    )
    return f"""
<figure class="waffle">
  <svg viewBox="0 0 {cols * 8} {rows_n * 8}" role="img" aria-label="{ov["anomalies"]} test anomalies, one square each: {ov["both"]} caught by both models, {ov["only_a"]} only by PCA, {ov["only_b"]} only by {esc(other)}, {ov["neither"]} by neither.">{"".join(svg_cells)}</svg>
  <ul class="legend">{legend}</ul>
</figure>
<div class="hit-strip">{"".join(cells)}</div>"""


def gap_bars() -> str:
    rows = [
        ("pca", BASE["leakage_gap"]["pca"]["adjusted_gap_points"]),
        ("iforest", BASE["leakage_gap"]["iforest"]["adjusted_gap_points"]),
        ("lightgbm", BASE["leakage_gap"]["lightgbm"]["adjusted_gap_points"]),
        ("deeplog_topg", LSTM["deeplog"]["leakage_gap"]["adjusted_gap_points"]),
        ("deeplog_end_topg", LSTM["deeplog_end"]["leakage_gap"]["adjusted_gap_points"]),
        ("deeplog_end_logprob", LSTM["deeplog_end"]["leakage_gap"]["nll"]["adjusted_gap_points"]),
        ("deeplog_end_tuned_logprob", LSTM["deeplog_end_tuned"]["leakage_gap"]["nll"]["adjusted_gap_points"]),
        ("logbert_topg", LOGBERT["logbert"]["leakage_gap"]["adjusted_gap_points"]),
        ("logbert_end_logprob", LOGBERT["logbert_end"]["leakage_gap"]["nll"]["adjusted_gap_points"]),
    ]
    lo, hi = -6.0, 10.0
    zero = 100 * (0 - lo) / (hi - lo)
    out = []
    for k, g in rows:
        name, fam = META[k]
        left = 100 * (min(g, 0) - lo) / (hi - lo)
        width = 100 * abs(g) / (hi - lo)
        t = tip(name, [("Random-split gain", f"{g:+.1f} F1 points"), ("At the chronological anomaly rate", "yes")])
        out.append(
            f'<div class="gb-row" tabindex="0" data-tip="{t}"><div class="lb-name"><span class="key fam-{fam}"></span>{esc(name)}</div>'
            f'<div class="gb-track"><span class="gb-zero" style="left:{zero:.2f}%"></span>'
            f'<span class="gb-bar fam-{fam}{" neg" if g < 0 else ""}" style="left:{left:.2f}%;width:{max(width, 0.5):.2f}%"></span></div>'
            f'<div class="lb-val num">{g:+.1f}</div></div>'
        )
    ticks = "".join(f'<span style="left:{100 * (t - lo) / (hi - lo):.2f}%">{t:+d}</span>' for t in range(-6, 11, 2))
    return f'<div class="gb">{"".join(out)}<div class="lb-axis"><div></div><div class="lb-ticks">{ticks}</div><div></div></div></div>'


def unseen_dumbbell() -> str:
    b, lstm = BASE["results"]["chrono"], LSTM
    rows = [
        ("pca", b["pca"]["f1"], b["pca"]["unseen_only"]["f1"]),
        ("lightgbm", b["lightgbm"]["f1"], b["lightgbm"]["unseen_only"]["f1"]),
        ("iforest", b["iforest"]["f1"], b["iforest"]["unseen_only"]["f1"]),
        ("seq_lookup", b["seq_lookup"]["f1"], b["seq_lookup"]["unseen_only"]["f1"]),
        (
            "deeplog_topg",
            lstm["deeplog"]["results"]["chrono"]["summary"]["f1"]["mean"],
            lstm["deeplog"]["results"]["chrono"]["summary"]["unseen_f1"]["mean"],
        ),
        (
            "deeplog_end_tuned_logprob",
            lstm["deeplog_end_tuned"]["results"]["chrono"]["summary"]["nll_f1"]["mean"],
            lstm["deeplog_end_tuned"]["results"]["chrono"]["summary"]["nll_unseen_f1"]["mean"],
        ),
        (
            "logbert_topg",
            LOGBERT["logbert"]["results"]["chrono"]["summary"]["f1"]["mean"],
            LOGBERT["logbert"]["results"]["chrono"]["summary"]["unseen_f1"]["mean"],
        ),
        (
            "logbert_end_logprob",
            LOGBERT["logbert_end"]["results"]["chrono"]["summary"]["nll_f1"]["mean"],
            LOGBERT["logbert_end"]["results"]["chrono"]["summary"]["nll_unseen_f1"]["mean"],
        ),
    ]
    lo, hi = 0.5, 1.0
    x = lambda v: 100 * (max(lo, min(hi, v)) - lo) / (hi - lo)
    out = []
    for k, all_f1, un in rows:
        name, fam = META[k]
        a, u = x(all_f1), x(un)
        t = tip(
            name,
            [
                ("F1, all test sessions", f"{all_f1:.3f}"),
                ("F1, never-seen sequences", f"{un:.3f}"),
                ("Change", f"{un - all_f1:+.3f}"),
            ],
        )
        out.append(
            f'<div class="lb-row" tabindex="0" data-tip="{t}"><div class="lb-name"><span class="key fam-{fam}"></span>{esc(name)}</div>'
            f'<div class="lb-track"><span class="db-line" style="left:{min(a, u):.2f}%;width:{abs(a - u):.2f}%"></span>'
            f'<span class="db-all" style="left:{a:.2f}%"></span><span class="lb-dot fam-{fam}" style="left:{u:.2f}%"></span></div>'
            f'<div class="lb-val num">{un:.3f}</div></div>'
        )
    ticks = "".join(
        f'<span style="left:{100 * (t - lo) / (hi - lo):.2f}%">{t:.1f}</span>' for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    )
    return (
        f'<div class="lb">{"".join(out)}<div class="lb-axis"><div></div><div class="lb-ticks">{ticks}</div><div></div></div></div>'
        '<ul class="legend inline"><li><span class="sw ring"></span>F1 on every test session</li><li><span class="sw dot"></span>F1 on the 1,699 never-seen sequences</li></ul>'
    )


def alerts_bars() -> str:
    keys = ["pca", "lightgbm", "iforest", "seq_lookup", "deeplog_topg", BEST]
    per = ops["per_model"]
    hi = max(per[k]["alerts_per_hour"] for k in keys) * 1.08
    out = []
    for k in keys:
        name, fam = META[k]
        a, f = per[k]["alerts_per_hour"], per[k]["false_alarms_per_hour"]
        tpw, fpw = 100 * (a - f) / hi, 100 * f / hi
        t = tip(
            name,
            [
                ("Alerts per hour", n(a, 1)),
                ("of which false", n(f, 1)),
                ("False alarms per 1,000 normal sessions", n(per[k]["false_alarms_per_1000_normal"], 2)),
            ],
        )
        out.append(
            f'<div class="lb-row" tabindex="0" data-tip="{t}"><div class="lb-name"><span class="key fam-{fam}"></span>{esc(name)}</div>'
            f'<div class="st-track"><span class="st-true fam-{fam}" style="width:{tpw:.2f}%"></span>'
            f'<span class="st-false fam-{fam}" style="width:{fpw:.2f}%"></span></div>'
            f'<div class="lb-val num">{a:,.0f}</div></div>'
        )
    return (
        f'<div class="lb">{"".join(out)}</div>'
        '<ul class="legend inline"><li><span class="sw solid"></span>Alerts on real anomalies</li><li><span class="sw hatch"></span>False alarms</li></ul>'
    )


def timeline(W: int = 816, H: int = 290, R: int = 140, cls: str = "desk", every: int = 1) -> str:
    ph = ops["per_hour"]
    hours = sorted(ph["_sessions"])
    # The log ends a few minutes into its last hour; that sliver would read as a collapse.
    typical = sorted(ph["_sessions"].values())[len(hours) // 2]
    hours = [h for h in hours if ph["_sessions"][h] >= 0.25 * typical]
    lab = [ph["_labelled_anomalies"].get(h, 0) for h in hours]
    series = {
        "pca": [ph["pca"]["tp"].get(h, 0) + ph["pca"]["fp"].get(h, 0) for h in hours],
        BEST: [ph[BEST]["tp"].get(h, 0) + ph[BEST]["fp"].get(h, 0) for h in hours],
    }
    L, T, B = 48, 14, 30
    ymax = max(max(lab), *(max(v) for v in series.values())) * 1.1
    step = 10 ** math.floor(math.log10(ymax / 4))
    tick = max(step, round(ymax / 4 / step) * step)
    X = lambda i: L + (W - L - R) * (i / max(1, len(hours) - 1))
    Y = lambda v: T + (H - T - B) * (1 - v / ymax)
    grid = "".join(
        f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text class="tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{int(v):,}</text>'
        for v in [tick * i for i in range(0, int(ymax // tick) + 1)]
    )
    xl = "".join(
        f'<text class="tick" x="{X(i):.1f}" y="{H - 8}" text-anchor="middle">{datetime.fromisoformat(h).strftime("%H:00")}</text>'
        for i, h in enumerate(hours)
        if i % every == 0
    )

    def path(vals):
        return "M" + " L".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))

    lines = [f'<path class="ln ln-label" d="{path(lab)}"/>']
    ends = [("Labelled anomalies", lab[-1], "ln-label")]
    for k, vals in series.items():
        fam = META[k][1]
        lines.append(f'<path class="ln fam-{fam}" d="{path(vals)}"/>')
        lines.append(
            "".join(f'<circle class="pt fam-{fam}" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4"/>' for i, v in enumerate(vals))
        )
        ends.append(("PCA alerts" if k == "pca" else "LSTM alerts", vals[-1], f"fam-{fam}"))
    # Direct end labels, spaced so they never overlap.
    ends.sort(key=lambda e: Y(e[1]))
    placed, last = [], -99
    for label, v, _cls in ends:
        y = max(Y(v) + 4, last + 15)
        placed.append(f'<text class="endlab" x="{W - R + 8}" y="{y:.1f}">{esc(label)}</text>')
        last = y
    hover = "".join(
        f'<rect class="hov" x="{X(i) - (W - L - R) / max(1, len(hours) - 1) / 2:.1f}" y="{T}" width="{(W - L - R) / max(1, len(hours) - 1):.1f}" height="{H - T - B}" '
        f'data-tip="{tip(datetime.fromisoformat(h).strftime("11 Nov 2008, %H:00"), [("Labelled anomalies", n(lab[i])), ("PCA alerts", n(series["pca"][i])), ("LSTM alerts", n(series[BEST][i])), ("Sessions starting", n(ph["_sessions"][h]))])}" tabindex="0"/>'
        for i, h in enumerate(hours)
    )
    return f'<svg class="chart {cls}" viewBox="0 0 {W} {H}" role="img" aria-label="Alerts per hour in the test period against labelled anomalies">{grid}{xl}{"".join(lines)}{"".join(placed)}{hover}</svg>'


def latency_chart() -> str:
    keys = ["pca", "lightgbm", "logbert_end_logprob", "deeplog_topg", BEST]
    lo, hi = math.log10(1), math.log10(48 * 3600)
    x = lambda s: 100 * (math.log10(max(1, s)) - lo) / (hi - lo)
    out = []
    for k in keys:
        if k not in lat:
            continue
        name, fam = META[k]
        s = lat[k]["seconds"]
        t = tip(
            name,
            [
                ("Median time to alert", dur(s["p50"])),
                ("10th to 90th percentile", f"{dur(s['p10'])} to {dur(s['p90'])}"),
                ("Alert within a minute", pct(lat[k]["within_1_minute"], 0)),
                ("Median events seen", n(lat[k]["events"]["p50"])),
            ],
        )
        out.append(
            f'<div class="lb-row" tabindex="0" data-tip="{t}"><div class="lb-name"><span class="key fam-{fam}"></span>{esc(name)}</div>'
            f'<div class="lb-track"><span class="lb-ci fam-{fam}" style="left:{x(s["p10"]):.2f}%;width:{max(0.8, x(s["p90"]) - x(s["p10"])):.2f}%"></span>'
            f'<span class="lb-dot fam-{fam}" style="left:{x(s["p50"]):.2f}%"></span></div>'
            f'<div class="lb-val num">{dur(s["p50"])}</div></div>'
        )
    marks = [(1, "1 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"), (6 * 3600, "6 h"), (24 * 3600, "24 h")]
    ticks = "".join(f'<span style="left:{x(s):.2f}%">{lab}</span>' for s, lab in marks)
    tx = x(tout["timeout_s"])
    return (
        f'<div class="lb lat"><div class="lat-timeout{" flip" if tx > 55 else ""}" style="--x:{tx:.2f}"><span>idle timeout {dur(tout["timeout_s"])}</span></div>'
        f'{"".join(out)}<div class="lb-axis"><div></div><div class="lb-ticks">{ticks}</div><div></div></div></div>'
        '<ul class="legend inline"><li><span class="sw dot"></span>Median time from a session\'s first event to the alert</li><li><span class="sw bar"></span>10th to 90th percentile</li></ul>'
    )


def ablation_chart(W: int = 816, H: int = 300, R: int = 170, cls: str = "desk") -> str:
    rows = ABL["rows"]
    fr = ABL["fractions"]
    L, T, B = 48, 14, 34
    X = lambda f: L + (W - L - R) * (math.log10(f) - math.log10(fr[0])) / (math.log10(fr[-1]) - math.log10(fr[0]))
    lo = 0.5
    Y = lambda v: T + (H - T - B) * (1 - (max(lo, v) - lo) / (1 - lo))
    grid = "".join(
        f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text class="tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>'
        for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    )
    xl = "".join(f'<text class="tick" x="{X(f):.1f}" y="{H - 10}" text-anchor="middle">{f:.0%}</text>' for f in fr)
    names = {"pca": "PCA", "lightgbm": "LightGBM", "iforest": "Isolation Forest", "deeplog_end_logprob": "LSTM + END"}
    fams = {"pca": "count", "lightgbm": "supervised", "iforest": "muted", "deeplog_end_logprob": "sequence"}
    lines, ends = [], []
    for k in ("iforest", "lightgbm", "pca", "deeplog_end_logprob"):
        pts = sorted((r["fraction"], r["f1"], r["train_sessions"]) for r in rows if r["model"] == k)
        band = sorted(
            (r["fraction"], r.get("f1_min", r["f1"]), r.get("f1_max", r["f1"])) for r in rows if r["model"] == k
        )
        if any(lo_ != hi_ for _, lo_, hi_ in band):
            up = " L".join(f"{X(f):.1f},{Y(h):.1f}" for f, _, h in band)
            dn = " L".join(f"{X(f):.1f},{Y(l_):.1f}" for f, l_, _ in reversed(band))
            lines.append(f'<path class="band fam-{fams[k]}" d="M{up} L{dn} Z"/>')
        d = "M" + " L".join(f"{X(f):.1f},{Y(v):.1f}" for f, v, _ in pts)
        lines.append(f'<path class="ln fam-{fams[k]}" d="{d}"/>')
        for f, v, ns in pts:
            rr = next(r for r in rows if r["model"] == k and r["fraction"] == f)
            extra = (
                [("Range over draws", f"{rr['f1_min']:.3f} to {rr['f1_max']:.3f}")]
                if "f1_min" in rr and rr["f1_min"] != rr["f1_max"]
                else []
            )
            t = tip(
                names[k],
                [
                    ("Training sessions", n(ns)),
                    ("Share of training period", f"{f:.0%}"),
                    ("Test F1", f"{v:.3f}"),
                    *extra,
                ],
            )
            lines.append(
                f'<circle class="pt fam-{fams[k]}" cx="{X(f):.1f}" cy="{Y(v):.1f}" r="4"/><circle class="hit" cx="{X(f):.1f}" cy="{Y(v):.1f}" r="12" data-tip="{t}" tabindex="0"/>'
            )
        ends.append((names[k], pts[-1][1], f"fam-{fams[k]}"))
    ends.sort(key=lambda e: Y(e[1]))
    placed, last = [], -99
    for label, v, _cls in ends:
        y = max(Y(v) + 4, last + 15)
        placed.append(
            f'<text class="endlab" x="{W - R + 10}" y="{y:.1f}">{esc(label)} <tspan class="num">{v:.3f}</tspan></text>'
        )
        last = y
    return f'<svg class="chart {cls}" viewBox="0 0 {W} {H}" role="img" aria-label="Test F1 against the share of training sessions used">{grid}{xl}{"".join(lines)}{"".join(placed)}</svg>'


def template_table() -> str:
    lines = {t["event_id"]: t["all_lines"] for t in PARSING["templates"]}
    rows = [t for t in EV["templates"] if t["event_id"] not in ("END",)]
    top_s = max(t["sessions"] for t in rows)
    body = []
    for t in rows:
        rate = t["anomaly_rate"]
        body.append(
            f'<tr><td class="mono id">{esc(t["event_id"])}</td><td class="mono tpl">{esc(t["template"])}</td>'
            f'<td class="num">{n(lines.get(t["event_id"], 0))}</td>'
            f'<td><div class="mini"><span style="width:{100 * t["sessions"] / top_s:.1f}%"></span></div><span class="num">{n(t["sessions"])}</span></td>'
            f'<td><div class="mini rate"><span style="width:{100 * rate:.1f}%"></span></div><span class="num">{pct(rate)}</span></td></tr>'
        )
    return (
        '<div class="tbl tall"><table class="tpl-table"><thead><tr><th>Event</th><th>Template (learned by Drain3)</th><th>Lines</th>'
        "<th>Sessions containing it</th><th>Of those, anomalous</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def error_list(model: str, kind: str, label: str) -> str:
    rows = EV["errors"][model][kind][:5]
    items = "".join(
        f'<li><span class="mono">{esc(r["template"])}</span><span class="num lift">{">100" if r["lift"] > 100 else f"{r['lift']:.1f}"}x</span>'
        f'<span class="sub">in {pct(r["share"], 0)} of these sessions vs {pct(r["reference_share"], 1)} of {label}</span></li>'
        for r in rows
        if r["lift"]
    )
    return f'<ol class="errs">{items}</ol>'


def pipeline_ribbon() -> str:
    p = PIPE
    stages = [
        ("Raw log", n(p["raw_lines"]), "lines, 38.7 hours of a 200+ node Hadoop cluster"),
        ("Bronze", n(p["quarantine_rows"]), "lines quarantined; raw = bronze + quarantine"),
        (
            "Silver",
            str(p["templates"]),
            f"templates, {pct(p['grouping_accuracy'], 2)} grouping accuracy vs LogHub's ground truth",
        ),
        ("Gold", n(p["sessions"]), f"block sessions, only {n(p['distinct_sequences'])} distinct sequences"),
        ("Checks", f"{p['checks_passed']}/{p['checks_total']}", "pipeline checks passed on the full data"),
    ]
    return (
        '<ol class="ribbon">'
        + "".join(
            f'<li><span class="stage mono">{esc(a)}</span><b class="num">{b}</b><span class="sub">{esc(c)}</span></li>'
            for a, b, c in stages
        )
        + "</ol>"
    )


def censoring() -> str:
    """How the end of the log cuts the test period short."""
    tm = {t["event_id"]: t for t in EV["templates"]}
    ntr, nte = PIPE["per_split"]["train"]["sessions"], PIPE["per_split"]["test"]["sessions"]
    picks = [
        ("T05", "Deleting block"),
        ("T07", "Served block"),
        ("T08", "Got exception while serving"),
        ("T10", "Verification succeeded"),
    ]
    out = []
    for e, label in picks:
        if e not in tm:
            continue
        a, b = tm[e]["train_sessions"] / ntr, tm[e]["test_sessions"] / nte
        t = tip(
            label,
            [
                ("Training sessions containing it", pct(a)),
                ("Test sessions containing it", pct(b)),
                ("Template", tm[e]["template"]),
            ],
        )
        out.append(
            f'<div class="cz-row" tabindex="0" data-tip="{t}"><div class="lb-name mono">{esc(label)}</div>'
            f'<div class="cz-bars"><span class="cz-a" style="width:{100 * a:.1f}%"></span><span class="cz-b" style="width:{100 * b:.1f}%"></span></div>'
            f'<div class="cz-val num">{pct(a, 0)} <span>→</span> {pct(b, 0)}</div></div>'
        )
    return (
        '<div class="cz">'
        + "".join(out)
        + '</div><ul class="legend inline"><li><span class="sw cz-a"></span>Training sessions</li>'
        '<li><span class="sw cz-b"></span>Test sessions</li></ul>'
    )


def bench_bars() -> str:
    b = PIPE["matching_benchmark"]
    labels = {"regex": "Spark SQL regex", "udf": "Drain3 in a pandas UDF", "dict": "Lookup join"}
    hi = max(b[k]["seconds"] for k in labels) * 1.1
    return (
        '<div class="lb small">'
        + "".join(
            f'<div class="lb-row" tabindex="0" data-tip="{tip(labels[k], [("Seconds for 11.2M lines", str(b[k]["seconds"])), ("Lines per second", n(b[k]["lines_per_s"]))])}">'
            f'<div class="lb-name">{labels[k]}</div><div class="st-track"><span class="st-true fam-neutral" style="width:{100 * b[k]["seconds"] / hi:.1f}%"></span></div>'
            f'<div class="lb-val num">{b[k]["seconds"]:.0f} s</div></div>'
            for k in ("regex", "udf", "dict")
        )
        + "</div>"
    )


def hero_tape() -> str:
    """A real test session the LSTM caught, drawn as its event sequence."""
    cands = [s for s in DRILL["sessions"] if s["group"] == "pca_missed_lstm_caught" and s["trigger"] is not None]
    cands = cands or [s for s in DRILL["sessions"] if s["group"] == "caught_by_lstm" and s["trigger"] is not None]
    s = min(cands, key=lambda c: c["n_events"])
    names = DRILL["templates"]
    chips = []
    for i, (e, sc) in enumerate(zip(s["events"], s["surprise"])):
        cls = "chip trig" if i == s["trigger"] else "chip"
        t = tip(
            f"{e}  {'(fires here)' if i == s['trigger'] else ''}".strip(),
            [("Template", names.get(e, e)), ("Surprise (-log p)", f"{sc:.2f}")],
        )
        chips.append(
            f'<span class="{cls}" style="--s:{min(1, sc / 8):.3f}" data-tip="{t}" tabindex="0">{esc(e)}</span>'
        )
    return (
        f'<div class="tape" aria-label="Event sequence of test session {esc(s["block_id"])}">{"".join(chips)}</div>'
        f'<p class="tape-cap mono">{esc(s["block_id"])} · labelled anomalous · PCA missed it · the LSTM fired at event {s["trigger"] + 1} of {len(s["events"])}</p>'
    )


# ---------------------------------------------------------------- BGL --------

BGL_SCHEMES = {
    "bgl_1h": "1-hour windows",
    "bgl_20ev": "20-line windows",
    "bgl_20ev_allfit": "20-line windows, parser fitted on the whole log",
}


def load_any(name: str) -> dict | None:
    path = DATA / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


BGL = {s: {k: load_any(f"{s}_{k}") for k in ("baselines", "lstm", "parsing", "parse_eval")} for s in BGL_SCHEMES}
BGL_DRIFT = load_any("bgl_drift")
BGL_MODELS = [
    ("warn_rule", "Any FATAL or FAILURE line", "naive"),
    ("pca", "PCA, Xu et al. 2009", "count"),
    ("iforest", "Isolation Forest", "count"),
    ("lightgbm", "LightGBM (sees labels)", "supervised"),
    ("deeplog", "DeepLog LSTM, log-prob", "sequence"),
]


def bgl_scores(scheme: str, model: str) -> tuple[float, float] | None:
    """(chronological F1, random-split F1) for one model on one scheme."""
    d = BGL[scheme]
    if model == "deeplog":
        if not d["lstm"] or "deeplog" not in d["lstm"]:
            return None
        r = d["lstm"]["deeplog"]["results"]
        return r["chrono"]["summary"]["nll_f1"]["mean"], r["random"]["summary"]["nll_f1"]["mean"]
    if not d["baselines"]:
        return None
    r = d["baselines"]["results"]
    return r["chrono"][model]["f1"], r["random"][model]["f1"]


def bgl_grid() -> str:
    head = "".join(f'<div class="bg-h">{esc(BGL_SCHEMES[s])}</div>' for s in BGL_SCHEMES)
    rows = []
    for key, name, fam in BGL_MODELS:
        cells = []
        for s in BGL_SCHEMES:
            sc = bgl_scores(s, key)
            if sc is None:
                cells.append(
                    f'<div class="bg-c" data-scheme="{esc(BGL_SCHEMES[s])}"><span class="muted">not run</span></div>'
                )
                continue
            c, r = sc
            lo, hi = 100 * min(c, r), 100 * max(c, r)
            t = tip(
                f"{name}, {BGL_SCHEMES[s]}",
                [
                    ("F1, time-ordered split", f"{c:.3f}"),
                    ("F1, random split", f"{r:.3f}"),
                    ("Random minus time-ordered", f"{(r - c) * 100:+.1f} points"),
                ],
            )
            cells.append(
                f'<div class="bg-c" tabindex="0" data-scheme="{esc(BGL_SCHEMES[s])}" data-tip="{t}"><div class="bg-track">'
                f'<span class="db-line" style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></span>'
                f'<span class="db-all" style="left:{100 * r:.1f}%"></span>'
                f'<span class="lb-dot fam-{fam}" style="left:{100 * c:.1f}%"></span></div>'
                f'<span class="num bg-v">{c:.3f}</span></div>'
            )
        rows.append(f'<div class="bg-n"><span class="key fam-{fam}"></span>{esc(name)}</div>{"".join(cells)}')
    ticks = "".join(f'<span style="left:{v * 100:.0f}%">{v:.1f}</span>' for v in (0, 0.5, 1.0))
    axis = '<div class="bg-n"></div>' + "".join(
        f'<div class="bg-c"><div class="lb-ticks">{ticks}</div></div>' for _ in BGL_SCHEMES
    )
    return (
        f'<div class="bg"><div class="bg-n"></div>{head}{"".join(rows)}{axis}</div>'
        '<ul class="legend inline"><li><span class="sw dot"></span>F1 on a time-ordered split</li><li><span class="sw ring"></span>F1 on a random split</li></ul>'
    )


def bgl_categories() -> str:
    if not BGL_DRIFT:
        return ""
    d = BGL_DRIFT["bgl_20ev"]
    cats = [c for c in d["categories"]][:10]
    tot = d["alert_lines"]
    head = "<tr><th>Alert category</th><th>Training period</th><th>Validation</th><th>Test period</th></tr>"
    body = []
    for c in cats:
        cells = []
        for p in ("train", "val", "test"):
            share = c[p] / max(1, tot[p])
            cells.append(
                f'<td><div class="mini rate"><span style="width:{100 * share:.1f}%"></span></div><span class="num">{pct(share, 0) if c[p] else "none"}</span></td>'
            )
        flag = ' <span class="tag">new after training</span>' if c["train"] == 0 and c["test"] > 0 else ""
        body.append(f'<tr><td class="mono">{esc(c["alert"])}{flag}</td>{"".join(cells)}</tr>')
    return f'<div class="tbl"><table>{head}<tbody>{"".join(body)}</tbody></table></div>'


def bgl_unk() -> str:
    if not BGL_DRIFT:
        return ""
    out = []
    for s in ("bgl_1h", "bgl_20ev"):
        u = BGL_DRIFT[s]["unk_rate_by_period"]
        pe = BGL[s]["parse_eval"]
        for p, label in (("train", "training"), ("val", "validation"), ("test", "test")):
            v = u.get(p, 0)
            ga = pe["by_period"][p]["grouping_accuracy"] if pe else None
            t = tip(
                f"{BGL_SCHEMES[s]}, {label} period",
                [
                    ("Lines the parser cannot name", pct(v)),
                    ("Grouping accuracy vs Loghub-2.0", pct(ga) if ga is not None else "n/a"),
                ],
            )
            out.append(
                f'<div class="lb-row" tabindex="0" data-tip="{t}"><div class="lb-name">{esc(BGL_SCHEMES[s])} <span class="muted">· {label}</span></div>'
                f'<div class="st-track"><span class="st-true fam-neutral" style="width:{max(0.4, 100 * v):.1f}%"></span></div>'
                f'<div class="lb-val num">{pct(v, 0)}</div></div>'
            )
    return f'<div class="lb">{"".join(out)}</div>'


def bgl_recipe() -> str:
    """LightGBM on 20-line windows, from the honest setup to the benchmark recipe."""
    try:
        steps = [
            (
                "Parser fitted on training data, time-ordered split",
                BGL["bgl_20ev"]["baselines"]["results"]["chrono"]["lightgbm"]["f1"],
            ),
            (
                "Parser fitted on training data, random split",
                BGL["bgl_20ev"]["baselines"]["results"]["random"]["lightgbm"]["f1"],
            ),
            (
                "Parser fitted on the whole log, random split",
                BGL["bgl_20ev_allfit"]["baselines"]["results"]["random"]["lightgbm"]["f1"],
            ),
        ]
    except (TypeError, KeyError):
        return ""
    out = "".join(
        f'<div class="lb-row" tabindex="0" data-tip="{tip(label, [("LightGBM test F1", f"{v:.3f}")])}"><div class="lb-name">{esc(label)}</div>'
        f'<div class="st-track"><span class="st-true fam-supervised" style="width:{100 * v:.1f}%"></span></div>'
        f'<div class="lb-val num">{v:.3f}</div></div>'
        for label, v in steps
    )
    return f'<div class="lb recipe">{out}</div>'


def beyond() -> str:
    """Two links under the hero to the sections that go past HDFS."""
    out = []
    if BGL_DRIFT and BGL["bgl_1h"]["baselines"]:
        r = BGL["bgl_1h"]["baselines"]["results"]["chrono"]
        best_model = max(v["f1"] for k, v in r.items() if k != "warn_rule")
        out.append(
            f'<a href="#bgl"><span class="mono">06 / BGL</span>On a supercomputer log, a one-line rule (any FATAL or FAILURE line) scores F1 <b class="num">{r["warn_rule"]["f1"]:.3f}</b> on later hourly windows; the best model reaches {best_model:.3f}.</a>'
        )
    full = next((x for x in (SCALE["thunderbird_scale"] or {}).get("runs", []) if x["fraction"] == 1.0), None)
    if full:
        out.append(
            f'<a href="#scale"><span class="mono">07 / Scale</span>The whole pipeline runs on all <b class="num">{full["lines"] / 1e6:,.0f}M</b> Thunderbird lines ({human_bytes(full["input_bytes"])}) in {full["timings"]["total_s"] / 3600:.1f} hours on one laptop, and parsing is {pct((full["timings"]["fit_s"] + full["timings"]["silver_s"]) / full["timings"]["total_s"], 0)} of it.</a>'
        )
    live = load_any("hdfs_stream")
    if live and all(live["checks"].values()):
        rows = {(r["model"], r["timeout_s"]): r for r in live["results"]}
        main = max(live["meta"]["timeouts_s"])
        two_h = rows.get(("pca", 7200))
        anomalies = rows[("pca", -1)]["tp"] + rows[("pca", -1)]["fn"]
        if two_h:
            out.append(
                f'<a href="#live"><span class="mono">08 / Live</span>Replayed live, PCA with its {dur(main)} idle timeout catches <b class="num">{n(rows[("pca", main)]["caught_before_log_end"])}</b> anomalies before the test period ends; a 2-hour timeout catches {pct(two_h["caught_before_log_end"] / anomalies, 0)} of anomalies in time at F1 {two_h["f1"]:.3f}.</a>'
            )
    return f'<div class="beyond">{"".join(out)}</div>' if out else ""


def bgl_section() -> str:
    if not BGL_DRIFT or not BGL["bgl_20ev"]["baselines"]:
        return ""
    d20 = BGL_DRIFT["bgl_20ev"]
    lgb = BGL["bgl_20ev"]["baselines"]["results"]
    allfit_r = (
        BGL["bgl_20ev_allfit"]["baselines"]["results"]["random"]["lightgbm"]["f1"]
        if BGL["bgl_20ev_allfit"]["baselines"]
        else None
    )
    warn = lgb["chrono"]["warn_rule"]["f1"]
    top_train = d20["categories"][0]
    return f"""
<section id="bgl" class="sec">
  <div class="sec-head"><span class="idx mono">06</span><h2>Does it hold on another system?</h2>
  <p>Not on BGL, 4.7M lines from a Blue Gene/L supercomputer over 215 days, and the reason is time rather than any model. The failures change: {pct(d20["test_alert_share_unseen_categories"], 0)} of test-period alert lines belong to categories that never occur in training. Under a time-ordered split, a one-line rule (flag any FATAL or FAILURE line) beats every model.</p></div>
  <div class="sec-body">
    <h3>Every model, both ways of cutting the log into windows</h3>
    {bgl_grid()}
    <p class="note">BGL has no natural sessions, so the log is cut into 1-hour windows or 20-line windows; a window is anomalous if any line in it carries an alert tag. Each scheme has its own split and its own parser, fitted only on its training period. LSTM rows are 3-seed means. On 20-line windows the rule scores {warn:.3f}; every model falls below it once the test data comes from later months.</p>
    <h3>The benchmark recipe, one step at a time</h3>
    {bgl_recipe()}
    <p class="note">The same supervised model on the same 20-line windows. Shuffling the windows lets it train on the failures it will be tested on; fitting the parser on the whole log also hands it the test period's vocabulary.{f" Together they turn {lgb['chrono']['lightgbm']['f1']:.3f} into {allfit_r:.3f}, the kind of number published BGL results report." if allfit_r else ""}</p>
    <h3>The failures change</h3>
    {bgl_categories()}
    <p class="note">Share of each period's alert lines, on the 20-line scheme's split. {esc(top_train["alert"])} alone is {pct(top_train["train"] / max(1, d20["alert_lines"]["train"]), 0)} of the training period's alerts and almost disappears afterwards.</p>
    <h3>So does the vocabulary</h3>
    {bgl_unk()}
    <p class="note">Share of lines that match no template learned on the training period. On its own training period the 20-line parser's grouping accuracy against Loghub-2.0's ground truth is {pct(BGL["bgl_20ev"]["parse_eval"]["by_period"]["train"]["grouping_accuracy"], 0)}; on the test period it is {pct(BGL["bgl_20ev"]["parse_eval"]["by_period"]["test"]["grouping_accuracy"], 0)}, because whole new kinds of message appear later in the log and an unknown line can never be grouped correctly.</p>
  </div>
</section>"""


# -------------------------------------------------------------- stream -------

STREAM_R = load_any("hdfs_stream")
LIVE_NAV = '<a href="#live">Live</a>' if STREAM_R and all(STREAM_R["checks"].values()) else ""


def t_label(t: int) -> str:
    return {0: "every event", -1: "end of log"}.get(t, dur(t))


def stream_table() -> str:
    rows = {(r["model"], r["timeout_s"]): r for r in STREAM_R["results"]}
    main = max(STREAM_R["meta"]["timeouts_s"])
    anomalies = rows[("pca", -1)]["tp"] + rows[("pca", -1)]["fn"]
    order = [("deeplog", 0)] + [(m, t) for m in ("deeplog_end", "pca") for t in STREAM_R["meta"]["timeouts_s"]]
    names = {
        "deeplog": ("deeplog_topg", "DeepLog, top-g"),
        "deeplog_end": (BEST, "LSTM + END, tuned"),
        "pca": ("pca", "PCA"),
    }
    body = []
    for m, t in order:
        r = rows[(m, t)]
        key, label = names[m]
        fam = META[key][1]
        early = r["caught_before_log_end"] / anomalies
        med = r["latency_s"]["p50"] if r["latency_s"] else None
        tp = tip(
            f"{label}, {t_label(t)}",
            [
                ("F1", f"{r['f1']:.3f}"),
                ("Precision", f"{r['precision']:.3f}"),
                ("Recall", f"{r['recall']:.3f}"),
                ("Anomalies caught before the log ended", f"{n(r['caught_before_log_end'])} of {n(anomalies)}"),
                ("False alarms per hour", n(r["false_alarms_per_hour"], 1)),
                ("Median time to alert", dur(med) if med is not None else "none"),
            ],
        )
        body.append(
            f'<tr tabindex="0" data-tip="{tp}"{" class=is-main" if t in (0, main) else ""}><td><span class="key fam-{fam}"></span>{esc(label)}</td><td class="num">{t_label(t)}</td>'
            f'<td class="num">{r["f1"]:.3f}</td>'
            f'<td class="bar-cell"><span class="mini"><span class="fam-{fam}" style="width:{100 * early:.1f}%"></span></span><span class="num">{pct(early, 0)}</span></td>'
            f'<td class="num">{dur(med) if med is not None else "none"}</td><td class="num">{n(r["false_alarms_per_hour"], 1)}</td></tr>'
        )
    return (
        '<div class="tbl"><table class="stream"><thead><tr><th>Detector</th><th class="num">Idle timeout</th><th class="num">F1</th>'
        '<th>Caught before the log ended</th><th class="num">Median time to alert</th><th class="num">Live false alarms per hour</th></tr></thead><tbody>'
        + "".join(body)
        + "</tbody></table></div>"
    )


def stream_section() -> str:
    if not STREAM_R or not all(STREAM_R["checks"].values()):
        return ""
    pr = STREAM_R["processing"]
    rows = {(r["model"], r["timeout_s"]): r for r in STREAM_R["results"]}
    main = max(STREAM_R["meta"]["timeouts_s"])
    anomalies = rows[("pca", -1)]["tp"] + rows[("pca", -1)]["fn"]
    dl, pca_main = rows[("deeplog", 0)], rows[("pca", main)]
    best_short = max((rows[("pca", t)] for t in STREAM_R["meta"]["timeouts_s"] if t != main), key=lambda r: r["f1"])
    return f"""
<section id="live" class="sec">
  <div class="sec-head"><span class="idx mono">08</span><h2>What happens when it runs live?</h2>
  <p>The {n(pr["lines_replayed"])} raw lines of the {pr["log_hours"]:.1f}-hour test period, replayed through Spark Structured Streaming with the same parser and templates, take {pr["wall_s"] / 60:.0f} minutes on the laptop, {pr["speedup_vs_real_time"]:.1f} times faster than the log was written. At the end of the log every DeepLog and PCA verdict matches the offline run, and the END LSTM differs only on {STREAM_R["agreement_with_offline"]["deeplog_end"]["disagree"]} sessions that sit exactly on its threshold. What changes is when the verdicts arrive: with the {dur(main)} idle timeout, PCA catches {n(pca_main["caught_before_log_end"])} of the {n(anomalies)} anomalies before the log ends; with a {dur(best_short["timeout_s"])} timeout it catches {n(best_short["caught_before_log_end"])} at F1 {best_short["f1"]:.3f}.</p></div>
  <div class="sec-body">
    <h3>Every detector at every idle timeout, in log time</h3>
    {stream_table()}
    <p class="note">A block closes after its idle timeout of silence, and the count model and the END event judge it then; DeepLog judges each event as it arrives, so it needs no timeout. "Before the log ended" counts alerts dated before the last line of the test period. F1 is over all {n(rows[("pca", -1)]["sessions"])} test sessions; at short timeouts it covers each block as it stood when it first went quiet. DeepLog fires a median {dur(dl["latency_s"]["p50"])} after an anomalous block's first event.</p>
    <p class="note">Each micro-batch carries {pr["log_seconds_per_batch"] // 60} minutes of log and took a median {pr["batch_ms"]["p50"] / 1000:.0f} s (90th percentile {pr["batch_ms"]["p90"] / 1000:.0f} s) across {pr["batches"]} batches, so the same job would keep up with the live log with room to spare. Per-block state (recent events, counts, verdicts so far) lives in Spark's state store, and an event-time watermark decides when a quiet block has timed out.</p>
  </div>
</section>"""


# --------------------------------------------------------------- scale -------

SCALE = {k: load_any(k) for k in ("hdfs_scale", "hdfs_scale_bind", "hdfs_pandas", "thunderbird_scale")}
STAGES = [
    ("bronze_s", "Read and split"),
    ("fit_s", "Learn templates"),
    ("silver_s", "Tag templates"),
    ("gold_s", "Build sessions"),
]


def human_bytes(b: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if b < 1000 or unit == "GB":  # decimal units, as the README and LogHub quote sizes
            return f"{b:,.0f} {unit}" if unit in ("B", "KB") else f"{b:,.1f} {unit}"
        b /= 1000
    return f"{b:.1f} GB"


def lines_label(n: int) -> str:
    return f"{n / 1e6:,.1f}M lines" if n >= 1e6 else f"{n / 1e3:,.0f}K lines"


def spark_vs_pandas() -> str:
    sp = {r["fraction"]: r for r in (SCALE["hdfs_scale"] or {}).get("runs", [])}
    pd_ = {r["fraction"]: r for r in (SCALE["hdfs_pandas"] or {}).get("runs", [])}
    fr = sorted(set(sp) & set(pd_))
    if not fr:
        return ""
    hi = max(max(sp[f]["timings"]["total_s"], pd_[f]["timings"]["total_s"]) for f in fr) * 1.05
    out = []
    for f in fr:
        a, b = sp[f], pd_[f]
        for eng, r, cls in (("Spark", a, "fam-count"), ("pandas", b, "fam-naive")):
            t = r["timings"]["total_s"]
            tp = tip(
                f"{eng}, {lines_label(r['lines'])}",
                [
                    ("Seconds, end to end", f"{t:,.1f}"),
                    ("Lines per second", n(r["lines_per_s"])),
                    *([("Peak memory", f"{r['peak_memory_mb']:,} MB")] if r.get("peak_memory_mb") else []),
                ],
            )
            out.append(
                f'<div class="lb-row" tabindex="0" data-tip="{tp}"><div class="lb-name">{"<b>" + lines_label(r["lines"]) + "</b> " if eng == "Spark" else ""}<span class="muted">{eng}</span></div>'
                f'<div class="st-track"><span class="st-true {cls}" style="width:{max(0.4, 100 * t / hi):.1f}%"></span></div>'
                f'<div class="lb-val num">{t:,.0f} s</div></div>'
            )
    return f'<div class="lb sp">{"".join(out)}</div>'


def duration(sec: float) -> str:
    if sec < 120:
        return f"{sec:,.0f} s"
    return f"{sec / 60:,.1f} min" if sec < 7200 else f"{sec / 3600:,.1f} h"


def stage_bars() -> str:
    runs = []
    if SCALE["hdfs_scale"]:
        runs += [("HDFS", r) for r in SCALE["hdfs_scale"]["runs"] if r["fraction"] == 1.0]
    if SCALE["thunderbird_scale"]:
        runs += [("Thunderbird", r) for r in SCALE["thunderbird_scale"]["runs"]]
    if not runs:
        return ""
    # Each bar is its own run's time split into stages: the full Thunderbird run is 45x the
    # HDFS one, so one shared scale would leave every other bar a sliver.
    out = []
    for name, r in runs:
        segs = []
        for i, (k, label) in enumerate(STAGES):
            v = r["timings"].get(k, 0)
            if v / r["timings"]["total_s"] < 0.005:
                continue
            segs.append(
                f'<span class="stg s{i}" style="flex:{v} 1 0" data-tip="{tip(f"{name}, {lines_label(r['lines'])}: {label}", [("Seconds", f"{v:,.1f}"), ("Share of the run", pct(v / r["timings"]["total_s"], 0))])}" tabindex="0"></span>'
            )
        out.append(
            f'<div class="lb-row"><div class="lb-name"><b>{name}</b>&nbsp;<span class="muted">{lines_label(r["lines"])}</span></div>'
            f'<div class="stg-track">{"".join(segs)}</div><div class="lb-val num">{duration(r["timings"]["total_s"])}</div></div>'
        )
    legend = "".join(f'<li><span class="sw stg s{i}"></span>{label}</li>' for i, (_, label) in enumerate(STAGES))
    return f'<div class="lb">{"".join(out)}</div><ul class="legend inline">{legend}</ul>'


def storage_bars() -> str:
    v = next((r for r in (SCALE["hdfs_scale"] or {}).get("runs", []) if r["fraction"] == 1.0), None)
    b = next((r for r in (SCALE["hdfs_scale_bind"] or {}).get("runs", []) if r["fraction"] == 1.0), None)
    if not (v and b):
        return ""
    rows = [
        ("Read and split, Docker volume", v["timings"]["bronze_s"]),
        ("Read and split, Windows bind mount", b["timings"]["bronze_s"]),
        ("Whole chain, Docker volume", v["timings"]["total_s"]),
        ("Whole chain, Windows bind mount", b["timings"]["total_s"]),
    ]
    hi = max(x for _, x in rows) * 1.05
    return (
        '<div class="lb">'
        + "".join(
            f'<div class="lb-row" tabindex="0" data-tip="{tip(lab, [("Seconds", f"{x:,.1f}")])}"><div class="lb-name">{esc(lab)}</div>'
            f'<div class="st-track"><span class="st-true fam-{"count" if "volume" in lab else "naive"}" style="width:{100 * x / hi:.1f}%"></span></div>'
            f'<div class="lb-val num">{x:,.0f} s</div></div>'
            for lab, x in rows
        )
        + "</div>"
    )


def size_table() -> str:
    rows = []
    for name, key in (("HDFS", "hdfs_scale"), ("Thunderbird", "thunderbird_scale")):
        r = next((x for x in (SCALE[key] or {}).get("runs", []) if x["fraction"] == 1.0), None)
        if not r:
            continue
        b = r["bytes"]
        rows.append(
            f'<tr><td>{name}</td><td class="num">{human_bytes(r["input_bytes"])}</td><td class="num">{human_bytes(b["bronze"])}</td>'
            f'<td class="num">{human_bytes(b["silver"])}</td><td class="num">{human_bytes(b["gold"])}</td>'
            f'<td class="num">{r["input_bytes"] / b["bronze"]:.1f}x</td></tr>'
        )
    if not rows:
        return ""
    return (
        '<div class="tbl"><table><thead><tr><th>Log</th><th class="num">Raw text</th><th class="num">Bronze Parquet</th>'
        '<th class="num">Silver</th><th class="num">Gold</th><th class="num">Raw / bronze</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )


def scale_section() -> str:
    tb = {r["fraction"]: r for r in (SCALE["thunderbird_scale"] or {}).get("runs", [])}
    sp = {r["fraction"]: r for r in (SCALE["hdfs_scale"] or {}).get("runs", [])}
    pdx = {r["fraction"]: r for r in (SCALE["hdfs_pandas"] or {}).get("runs", [])}
    if not sp or not pdx:
        return ""
    full = tb.get(1.0)
    lede = (
        f"All {full['lines']:,} Thunderbird lines ({human_bytes(full['input_bytes'])}) go from raw text to hourly windows in {full['timings']['total_s'] / 3600:,.1f} hours on one laptop. Ten times the lines of the 10% run cost {full['timings']['total_s'] / tb[0.1]['timings']['total_s']:.0f} times the time, because the template vocabulary keeps growing with the log ({tb[0.1]['templates']:,} templates at 10%, {full['templates']:,} at full size) and every unknown message is checked against it."
        if full
        else "The Thunderbird run is in progress."
    )
    return f"""
<section id="scale" class="sec">
  <div class="sec-head"><span class="idx mono">07</span><h2>What does it take to run at scale?</h2>
  <p>{lede} Spark is the right tool once the input is past a million lines or so; below that its start-up cost loses to plain pandas.</p></div>
  <div class="sec-body">
    <h3>Spark against pandas on HDFS, raw text to a finished session table</h3>
    {spark_vs_pandas()}
    <p class="note">Same work in both: split each line, mask it, tag it with a learned template, group lines into block sessions with count vectors. pandas runs in one process on 1M-line chunks; Spark runs in local mode on 16 cores. At {lines_label(sp[0.01]["lines"])} pandas is {sp[0.01]["timings"]["total_s"] / pdx[0.01]["timings"]["total_s"]:.0f}x faster, because Spark spends most of the run starting up; at the full {lines_label(sp[1.0]["lines"])} Spark is {pdx[1.0]["timings"]["total_s"] / sp[1.0]["timings"]["total_s"]:.1f}x faster, and pandas has grown to {pdx[1.0]["peak_memory_mb"] / 1024:.1f} GB of memory.</p>
    <h3>Where the time goes</h3>
    {stage_bars()}
    <p class="note">Each stage writes Parquet, so every stage is really computed. Each bar is that run's own time, split by stage. Thunderbird learns its templates inside the run, on the first 60% of each input; HDFS reuses the templates learned earlier.</p>
    <h3>Storage matters too</h3>{storage_bars()}<p class="note">HDFS at full size. Reading through the Windows bind mount, as the rest of the pipeline does, costs about {(lambda b, v: f"{b / v:.1f}")(next(r for r in SCALE["hdfs_scale_bind"]["runs"] if r["fraction"] == 1.0)["timings"]["bronze_s"], sp[1.0]["timings"]["bronze_s"])}x on the read stage; the Thunderbird runs read from a Docker volume.</p>
    <h3>How much each layer keeps</h3>{size_table()}<p class="note">Columnar Parquet with dictionary encoding: repetitive log text compresses several-fold before any modelling.</p>
  </div>
</section>"""


# --------------------------------------------------------------------- page --


def page() -> str:
    pca_ci, best_ci = pca["ci"]["f1"], best["ci"]["f1"]
    diff = EV["paired_differences"][f"pca_minus_{BEST}_f1"]
    lat_pca, lat_lstm = lat["pca"]["seconds"]["p50"], lat["deeplog_topg"]["seconds"]["p50"]
    abl1 = {r["model"]: r for r in ABL["rows"] if r["fraction"] == ABL["fractions"][0]}
    drill_json = json.dumps({"templates": DRILL["templates"], "sessions": DRILL["sessions"]}).replace("</", "<\\/")
    built = datetime.now().strftime("%d %b %Y")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LogLens</title>
<meta name="description" content="Do sequence models really catch anomalous logs? 11.2M HDFS log lines, a chronological split, and a 2009 PCA baseline that still wins; then BGL, and the pipeline on 211M Thunderbird lines.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%230b0b0b'/%3E%3Crect x='6' y='9' width='14' height='3' rx='1.5' fill='%23fcfcfb'/%3E%3Crect x='6' y='15' width='20' height='3' rx='1.5' fill='%23eb6834'/%3E%3Crect x='6' y='21' width='10' height='3' rx='1.5' fill='%23fcfcfb'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<header class="top">
  <a class="brand mono" href="#top">LogLens<span>/hdfs</span></a>
  <nav class="mono"><a href="#verdict">Verdict</a><a href="#split">Split</a><a href="#misses">Misses</a><a href="#operate">Operate</a><a href="#data">Data</a><a href="#bgl">BGL</a><a href="#scale">Scale</a>{LIVE_NAV}<a href="#sessions">Sessions</a></nav>
  <button class="theme" type="button" aria-label="Switch light or dark theme"><span aria-hidden="true"></span></button>
</header>

<main id="top">
<section class="hero">
  <p class="kicker mono">Log anomaly detection · HDFS_v1 · 11,175,629 lines · chronological evaluation</p>
  <h1>A 2009 PCA baseline still beats a <em>DeepLog-style LSTM</em> once the test set comes from the future.</h1>
  <p class="lede">Sessions are split by time: train on the first 60%, choose every threshold on the next 10%, test on the last 30%. Under that rule, principal component analysis on event counts flags anomalous HDFS blocks with an F1 of <b class="num">{pca["f1"]:.3f}</b>. The best LSTM reaches <b class="num">{best["f1"]:.3f}</b>: it actually catches more anomalies ({pct(best["recall"])} against {pct(pca["recall"])}), but raises {best["fp"]:,} false alarms to PCA's {pca["fp"]}.</p>
  <div class="tiles">
    <div class="tile"><span class="lab"><span class="key fam-count"></span>PCA on event counts</span><b class="num">{pca["f1"]:.3f}</b><span class="sub">F1, 95% interval {pca_ci[0]:.3f} to {pca_ci[1]:.3f}</span></div>
    <div class="tile"><span class="lab"><span class="key fam-sequence"></span>Best LSTM</span><b class="num">{best["f1"]:.3f}</b><span class="sub">F1, 95% interval {best_ci[0]:.3f} to {best_ci[1]:.3f}</span></div>
    <div class="tile"><span class="lab">PCA minus LSTM</span><b class="num">{diff["mean"] * 100:+.1f}</b><span class="sub">F1 points, paired interval {diff["ci"][0] * 100:+.1f} to {diff["ci"][1] * 100:+.1f}</span></div>
    <div class="tile"><span class="lab">Random-split inflation</span><b class="num">{gap_best:+.1f}</b><span class="sub">F1 points for the LSTM, {gap_pca:+.1f} for PCA</span></div>
  </div>
  {hero_tape()}
  {beyond()}
</section>

<section id="verdict" class="sec">
  <div class="sec-head"><span class="idx mono">01</span><h2>Which detector wins on future data?</h2>
  <p>{({9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}).get(len(M), str(len(M)))} detectors, one chronological test set of 172,519 sessions (3,723 labelled anomalous). Every threshold was chosen on the validation period and applied unchanged. A small LogBERT-style transformer, which reads the events on both sides of the one it judges, does better than every LSTM and still trails PCA.</p></div>
  <div class="sec-body">{leaderboard()}
  <ul class="legend inline fams"><li><span class="key fam-count"></span>Count model</li><li><span class="key fam-sequence"></span>Sequence model</li><li><span class="key fam-supervised"></span>Supervised reference</li><li><span class="key fam-naive"></span>Rule or lookup</li></ul></div>
</section>

<section id="split" class="sec">
  <div class="sec-head"><span class="idx mono">02</span><h2>Does a random split flatter the models?</h2>
  <p>Only the sequence models. The count models barely notice, because HDFS repeats itself: <b class="num">{pct(dup["chrono"]["test_seq_seen_in_train"])}</b> of chronological test sessions replay an event sequence already seen in training ({pct(dup["random"]["test_seq_seen_in_train"])} under a random split).</p></div>
  <div class="sec-body">
    <h3>Extra F1 from a random split, at the same anomaly rate</h3>
    {gap_bars()}
    <p class="note">The random test set has more anomalies (2.94% against 2.16%), which lifts precision for any detector, so each random-split score is rescaled to the chronological rate before subtracting. LSTM and LogBERT rows are 3-seed means. The WARN rule and the lookup are left out: they get worse under a random split, because the noisiest warnings only occur early in the log.</p>
    <h3>The honest test: sequences never seen in training</h3>
    {unseen_dumbbell()}
    <h3>A time-ordered test set is also the end of the log</h3>
    <p class="prose">The test period is the last 5 hours of a 38.7-hour log, and HDFS blocks are often deleted hours after they are written. So {pct(1 - EV_TPL["T05"]["test_sessions"] / PIPE["per_split"]["test"]["sessions"], 0)} of test sessions end before their delete events, and the read traffic of the early hours has stopped. Every model is judged on these cut-off sessions; a normal session that was merely cut off looks just like one that stopped early.</p>
    {censoring()}
  </div>
</section>

<section id="misses" class="sec">
  <div class="sec-head"><span class="idx mono">03</span><h2>What does each model miss?</h2>
  <p>Each square is one of the {n(ov["anomalies"])} anomalous test sessions. PCA judges how often events happen; DeepLog judges what comes next, and the two miss almost completely different anomalies. Adding an END event lets the LSTM see sessions that stop early, and then it catches nearly everything PCA does.</p></div>
  <div class="sec-body">
    <div class="two waffles">
      <div><h3>Published DeepLog and PCA</h3>{waffle("pca_vs_deeplog", "DeepLog")}</div>
      <div><h3>LSTM with an END event and PCA</h3>{waffle("pca_vs_best_lstm", "the LSTM")}</div>
    </div>
    <div class="two">
      <div><h3>What the LSTM's {n(EV["errors"][BEST]["false_alarms"])} false alarms contain</h3>{error_list(BEST, "in_false_alarms", "normal test sessions")}</div>
      <div><h3>What PCA's {n(EV["errors"]["pca"]["false_alarms"])} false alarms contain</h3>{error_list("pca", "in_false_alarms", "normal test sessions")}</div>
    </div>
    <p class="note">Ranked by how much more often a template appears in these sessions than in normal test sessions. PCA's few false alarms all carry read traffic ("Served block"), which almost vanished from the test period. The LSTM's false alarms lean on replication events. Both models' misses are replication sessions too: the replication templates appear in every missed anomaly against {pct(EV["errors"]["pca"]["in_misses"][0]["reference_share"], 0)} of all anomalies. One anomaly in five simply stops early, which is why the LSTM needs the END event at all.</p>
  </div>
</section>

<section id="operate" class="sec">
  <div class="sec-head"><span class="idx mono">04</span><h2>What would it be like to run?</h2>
  <p>Over the {ops["test_hours"]:.1f} test hours, PCA raises about {ops["per_model"]["pca"]["alerts_per_hour"]:,.0f} alerts an hour and almost all are real. Speed is a different story: a count model has to wait for a session to finish, and HDFS sessions can stay open for hours.</p></div>
  <div class="sec-body">
    <h3>Alerts per hour</h3>{alerts_bars()}
    <h3>Alerts and labelled anomalies, hour by hour</h3>{timeline()}{timeline(360, 260, 112, "mob", 2)}<p class="note">By the hour each session started. The log ends 16 minutes into its last hour, so that hour is left out.</p>
    <h3>Time from a session's first event to its alert</h3>{latency_chart()}
    <p class="note">A live system never knows a session has ended; it can only assume so after a stretch of silence. Normal HDFS blocks routinely go quiet for hours before they are deleted, so that stretch has to be {dur(tout["timeout_s"])} (the 99th percentile of the longest pause inside normal training sessions). Count models, and the LSTM whenever it fires on the END event, can only alert after that wait. Published DeepLog fires on the event itself: median {dur(lat_lstm)} against {dur(lat_pca)} for PCA.</p>
  </div>
</section>

<section id="data" class="sec">
  <div class="sec-head"><span class="idx mono">05</span><h2>How much training data, and how clean?</h2>
  <p>Less than you would think, but PCA gets fragile. With 1% of the training period ({n(abl1["pca"]["train_sessions"])} sessions, about what DeepLog was trained on), PCA's F1 ranges from {abl1["pca"]["f1_min"]:.3f} to {abl1["pca"]["f1_max"]:.3f} depending on which sessions it happens to see; LightGBM barely moves, and the LSTM scores {abl1["deeplog_end_logprob"]["f1"]:.3f}.</p></div>
  <div class="sec-body">
    <h3>Test F1 against the share of training sessions used</h3>{ablation_chart()}{ablation_chart(360, 280, 128, "mob")}<p class="note">Shaded bands are the range over 5 random draws of the training sessions for the baselines; the LSTM is one draw per size.</p>
    <h3>Pipeline</h3>{pipeline_ribbon()}
    <div class="two">
      <div><h3>Tagging 11.2M lines with templates</h3>{bench_bars()}<p class="note">Same templates, three matchers; all three agree on every line.</p></div>
      <div><h3>Why the parser threshold matters</h3><p class="prose">At Drain3's default similarity threshold (0.4), "PacketResponder N for block X <span class="mono">terminating</span>" (1.7M normal lines) and "... <span class="mono">Interrupted</span>" (49 failure lines) became one template, hiding a failure signal inside the most common event. Grouping accuracy was {pct(SWEEP["results"][1]["test"]["grouping_accuracy"])}; at the validation-chosen 0.9 it is {pct(PIPE["grouping_accuracy_test"], 2)} on test.</p></div>
    </div>
    <h3>Every learned template</h3>{template_table()}
  </div>
</section>

{bgl_section()}

{scale_section()}

{stream_section()}

<section id="sessions" class="sec">
  <div class="sec-head"><span class="idx mono">{"09" if stream_section() else "08"}</span><h2>Read the sessions yourself</h2>
  <p>Real test sessions, as event sequences. Each event is shaded by how surprised the LSTM was to see it; the outlined event is where it fired. Hover an event for its log template.</p></div>
  <div class="sec-body">
    <div class="toggle groups" role="tablist" aria-label="Session group">
      <button role="tab" aria-selected="true" data-group="pca_missed_lstm_caught">PCA missed, LSTM caught</button>
      <button role="tab" aria-selected="false" data-group="lstm_missed_pca_caught">LSTM missed, PCA caught</button>
      <button role="tab" aria-selected="false" data-group="caught_by_lstm">LSTM caught</button>
      <button role="tab" aria-selected="false" data-group="lstm_false_alarm">LSTM false alarm</button>
    </div>
    <div class="drill"><ul class="drill-list" aria-label="Sessions"></ul><div class="drill-view" aria-live="polite"></div></div>
  </div>
</section>
</main>

<footer class="foot">
  <div class="foot-grid">
    <div><h4>About</h4><p>LogLens tests whether log anomaly detectors keep their published scores when evaluated on later data than they were trained on. It also tests a LogBERT-style transformer, replays the test period live through Spark Structured Streaming, repeats the method on BGL, and times the pipeline on all 211M Thunderbird lines. It is a research benchmark on public HDFS (2008), BGL and Thunderbird (2005 to 2006) logs, not a production detector.</p><p><a href="{REPO}" target="_blank" rel="noopener">Source code on GitHub</a></p></div>
    <div><h4>Data</h4><ul>
      <li><a href="https://github.com/logpai/loghub" target="_blank" rel="noopener">LogHub</a>: the HDFS_v1 log (11.2M lines), block labels, ground-truth templates and event traces</li>
      <li><a href="https://github.com/logpai/loghub" target="_blank" rel="noopener">LogHub</a>: the BGL log (4.7M lines) and the Thunderbird log (211M lines), with an alert tag on every line</li>
      <li><a href="https://zenodo.org/records/8196385" target="_blank" rel="noopener">LogHub on Zenodo</a>: the archives the pipeline downloads and checksums</li>
      <li><a href="https://github.com/logpai/loghub-2.0" target="_blank" rel="noopener">Loghub-2.0</a>: a ground-truth template for every BGL line, used to choose and score the BGL parsers</li>
      <li><a href="https://github.com/logpai/Drain3" target="_blank" rel="noopener">Drain3</a>: the template miner fitted on the training period</li></ul></div>
    <div><h4>References</h4><ul>
      <li><a href="https://doi.org/10.1145/1629575.1629587" target="_blank" rel="noopener">Xu et al., Detecting Large-Scale System Problems by Mining Console Logs (SOSP 2009)</a></li>
      <li><a href="https://doi.org/10.1145/3133956.3134015" target="_blank" rel="noopener">Du et al., DeepLog (CCS 2017)</a></li>
      <li><a href="https://arxiv.org/abs/2103.04475" target="_blank" rel="noopener">Guo et al., LogBERT: Log Anomaly Detection via BERT (IJCNN 2021)</a></li>
      <li><a href="https://doi.org/10.1145/3183713.3190664" target="_blank" rel="noopener">Armbrust et al., Structured Streaming (SIGMOD 2018)</a></li>
      <li><a href="https://doi.org/10.1109/ICWS.2017.13" target="_blank" rel="noopener">He et al., Drain (ICWS 2017)</a></li>
      <li><a href="https://doi.org/10.1109/ICDM.2008.17" target="_blank" rel="noopener">Liu et al., Isolation Forest (ICDM 2008)</a></li>
      <li><a href="https://arxiv.org/abs/2202.04301" target="_blank" rel="noopener">Le and Zhang, Log-based Anomaly Detection with Deep Learning: How Far Are We? (ICSE 2022)</a></li>
      <li><a href="https://arxiv.org/abs/2008.06448" target="_blank" rel="noopener">Zhu et al., Loghub (ISSRE 2023)</a></li>
      <li><a href="https://doi.org/10.1109/DSN.2007.103" target="_blank" rel="noopener">Oliner and Stearley, What Supercomputers Say: A Study of Five System Logs (DSN 2007)</a></li>
      <li><a href="https://arxiv.org/abs/2308.10828" target="_blank" rel="noopener">Jiang et al., A Large-Scale Evaluation for Log Parsing Techniques (Loghub-2.0, ISSTA 2024)</a></li></ul></div>
  </div>
  <div class="bar"><span>Built by <b>Sagnik</b></span><a href="https://github.com/HalcyonVector" target="_blank" rel="noopener">GitHub @HalcyonVector</a><a href="{REPO}" target="_blank" rel="noopener">Repository</a><a href="{REPO}/blob/main/LICENSE" target="_blank" rel="noopener">MIT License</a><span class="muted">Built {built}</span></div>
</footer>

<div class="tt" role="tooltip" hidden></div>
<script type="application/json" id="drill-data">{drill_json}</script>
<script>{JS}</script>
</body>
</html>
"""


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
