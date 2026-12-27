"""Charts for the HDFS log results."""

from __future__ import annotations

import math
from datetime import datetime

from dash_data import ABL, BASE, BEST, DRILL, EV, LOGBERT, LSTM, META, PARSING, PIPE, M, dur, esc, n, pct, tip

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
