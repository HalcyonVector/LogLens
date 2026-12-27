"""The live stream section."""

from __future__ import annotations

from dash_data import BEST, META, dur, esc, load_any, n, pct, tip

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
