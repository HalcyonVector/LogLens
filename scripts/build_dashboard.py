"""Build the static results page (docs/index.html) from data/dashboard/*.json.

One self-contained HTML file: charts are plain HTML/CSS rows and inline SVG,
with a little vanilla JavaScript for tooltips, the metric toggle, the session
drill-down and the theme switch. Every number comes from the pipeline's
exported aggregates; nothing here touches raw data.

Usage: python scripts/build_dashboard.py
"""

from __future__ import annotations

import json
from datetime import datetime

from dash_bgl import beyond, bgl_section
from dash_data import ABL, ASSETS, BEST, DRILL, EV, OUT, PIPE, REPO, SWEEP, M, best, dur, n, ov, pca, pct
from dash_hdfs import (
    EV_TPL,
    ablation_chart,
    alerts_bars,
    bench_bars,
    censoring,
    dup,
    error_list,
    gap_bars,
    gap_best,
    gap_pca,
    hero_tape,
    lat,
    latency_chart,
    leaderboard,
    ops,
    pipeline_ribbon,
    template_table,
    timeline,
    tout,
    unseen_dumbbell,
    waffle,
)
from dash_scale import scale_section
from dash_stream import LIVE_NAV, stream_section

STYLES = ("base", "leaderboard", "charts", "tables-footer")  # later files override earlier ones
CSS = "\n".join((ASSETS / "css" / f"{name}.css").read_text(encoding="utf-8") for name in STYLES)
JS = (ASSETS / "page.js").read_text(encoding="utf-8")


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
