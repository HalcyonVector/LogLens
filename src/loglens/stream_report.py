"""Compare the stream's verdicts with the offline run and measure how fast it kept up."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from loglens import config
from loglens.stream_state import BIN_S, END_OF_LOG, STREAM, TIE_TOLERANCE, ms

# --------------------------------------------------------------- analyse ----


def analyse(dataset: str, meta: dict, processing: dict) -> dict:
    d = pd.read_parquet(STREAM / "decisions")
    gold = pd.read_parquet(
        config.GOLD / f"{dataset}_sessions", columns=["block_id", "seq_hash", "n_events", "split", "label", "start_ts"]
    )
    test = gold[gold["split"] == "test"].set_index("block_id")
    d = d.join(test[["label"]], on="block_id")
    log_end_ms, start_ms = ms(meta["log_end"]), ms(meta["test_start"])
    hours = (log_end_ms - start_ms) / 3.6e6

    # Offline verdicts for the same sessions, from the saved per-sequence scores.
    lstm = json.loads((config.DASHBOARD / f"{dataset}_lstm.json").read_text())
    base = json.loads((config.DASHBOARD / f"{dataset}_baselines.json").read_text())["results"]["chrono"]

    def offline(variant: str, kind: str) -> pd.Series:
        per = json.loads((config.GOLD / f"{dataset}_{variant}_ranks.json").read_text())
        top = {int(h): max(v[kind]) for h, v in per.items()}
        return test["seq_hash"].map(top)

    score = {
        "deeplog": (offline("deeplog", "ranks"), lstm["deeplog"]["results"]["chrono"]["seeds"]["0"]["threshold"]),
        "deeplog_end": (
            offline("deeplog_end_tuned", "nll"),
            lstm["deeplog_end_tuned"]["results"]["chrono"]["seeds"]["0"]["nll_score"]["threshold"],
        ),
        "pca": (
            pd.read_parquet(config.GOLD / f"{dataset}_baseline_scores.parquet", columns=["block_id", "pca"])
            .set_index("block_id")["pca"]
            .reindex(test.index),
            base["pca"]["threshold"],
        ),
    }
    off = {m: (s >= thr).astype(int) for m, (s, thr) in score.items()}

    final = d[(d["timeout_s"] == END_OF_LOG) | (d["model"] == "deeplog")]
    final = final.sort_values("decided_ms").drop_duplicates(["block_id", "model"])  # DeepLog: its first verdict
    agree = {}
    for m in ("deeplog", "deeplog_end", "pca"):
        s = final[final["model"] == m].set_index("block_id")["flagged"].reindex(test.index)
        bad = s.fillna(-1).astype(int) != off[m]
        # The stream scores one block at a time, so its floating point can differ from the batch
        # run's in the last digits; that only matters for a session sitting exactly on the threshold.
        tie = (score[m][0] - score[m][1]).abs() < TIE_TOLERANCE
        agree[m] = {
            "sessions": int(s.notna().sum()),
            "disagree": int(bad.sum()),
            "disagree_off_threshold": int((bad & ~tie).sum()),
        }
    pca_final = d[(d["model"] == "pca") & (d["timeout_s"] == END_OF_LOG)]
    checks = {
        "every_test_session_decided": all(a["sessions"] == len(test) for a in agree.values()),
        "every_test_event_streamed_once": int(pca_final["n_events"].sum()) == int(test["n_events"].sum()),
        "end_of_log_verdicts_match_offline": all(a["disagree_off_threshold"] == 0 for a in agree.values()),
    }

    rows = []
    for (m, t), g in d.groupby(["model", "timeout_s"]):
        if m == "deeplog":
            g = g.sort_values("decided_ms").drop_duplicates("block_id")
        y, f = g["label"].to_numpy(), g["flagged"].to_numpy()
        tp, fp, fn = (
            int(((y == 1) & (f == 1)).sum()),
            int(((y == 0) & (f == 1)).sum()),
            int(((y == 1) & (f == 0)).sum()),
        )
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        caught = g[(g["label"] == 1) & (g["flagged"] == 1)]
        lat = (caught["decided_ms"] - caught["first_ms"]) / 1000
        alerts = g[g["flagged"] == 1]
        rows.append(
            {
                "model": m,
                "timeout_s": int(t),
                "sessions": int(len(g)),
                "precision": round(p, 6),
                "recall": round(r, 6),
                "f1": round(2 * p * r / (p + r) if p + r else 0.0, 6),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "alerts_before_log_end": int((alerts["decided_ms"] <= log_end_ms).sum()),
                "caught_before_log_end": int((caught["decided_ms"] <= log_end_ms).sum()),
                "false_alarms_per_hour": round(
                    float(((alerts["label"] == 0) & (alerts["decided_ms"] <= log_end_ms)).sum()) / hours, 2
                ),
                "latency_s": {f"p{q}": round(float(np.percentile(lat, q)), 1) for q in (10, 50, 90)}
                if len(lat)
                else None,
                "within_1_minute": round(float((lat <= 60).mean()), 4) if len(lat) else None,
            }
        )
    return {"meta": meta, "processing": processing, "results": rows, "agreement_with_offline": agree, "checks": checks}


def summarise_processing(meta: dict, proc: dict) -> dict:
    hours = (ms(meta["log_end"]) - ms(meta["test_start"])) / 3.6e6
    b = pd.DataFrame(proc["batches"])
    data_batches = b[b["rows"] > 0]
    return {
        "wall_s": proc["wall_s"],
        "lines_replayed": meta["lines"],
        "log_hours": round(hours, 2),
        "lines_per_s": round(meta["lines"] / proc["wall_s"]),
        "speedup_vs_real_time": round(hours * 3600 / proc["wall_s"], 1),
        "batches": int(len(b)),
        "batch_ms": {f"p{q}": int(np.percentile(data_batches["ms"], q)) for q in (50, 90, 99)},
        "log_seconds_per_batch": BIN_S,
    }
