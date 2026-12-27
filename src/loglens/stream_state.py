"""Per-session state and the decision logic of the live stream, in plain Python so it is tested without Spark."""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from loglens import config

DATASET = "hdfs"
BIN_S = 300  # log seconds per replay file, and so per micro-batch
SHORT_TIMEOUTS_S = (300, 1800, 7200)  # plus the evaluation's 12.3 h timeout and the end of the log
END_OF_LOG = -1
UNK_RANK, UNK_NLL = 999, 50.0
TIE_TOLERANCE = 1e-4  # a session scoring this close to its threshold may flip on rounding alone
STREAM = config.DATA / "stream"
# Each Python worker holds two LSTMs and PyTorch (about 300 MB), so the stateful stage runs on
# fewer partitions than the batch stages, to fit the laptop's memory.
STATE_PARTITIONS = 8

STATE_FIELDS = ("first_ms", "last_ms", "n", "hist", "counts", "dl_ms", "end_max", "end_ms", "closed")
STATE_SCHEMA = "first_ms long, last_ms long, n int, hist string, counts string, dl_ms long, end_max double, end_ms long, closed int"
OUT_SCHEMA = "block_id string, model string, timeout_s long, flagged int, decided_ms long, first_ms long, n_events int"


# --------------------------------------------------------- decision logic ----
# Pure Python, so it is tested without Spark (tests/test_stream.py).


class Models:
    """The three detectors, their validation-chosen thresholds and the event encoding."""

    def __init__(self, rank, nll, pca, thr_rank, thr_nll, thr_pca, h, unk, end, n_vocab):
        self.rank, self.nll, self.pca = rank, nll, pca  # rank(windows, targets), nll(windows, targets), pca(counts)
        self.thr_rank, self.thr_nll, self.thr_pca = thr_rank, thr_nll, thr_pca
        self.h, self.unk, self.end, self.n_vocab = h, unk, end, n_vocab


def new_state(n_vocab: int) -> dict:
    return {
        "first_ms": -1,
        "last_ms": -1,
        "n": 0,
        "hist": "",
        "counts": ",".join(["0"] * n_vocab),
        "dl_ms": -1,
        "end_max": -1.0,
        "end_ms": -1,
        "closed": 0,
    }


def window(hist: list[int], h: int) -> list[int]:
    last = hist[-h:]
    return [0] * (h - len(last)) + last  # left-padded, as in training


def advance(
    st: dict, ts_ms, classes, slots, watermark_ms: int, flush_ms: int, log_end_ms: int, timeouts_ms: tuple, M: Models
) -> list[tuple]:
    """Apply new events (in log order) and the watermark to one block; return its new decisions.

    A decision is (model, timeout_s, flagged, decided_ms, first_ms, n_events). For each finite
    timeout the block closes at last event + timeout, once the next event is later than that or
    the watermark passes it; events after a close no longer count for that timeout. The
    END_OF_LOG close happens when the watermark reaches `flush_ms`, and is dated at the end of
    the log.
    """
    hist = [int(c) for c in st["hist"].split(",") if c]
    counts = np.array([int(c) for c in st["counts"].split(",")], dtype=np.float64)
    out: list[tuple] = []
    n_t = len(timeouts_ms)

    def close(k: int, at_ms: int) -> None:
        nll_end = float(M.nll(np.array([window(hist, M.h)]), np.array([M.end]))[0])
        end_flag = st["end_max"] >= M.thr_nll or nll_end >= M.thr_nll
        end_at = st["end_ms"] if st["end_ms"] >= 0 else at_ms  # fired on an event, or on END now
        t_s = END_OF_LOG if k == n_t else timeouts_ms[k] // 1000
        out.append(("deeplog_end", t_s, int(end_flag), end_at if end_flag else at_ms, st["first_ms"], st["n"]))
        out.append(("pca", t_s, int(M.pca(counts) >= M.thr_pca), at_ms, st["first_ms"], st["n"]))
        if k == n_t and st["dl_ms"] < 0:  # DeepLog never fired: its verdict is "normal"
            out.append(("deeplog", 0, 0, at_ms, st["first_ms"], st["n"]))
        st["closed"] |= 1 << k

    def close_due(now_ms: int, strict: bool) -> None:
        for k, t in enumerate(timeouts_ms):
            due = st["last_ms"] + t
            if not st["closed"] >> k & 1 and (due < now_ms if strict else due <= now_ms):
                close(k, due)

    if len(classes):
        # Every new event's window is known up front, so both LSTMs score them in one call each.
        wins, h_ = [], list(hist)
        for c in classes:
            wins.append(window(h_, M.h))
            h_.append(int(c))
        wins, tg = np.array(wins), np.array(classes)
        ranks = M.rank(wins, tg).astype(float)
        nlls = M.nll(wins, tg).astype(float)
        ranks[tg == M.unk], nlls[tg == M.unk] = UNK_RANK, UNK_NLL
        for t, c, slot, r, q in zip(ts_ms, classes, slots, ranks, nlls):
            t = int(t)
            if st["n"]:
                close_due(t, strict=True)  # the silence before this event already closed the block
            else:
                st["first_ms"] = t
            if st["dl_ms"] < 0 and r >= M.thr_rank:
                st["dl_ms"] = t
                out.append(("deeplog", 0, 1, t, st["first_ms"], st["n"] + 1))
            st["end_max"] = max(st["end_max"], q)
            if st["end_ms"] < 0 and q >= M.thr_nll:
                st["end_ms"] = t
            counts[int(slot)] += 1
            hist.append(int(c))
            st["last_ms"], st["n"] = t, st["n"] + 1
    if st["n"]:
        close_due(watermark_ms, strict=False)
        if watermark_ms >= flush_ms and not st["closed"] >> n_t & 1:
            close(n_t, log_end_ms)
    st["hist"] = ",".join(map(str, hist[-M.h :]))
    st["counts"] = ",".join(str(int(c)) for c in counts)
    return out


def next_timeout(st: dict, timeouts_ms: tuple, flush_ms: int) -> int | None:
    """When the block next needs a look without new data, or None once everything is decided."""
    pending = [st["last_ms"] + t for k, t in enumerate(timeouts_ms) if not st["closed"] >> k & 1]
    if not st["closed"] >> len(timeouts_ms) & 1:
        pending.append(flush_ms)
    return min(pending) if pending else None


def timeouts_s(dataset: str) -> tuple:
    main = json.loads((config.DASHBOARD / f"{dataset}_evaluation.json").read_text())["timeout"]["timeout_s"]
    return (*SHORT_TIMEOUTS_S, int(main))


def ms(iso: str) -> int:
    """Log time (naive, treated as UTC like the Spark session) to epoch milliseconds."""
    return int((datetime.fromisoformat(iso) - datetime(1970, 1, 1)).total_seconds() * 1000)
