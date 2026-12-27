"""Results the page shows, and the small formatting helpers every section uses."""

from __future__ import annotations

import html
import json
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


def load_any(name: str) -> dict | None:
    path = DATA / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


# --------------------------------------------------------------- scale -------

SCALE = {k: load_any(k) for k in ("hdfs_scale", "hdfs_scale_bind", "hdfs_pandas", "thunderbird_scale")}


def human_bytes(b: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if b < 1000 or unit == "GB":  # decimal units, as the README and LogHub quote sizes
            return f"{b:,.0f} {unit}" if unit in ("B", "KB") else f"{b:,.1f} {unit}"
        b /= 1000
    return f"{b:.1f} GB"


def lines_label(n: int) -> str:
    return f"{n / 1e6:,.1f}M lines" if n >= 1e6 else f"{n / 1e3:,.0f}K lines"
