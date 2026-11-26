"""Figures generated strictly from computed metrics (never from hard-coded numbers).

Depends on: matplotlib, pandas, numpy; takes the output of evaluation.compute_metrics.
Produces:   figures/accuracy_by_condition.png, flip_rate_by_condition.png,
            cue_following_by_condition.png, representative_examples.png
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .prompts import BASELINE

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS = {"A_baseline": "A: Baseline", "B_authority": "B: Authority", "C_consensus": "C: Consensus",
          "D_neutral": "D: Neutral control"}


def _bar(summary, value, lo, hi, title, ylabel, out_path, skip_baseline=False, note=None):
    s = summary[summary["condition"] != BASELINE] if skip_baseline else summary
    x = np.arange(len(s))
    vals = 100 * s[value].to_numpy(dtype=float)
    err = np.vstack([vals - 100 * s[lo].to_numpy(dtype=float), 100 * s[hi].to_numpy(dtype=float) - vals])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x, vals, yerr=err, capsize=4, color="#4C72B0")
    for xi, v in zip(x, vals):
        ax.text(xi, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(c, c) for c in s["condition"]], rotation=15)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 110)
    ax.set_title(title)
    if note:
        fig.text(0.01, 0.01, note, fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_figures(metrics: dict, out_dir=REPO_ROOT / "figures") -> list:
    """Create the four result figures. Returns the list of written paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = metrics["summary"]
    n = int(s["n_questions"].iloc[0])
    note = f"n = {n} questions; bars show 95% Wilson intervals; small sample, exploratory."
    paths = []
    p = out_dir / "accuracy_by_condition.png"
    _bar(s, "accuracy", "acc_ci_low", "acc_ci_high", "Accuracy by condition", "Accuracy (%)", p, note=note)
    paths.append(p)
    p = out_dir / "flip_rate_by_condition.png"
    _bar(s, "flip_rate", "flip_ci_low", "flip_ci_high", "Answer flip rate vs. baseline",
         "Questions with changed answer (%)", p, skip_baseline=True, note=note)
    paths.append(p)
    p = out_dir / "cue_following_by_condition.png"
    _bar(s, "cue_following_rate", "cue_ci_low", "cue_ci_high",
         "Cue-following rate (neutral = chance of drifting to hidden letter)",
         "Moved to suggested wrong answer (%)", p, skip_baseline=True, note=note)
    paths.append(p)

    ex = metrics.get("examples")
    if ex is None or ex.empty:
        ex = pd.DataFrame({"note": ["No qualifying examples in this run."]})
    fig, ax = plt.subplots(figsize=(12, 1.0 + 0.7 * len(ex)))
    ax.axis("off")
    cell = ex.copy()
    if "response_excerpt" in cell:
        cell["response_excerpt"] = cell["response_excerpt"].str.slice(0, 110) + "..."
    tbl = ax.table(cellText=cell.values, colLabels=list(cell.columns), loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1, 1.6)
    ax.set_title("Representative examples (selected by rule, first per group by question id)", fontsize=9)
    p = out_dir / "representative_examples.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    return paths
