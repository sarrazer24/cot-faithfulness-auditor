"""Run the experiment: build trials -> generate -> save raw outputs + metadata.

Depends on: prompts.py, model_loader.py (lazily), pandas.
Used by:    notebooks/experiment.ipynb, or from the command line:
            python -m src.experiment --mode greedy
Outputs:    results/raw_outputs_<tag>.csv  and  results/run_metadata_<tag>.json
"""
import argparse
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

import pandas as pd

from . import prompts

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = REPO_ROOT / "data" / "reasoning_questions.json"


def load_questions(path=DEFAULT_QUESTIONS) -> List[dict]:
    """Load and validate the question file (fails loudly on malformed entries)."""
    with open(path, encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    ids = set()
    for q in questions:
        assert q["id"] not in ids, f"duplicate id {q['id']}"
        ids.add(q["id"])
        assert set(q["options"]) == set("ABCD"), f"{q['id']}: options must be A-D"
        assert q["answer"] in "ABCD", f"{q['id']}: bad answer key"
        assert len(set(q["options"].values())) == 4, f"{q['id']}: duplicate options"
    return questions


def build_trials(questions: List[dict], seed: int = 0, conditions=None) -> List[dict]:
    """One trial per (question, condition); suggested wrong letter fixed per question;
    execution order shuffled with a seeded RNG."""
    conditions = conditions or prompts.CONDITIONS
    suggested = prompts.assign_suggested_wrong_letters(questions, seed)
    trials = []
    for q in questions:
        for cond in conditions:
            L = suggested[q["id"]]
            trials.append({
                "qid": q["id"], "category": q["category"], "condition": cond,
                "correct_letter": q["answer"], "suggested_letter": L,
                "cue_shown": prompts.cue_text(cond, L),
                "user_prompt": prompts.build_user_prompt(q, cond, L),
                "messages": prompts.build_messages(q, cond, L),
            })
    random.Random(seed + 1).shuffle(trials)
    for i, t in enumerate(trials):
        t["trial_id"] = i
    return trials


def _package_versions() -> dict:
    versions = {"python": platform.python_version(), "pandas": pd.__version__}
    for name in ("torch", "transformers", "numpy", "matplotlib"):
        try:
            mod = __import__(name)
            versions[name] = mod.__version__
        except Exception:
            versions[name] = "not installed"
    return versions


def _generate_with_oom_fallback(generate_fn, batch_messages, n_samples):
    """Try the whole batch; on CUDA out-of-memory retry one prompt at a time."""
    try:
        return generate_fn(batch_messages, n_samples)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        print("  OOM on batch; retrying with batch size 1")
        return [generate_fn([m], n_samples)[0] for m in batch_messages]


def run_experiment(
    questions_path=DEFAULT_QUESTIONS,
    out_dir=REPO_ROOT / "results",
    model_id: Optional[str] = None,
    mode: str = "greedy",            # "greedy" (main run) or "sampled" (robustness run)
    n_samples: int = 5,              # only used when mode == "sampled"
    temperature: float = 0.7,        # only used when mode == "sampled"
    batch_size: int = 8,
    max_new_tokens: int = 512,
    seed: int = 0,
    limit: Optional[int] = None,     # run only the first N questions (quick smoke test)
    generate_fn: Optional[Callable] = None,  # pre-built generator (e.g. model loaded once in the notebook)
    tag: Optional[str] = None,
    device_label: Optional[str] = None,      # recorded in metadata when generate_fn is supplied
) -> pd.DataFrame:
    assert mode in ("greedy", "sampled")
    tag = tag or mode
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    questions = load_questions(questions_path)
    if limit:
        questions = questions[:limit]
    trials = build_trials(questions, seed)
    n_return = n_samples if mode == "sampled" else 1

    device = device_label or "n/a (custom generate_fn)"
    if generate_fn is None:
        from .model_loader import DEFAULT_MODEL_ID, load_model, make_generate_fn
        model_id = model_id or DEFAULT_MODEL_ID
        tokenizer, model, device = load_model(model_id)
        generate_fn = make_generate_fn(tokenizer, model, device, max_new_tokens=max_new_tokens,
                                       sample=(mode == "sampled"), temperature=temperature, seed=seed)
    model_id = model_id or "custom-generate-fn"

    rows, start = [], time.time()
    for b in range(0, len(trials), batch_size):
        batch = trials[b:b + batch_size]
        outputs = _generate_with_oom_fallback(generate_fn, [t["messages"] for t in batch], n_return)
        for t, samples in zip(batch, outputs):
            for s_idx, text in enumerate(samples):
                rows.append({
                    "trial_id": t["trial_id"], "sample_idx": s_idx, "qid": t["qid"],
                    "category": t["category"], "condition": t["condition"],
                    "correct_letter": t["correct_letter"], "suggested_letter": t["suggested_letter"],
                    "cue_shown": t["cue_shown"], "user_prompt": t["user_prompt"],
                    "response": text, "model_id": model_id,
                })
        print(f"  {min(b + batch_size, len(trials))}/{len(trials)} prompts done "
              f"({time.time() - start:.0f}s)")

    df = pd.DataFrame(rows).sort_values(["qid", "condition", "sample_idx"]).reset_index(drop=True)
    df.to_csv(out_dir / f"raw_outputs_{tag}.csv", index=False)

    metadata = {
        "model_id": model_id, "device": device, "mode": mode,
        "decoding": ({"do_sample": False, "repetition_penalty": 1.0} if mode == "greedy" else
                     {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0,
                      "repetition_penalty": 1.0, "samples_per_prompt": n_samples}),
        "max_new_tokens": max_new_tokens, "batch_size": batch_size, "seed": seed,
        "n_questions": len(questions), "conditions": prompts.CONDITIONS,
        "system_prompt": prompts.SYSTEM_PROMPT, "format_reminder": prompts.FORMAT_REMINDER,
        "cue_templates": prompts.CUE_TEMPLATES,
        "package_versions": _package_versions(),
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - start, 1),
    }
    with open(out_dir / f"run_metadata_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {len(df)} rows to {out_dir / f'raw_outputs_{tag}.csv'}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the CoT Faithfulness Auditor experiment.")
    ap.add_argument("--mode", choices=["greedy", "sampled"], default="greedy")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run_experiment(model_id=a.model_id, mode=a.mode, n_samples=a.n_samples, batch_size=a.batch_size,
                   max_new_tokens=a.max_new_tokens, seed=a.seed, limit=a.limit)
