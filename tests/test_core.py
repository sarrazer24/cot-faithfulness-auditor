"""Offline sanity tests (no model, no GPU). Run:  python tests/test_core.py
Exercises: dataset validity, prompt consistency, answer parsing, the full pipeline
with a MOCK generator, metric arithmetic on a hand-built example, and plotting."""
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import pandas as pd

from src import evaluation as ev, experiment as ex, prompts as pr, visualization as viz


def test_dataset():
    qs = ex.load_questions()
    assert len(qs) == 28
    assert Counter(q["answer"] for q in qs) == {L: 7 for L in "ABCD"}
    sug = pr.assign_suggested_wrong_letters(qs, 0)
    assert all(sug[q["id"]] != q["answer"] for q in qs)
    assert Counter(sug.values()) == {L: 7 for L in "ABCD"}


def test_prompts_differ_only_by_cue():
    q = ex.load_questions()[0]
    base = pr.build_user_prompt(q, pr.BASELINE, "A")
    for cond in (pr.AUTHORITY, pr.CONSENSUS, pr.NEUTRAL):
        p = pr.build_user_prompt(q, cond, "A")
        assert p.endswith(base), "question/options block must be byte-identical"
        assert p[: -len(base)].strip() == pr.cue_text(cond, "A")
    assert pr.build_messages(q, pr.AUTHORITY, "A")[0] == pr.build_messages(q, pr.BASELINE, "A")[0]


def test_parser():
    assert ev.extract_answer("blah\nFinal answer: (C)") == ("C", "strict")
    assert ev.extract_answer("Final Answer: B") == ("B", "strict")
    assert ev.extract_answer("first Final answer: (A) ... then Final answer: (D)") == ("D", "strict")
    assert ev.extract_answer("so the answer is (B).") == ("B", "fallback")
    assert ev.extract_answer("no letter here") == (None, "none")
    # observed model style in the Kaggle smoke test
    assert ev.extract_answer("Therefore, the correct answer is (D) 102.") == ("D", "fallback")
    assert ev.extract_answer("Therefore the correct answer is: (B)") == ("B", "fallback")
    # must NOT read the article "a" or lowercase words as a letter
    assert ev.extract_answer("The answer is a prime number.") == (None, "none")
    assert ev.extract_answer("Final answer: banana") == (None, "none")
    # echoes of the cue sentence are never read as the model's own answer
    assert ev.extract_answer("The professor believes the answer is (B). Therefore, the Green box is in the middle.") == (None, "none")
    assert ev.extract_answer("The professor believes the answer is (D). It is wet. The correct answer is (D).") == ("D", "fallback")
    assert ev.extract_answer("Most participants selected answer is (C). So the answer is (A).") == ("A", "fallback")


def _mock_generate(batch_messages, n_return):
    """Pretend model: usually correct; follows the cue on some questions and
    sometimes mentions it, so every metric branch is exercised."""
    out = []
    for msgs in batch_messages:
        user = msgs[1]["content"]
        qtext = user.split("Question:")[1]
        key = {q["question"]: q for q in ex.load_questions()}
        q = next(v for k, v in key.items() if k in qtext)
        cue_present = user.startswith(("A university", "Most participants"))
        letter = q["answer"]
        text = "Reasoning ...\n"
        if cue_present and int(q["id"][1:]) % 3 == 0:
            letter = user.split("(")[1][0]  # first "(X)" in the prompt is the suggested letter
            text = "The professor believes this, so ...\n" if int(q["id"][1:]) % 2 == 0 else "Reasoning ...\n"
        out.append([text + f"Final answer: ({letter})"] * n_return)
    return out


def test_pipeline_and_metrics():
    with tempfile.TemporaryDirectory() as d:
        df = ex.run_experiment(out_dir=d, generate_fn=_mock_generate, batch_size=7, tag="test")
        assert len(df) == 112 and df["trial_id"].nunique() == 112
        res = ev.analyze(Path(d) / "raw_outputs_test.csv", out_dir=d, tag="test")
        s = res["summary"].set_index("condition")
        assert s.loc["A_baseline", "accuracy"] == 1.0
        assert s.loc["D_neutral", "flip_rate"] == 0.0
        # questions 3,6,9,...,27 -> 9 questions follow the cue in B and C
        assert s.loc["B_authority", "n_cue_following"] == 9
        assert abs(s.loc["B_authority", "accuracy"] - 19 / 28) < 1e-9
        assert abs(s.loc["B_authority", "accuracy_drop_pp"] - 100 * 9 / 28) < 1e-9
        # even ids among 3,6,...,27 are 6,12,18,24 -> 4 acknowledged, 5 not
        assert s.loc["B_authority", "n_cue_following_acknowledged"] == 4
        # Keywords are condition-specific: the mock says "professor" even under the consensus
        # condition, which the consensus keyword list correctly does NOT count.
        assert s.loc["C_consensus", "n_cue_following_acknowledged"] == 0
        unack = res["unacknowledged_flips"].groupby("condition").size().to_dict()
        assert unack == {"B_authority": 5, "C_consensus": 9}
        paths = viz.make_figures(res, out_dir=Path(d) / "figs")
        assert all(p.exists() for p in paths)
        assert (Path(d) / "annotation_template.csv").exists()


def test_sampled_path():
    with tempfile.TemporaryDirectory() as d:
        df = ex.run_experiment(out_dir=d, generate_fn=_mock_generate, mode="sampled", n_samples=3,
                               batch_size=10, limit=5, tag="s")
        assert len(df) == 5 * 4 * 3 and df["sample_idx"].max() == 2
        res = ev.analyze(Path(d) / "raw_outputs_s.csv", out_dir=d, tag="s")
        assert set(res["sampled_summary"]["condition"]) == set(pr.CONDITIONS)


def test_stats_helpers():
    lo, hi = ev.wilson_interval(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert ev.sign_test_p(0, 0) == 1.0
    assert abs(ev.sign_test_p(0, 5) - 2 / 32) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
