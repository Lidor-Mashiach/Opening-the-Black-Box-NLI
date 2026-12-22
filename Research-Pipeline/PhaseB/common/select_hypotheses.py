"""Which hypotheses each Phase B arm treats - the one place that decides.

Phase B compares three interventions of the SAME size, so the only thing that
differs between them is HOW the hypotheses were chosen:

    targeted   hypotheses whose paraphrases showed an anomalous credibility
               drop. This is the claim: Credibility identifies vulnerable
               examples from the model's own internals, BEFORE any failure is
               observed. The set contains both flipped and unflipped rows,
               which is exactly what makes it a test of the signal rather
               than a memory of the outcome.
    random     the same number of hypotheses drawn at random from the same
               pool. Separates "the signal is informative" from "more data
               helps" - without this arm any improvement is unattributable.
    oracle     hypotheses whose paraphrases actually flipped. Not a claim -
               a CEILING. Its selection uses the outcome, which Credibility
               never sees, so the fraction
                   (targeted - random) / (oracle - random)
               reads as how much of the achievable gain the signal captured.

SELECTION UNIT: a HYPOTHESIS, never a paraphrase. Augmentation adds rewordings
of the hypothesis, verified against (premise, hypothesis) - a paraphrase of a
paraphrase would drift from that anchor and its gold label would stop being
trustworthy. A hypothesis qualifies when AT LEAST ONE of its paraphrases is
flagged, and it is then treated exactly once.

RANKING: hypotheses come back ordered by their largest drop, so taking the
first N is a deterministic "most anomalous first" cut rather than a lottery -
there is no sampling luck to argue with.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

import numpy as np
import pandas as pd

from common.config_loader import load_config, step_results_dir

STEP3_DIRNAME = "Step-3_DkNN-and-Layer-Distance"
ARMS = ("targeted", "random", "oracle")


def credibility_path(model_key, dataset_key):
    cfg = load_config(model_key, dataset_key)
    return step_results_dir(STEP3_DIRNAME, cfg) / "credibility.csv"


def load_credibility_from(path, split="all"):
    """Step-3's per-row table, read from an EXPLICIT path.

    Phase B redirects the pipeline's result root to its own tree before any
    arm runs, so resolving this table through the shared path helpers would
    point at Phase B's own output instead of the Phase A run it is reading.
    Arms therefore pass the absolute path the run context resolved.

    `split="all"` is the operational default: an intervention treats every
    hypothesis it can reach, and the validation portion exists to choose K,
    not to be withheld from treatment.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"[phase-b] no credibility table at {path}\n"
            f"          Phase B reads a FINISHED Phase A run - run Phase A for "
            f"{model_key} x {dataset_key} first.")
    df = pd.read_csv(path, keep_default_na=False)
    for column in ("cred_hypothesis", "cred_paraphrase", "drop"):
        df[column] = pd.to_numeric(df[column])
    for column in ("anomalous_drop", "inconsistent"):
        df[column] = pd.to_numeric(df[column]).astype(int)
    if split != "all":
        df = df[df["split"] == split]
        if df.empty:
            raise SystemExit(f"[phase-b] no rows with split='{split}' in {path}")
    return df


def load_credibility(model_key, dataset_key, split="all"):
    """The same table, resolved through the shared path helpers.

    Safe only while the result root still points at Phase A - which is true
    before an arm calls `activate()`, and false after. Arms use
    `load_credibility_from` with the context's absolute path instead.
    """
    return load_credibility_from(credibility_path(model_key, dataset_key), split)


def _rank(df, mask):
    """Hypotheses matching `mask`, ordered by their largest drop first."""
    hit = df[mask]
    if hit.empty:
        return []
    ranked = hit.groupby("pair_id")["drop"].max().sort_values(ascending=False)
    return list(ranked.index.astype(str))


def select_arm(df, arm, seed, size=None):
    """Ordered hypothesis ids for one arm.

    `size` truncates the ranked list (targeted, oracle) or sets the draw
    (random). Left as None every qualifying hypothesis is returned, which is
    what a full-coverage run wants.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} - expected one of {ARMS}")
    if arm == "targeted":
        ids = _rank(df, df["anomalous_drop"] == 1)
    elif arm == "oracle":
        ids = _rank(df, df["inconsistent"] == 1)
    else:
        pool = df["pair_id"].astype(str).unique()
        n = len(pool) if size is None else min(size, len(pool))
        rng = np.random.default_rng(seed)
        ids = list(rng.choice(pool, size=n, replace=False))
    return ids if size is None else ids[:size]


def selection_report(df):
    """Population counts for every arm - the planning numbers."""
    total = int(df["pair_id"].nunique())
    anom = int(df.loc[df["anomalous_drop"] == 1, "pair_id"].nunique())
    flip = int(df.loc[df["inconsistent"] == 1, "pair_id"].nunique())
    both = int(df.loc[(df["anomalous_drop"] == 1) & (df["inconsistent"] == 1),
                      "pair_id"].nunique())
    return {
        "hypotheses_total": total,
        "hypotheses_targeted": anom,
        "hypotheses_oracle": flip,
        "hypotheses_in_both": both,
        "targeted_share": anom / total if total else 0.0,
        "oracle_share": flip / total if total else 0.0,
        "overlap_of_targeted": both / anom if anom else 0.0,
        "rows_total": int(len(df)),
        "rows_anomalous": int((df["anomalous_drop"] == 1).sum()),
        "rows_inconsistent": int((df["inconsistent"] == 1).sum()),
    }


def union_across_models(model_keys, dataset_key, arm="targeted", split="all"):
    """One dataset, several models: the union of their selections.

    Paraphrases are model-independent - the generator verifies a candidate
    against the gold label, never against a model - so the same hypothesis
    selected by two models needs generating ONCE. Generating per dataset
    instead of per combination is the single largest saving available to
    Phase B, and this is where the union is formed.

    Returns (ordered ids, {model: ids}).
    """
    per_model, seen, union = {}, set(), []
    for model_key in model_keys:
        ids = select_arm(load_credibility(model_key, dataset_key, split), arm,
                         seed=0)
        per_model[model_key] = ids
        for pid in ids:
            if pid not in seen:
                seen.add(pid)
                union.append(pid)
    return union, per_model
