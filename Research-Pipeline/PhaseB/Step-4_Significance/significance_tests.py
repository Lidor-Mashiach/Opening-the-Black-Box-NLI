"""Phase B Step-4: per-combination significance for the targeted-vs-random claim.

WHY THIS STEP EXISTS
    The sign test over the eight combinations answers "is the DIRECTION
    replicable" and gives p = 0.0078 for 8 of 8. It deliberately throws away
    everything else: how large each win is, and that every win is measured on
    hundreds of thousands of PAIRED hypotheses. Dror et al. (2018), "The Hitchhiker's
    Guide to Testing Statistical Significance in Natural Language Processing",
    recommends choosing a test that matches the measure and the data design,
    and warns specifically about small differences between systems - which is
    exactly this case, with RFR gaps of 0.0069 to 0.0315.

    So this step adds the WITHIN-combination test the design calls for, and
    keeps the sign test as what it actually is: a replicability check ACROSS
    combinations.

THE DESIGN THAT DICTATES THE TEST
    Every arm is evaluated on the SAME hypotheses, with the same paraphrases
    (see Phase B - Method: the tested population is frozen at Phase A's).
    That makes the data paired at the hypothesis level, and the outcome per
    hypothesis is binary: did at least one of its paraphrases flip the answer
    - the RFR event itself. Paired plus binary is precisely McNemar's test.

    McNemar looks only at the DISCORDANT hypotheses - those one arm broke and
    the other did not:
        b = random flipped it, targeted did not   (targeted wins this one)
        c = targeted flipped it, random did not   (random wins this one)
    Hypotheses both arms broke, or neither broke, carry no information about
    which arm is better and are correctly ignored. The exact binomial form is
    used rather than the chi-square approximation - with b + c in the tens of
    thousands the two agree, and the exact test needs no large-sample excuse.

    A paired bootstrap over hypotheses accompanies it, giving a confidence
    interval on the RFR difference itself. McNemar answers "is the difference
    real", the bootstrap answers "how big is it, with what uncertainty" - the
    two questions a reader has, and the pair Dror et al. recommend reporting
    together.

WHAT IT READS
    Only prediction tables already on disk, plus the frozen gold labels. No
    model, no training, no GPU. Runs in minutes.

Run:  python significance_tests.py
      python significance_tests.py --combos BERT-base__SNLI
"""
import argparse
import json
import sys
from math import comb, lgamma
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]


def _phaseb_module(name):
    import importlib.util
    path = REPO_ROOT / "Research-Pipeline" / "PhaseB" / "common" / f"{name}.py"
    if not path.exists():
        raise SystemExit(f"[phase-b] missing module file:\n          {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


import numpy as np
import pandas as pd

from common.logging_utils import banner, log

C = _phaseb_module("phaseb_context")

OUT_DIR = C.PHASE_B_DIR / "results" / "significance"
STEP2_DIRNAME = "Step-2_Paraphrase-Inference"
ARMS = ("baseline", "random", "targeted", "oracle")
N_BOOTSTRAP = 10000


def exact_mcnemar_p(b, c):
    """Two-sided exact McNemar p-value, computed in log space.

    Under the null that neither arm is more likely to break a discordant
    hypothesis, each of the b + c discordant cases is a fair coin flip, so
    the p-value is the two-sided binomial tail. Returns 1.0 when there are no
    discordant pairs, which is the correct "no evidence either way".

    The tail is accumulated with log-gamma rather than with binomial
    coefficients directly: at this study's scale b + c runs into the tens of
    thousands, where comb(n, i) overflows the float range long before the
    sum is finished. Working in logs keeps every term representable, and
    log-sum-exp recovers the total without ever forming the huge intermediate
    values.
    """
    n = b + c
    if n == 0:
        return 1.0
    lo = min(b, c)
    # log P(X = i) for X ~ Binomial(n, 0.5), i = 0..lo
    log2 = float(np.log(2.0))
    log_terms = np.array([
        lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) - n * log2
        for i in range(lo + 1)
    ])
    m = log_terms.max()
    log_tail = m + np.log(np.exp(log_terms - m).sum())
    return float(min(1.0, 2.0 * np.exp(log_tail)))


def flip_flags(predictions_csv, gold_df):
    """Per hypothesis: did AT LEAST ONE paraphrase flip the answer?

    This is the event RFR counts, so testing it tests RFR directly rather
    than a proxy for it.
    """
    df = pd.read_csv(predictions_csv)
    df["pair_id"] = df["pair_id"].astype(str)
    before = len(df)
    df = df.merge(gold_df, on=["pair_id", "para_idx"], how="inner")
    if len(df) != before:
        raise SystemExit(
            f"[phase-b] {predictions_csv}: {before - len(df)} rows lost their "
            f"gold label - the tested population must match Phase A's exactly")
    df["changed"] = (df["hypothesis_pred"] != df["paraphrase_pred"]).astype(int)
    return df.groupby("pair_id")["changed"].max()


def paired_bootstrap(flags_a, flags_b, n_boot, seed):
    """Bootstrap CI for RFR(a) - RFR(b), resampling HYPOTHESES together.

    Both arms are resampled on the SAME drawn hypotheses each iteration,
    which is what preserves the pairing - resampling them independently
    would discard the very structure that makes the comparison sensitive.
    """
    a = flags_a.to_numpy(dtype=np.float64)
    b = flags_b.to_numpy(dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = a[idx].mean() - b[idx].mean()
    return (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)),
            float(diffs.mean()))


def gold_labels(model_key, dataset_key):
    path = C.REPO_ROOT / "Runtime-Data" / model_key / dataset_key / "paraphrases_used.csv"
    if not path.exists():
        raise SystemExit(f"[phase-b] missing gold-label source: {path}")
    df = pd.read_csv(path, keep_default_na=False,
                     usecols=["pair_id", "para_idx", "label"])
    df["pair_id"] = df["pair_id"].astype(str)
    return df


def combo_tests(model_key, dataset_key, seed):
    combo = f"{model_key}__{dataset_key}"
    ctx = C.resolve(model_key, dataset_key, require_checkpoint=False)
    gold_df = gold_labels(model_key, dataset_key)

    flags = {}
    for arm in ARMS:
        path = (Path(ctx["phase_a"]["predictions"]) if arm == "baseline" else
                C.arm_phase_dir(arm) / STEP2_DIRNAME / "results" / combo
                / "paraphrase_predictions.csv")
        if not Path(path).exists():
            log("SKIP", f"{combo}: no predictions for arm '{arm}'")
            continue
        flags[arm] = flip_flags(path, gold_df)

    if "targeted" not in flags or "random" not in flags:
        return None

    # every arm must cover the identical hypothesis set, or the pairing is a lie
    index = flags["targeted"].index
    for arm, f in flags.items():
        if not f.index.equals(index):
            raise SystemExit(
                f"[phase-b] {combo}: arm '{arm}' covers a different hypothesis "
                f"set than 'targeted' - the arms are not paired and no paired "
                f"test is valid on them")

    rows = []
    for other in ("random", "baseline", "oracle"):
        if other not in flags:
            continue
        t = flags["targeted"].to_numpy()
        o = flags[other].to_numpy()
        b = int(((o == 1) & (t == 0)).sum())   # targeted saved it
        c = int(((t == 1) & (o == 0)).sum())   # targeted broke it
        p = exact_mcnemar_p(b, c)
        lo, hi, mean_diff = paired_bootstrap(flags["targeted"], flags[other],
                                             N_BOOTSTRAP, seed)
        rows.append({
            "combo": combo,
            "comparison": f"targeted_vs_{other}",
            "hypotheses": int(len(index)),
            "rfr_targeted": float(t.mean()),
            f"rfr_{other}": float(o.mean()),
            "rfr_difference": float(t.mean() - o.mean()),
            "discordant_favoring_targeted": b,
            "discordant_favoring_other": c,
            "mcnemar_exact_p": p,
            "significant_at_0.05": bool(p < 0.05),
            "bootstrap_ci_low": lo,
            "bootstrap_ci_high": hi,
            "bootstrap_mean_difference": mean_diff,
            "bootstrap_ci_excludes_zero": bool(lo < 0 and hi < 0) or bool(lo > 0 and hi > 0),
        })
    return rows


def sign_test_p(wins, n):
    """Two-sided sign test across combinations - the replicability check.

    n is the number of combinations (eight here), so plain binomial
    coefficients are safe at this scale.
    """
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, n - wins) + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def main(combos, seed):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for combo in combos:
        model_key, dataset_key = combo.split("__")
        banner("PHASE-B", "significance tests", model_key, dataset_key)
        rows = combo_tests(model_key, dataset_key, seed)
        if rows is None:
            log("SKIP", f"{combo}: targeted or random arm missing")
            continue
        all_rows.extend(rows)
        for r in rows:
            if r["comparison"] != "targeted_vs_random":
                continue
            log("PHASE-B", f"  {r['hypotheses']:,} paired hypotheses, "
                f"RFR targeted {r['rfr_targeted']:.4f} vs random "
                f"{r['rfr_random']:.4f}", model_key, dataset_key)
            log("PHASE-B", f"  discordant: {r['discordant_favoring_targeted']:,} "
                f"favour targeted, {r['discordant_favoring_other']:,} favour "
                f"random -> exact McNemar p = {r['mcnemar_exact_p']:.3g}",
                model_key, dataset_key)
            log("PHASE-B", f"  bootstrap 95% CI on the difference: "
                f"[{r['bootstrap_ci_low']:+.4f}, {r['bootstrap_ci_high']:+.4f}]"
                f"{' - excludes zero' if r['bootstrap_ci_excludes_zero'] else ''}",
                model_key, dataset_key)

    if not all_rows:
        raise SystemExit("[phase-b] no completed arm pairs found")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "significance_tests.csv", index=False)

    tvr = df[df.comparison == "targeted_vs_random"]
    wins = int((tvr.rfr_difference < 0).sum())
    n = len(tvr)
    sig = int(tvr["significant_at_0.05"].sum())
    summary = {
        "combinations_tested": n,
        "combinations_where_targeted_beats_random": wins,
        "sign_test_p_across_combinations": sign_test_p(wins, n),
        "combinations_individually_significant_at_0.05": sig,
        "max_mcnemar_p_among_them": float(tvr.mcnemar_exact_p.max()),
        "bootstrap_iterations": N_BOOTSTRAP,
        "seed": seed,
        "note": ("McNemar is computed within each combination on paired "
                 "hypotheses. The sign test is the replicability check across "
                 "combinations, not a substitute for the within-combination "
                 "tests."),
    }
    (OUT_DIR / "significance_summary.json").write_text(json.dumps(summary, indent=2))

    log("PHASE-B", f"targeted beats random in {wins}/{n} combinations "
        f"(sign test p = {summary['sign_test_p_across_combinations']:.4f})")
    log("PHASE-B", f"individually significant at 0.05: {sig}/{n} "
        f"(largest p = {summary['max_mcnemar_p_among_them']:.3g})")
    log("PHASE-B", f"written -> {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combos", default=None,
                        help="comma-separated MODEL__DATASET list. Omit to test "
                             "every combination Phase A gave the "
                             "'generalization' verdict.")
    parser.add_argument("--strict", action="store_true",
                        help="refuse to run if any candidate cell has no "
                             "Phase A diagnosis yet")
    parser.add_argument("--seed", type=int, default=1238762169,
                        help="bootstrap seed - defaults to the attached Phase A run's")
    args = parser.parse_args()
    if args.combos:
        combos = [c.strip() for c in args.combos.split(",")]
    else:
        # The sign test counts how many combinations move the same way, so a
        # missing one changes the reported p-value. The set must therefore be
        # derived, never transcribed.
        E = _phaseb_module("eligibility")
        print(E.report())
        print()
        rows = E.survey()
        pending = [r["combo"] for r in rows if not r["diagnosed"]]
        if pending and args.strict:
            parser.error(f"--strict: no Phase A diagnosis for {', '.join(pending)}")
        if pending:
            log("WARN", f"not yet diagnosed and therefore NOT tested: "
                f"{', '.join(pending)} - the sign test is over the combinations "
                f"actually present")
        combos = [r["combo"] for r in rows if r["eligible"]]
        if not combos:
            parser.error("no combination has the 'generalization' verdict")
    main(combos, args.seed)
