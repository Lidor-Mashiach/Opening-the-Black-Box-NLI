"""Build every analysis CSV from the per-seed records. Reads nothing heavy.

WHY IT CAN RUN AT ANY TIME
    The records are self-contained: each holds every number its (combination,
    seed) run produced. So this needs no checkpoint, no encoding, no runtime
    data - all of which were released the moment their seed was sealed. It can
    be run after every seed, or once at the very end, and gives the same
    answer either way.

    That is the property that makes the study extensible. Appending a seed to
    configs/seeds.json, or a model to configs/models/, costs only the runs for
    the new cells. Nothing already recorded is invalidated and nothing is
    recomputed.

WHAT IT WRITES
    PhaseA/Step-4.../results/
        phase_a_runs.csv       one row per (model, dataset, seed) - the raw
                               sample, which is what any later re-analysis or
                               figure should be built from
        phase_a_summary.csv    per (model, dataset): mean, std and n over the
                               seeds, for every numeric column, plus the set
                               of verdicts / regions / scenarios observed
    PhaseB/results/
        phase_b_runs.csv       one row per (model, dataset, seed, arm), plus
                               the exemption rows where Phase A did not
                               qualify
        phase_b_summary.csv    per (model, dataset, arm): mean, std and n
        phase_b_improvement.csv  per (model, dataset): the targeted-minus-
                               random deltas that carry the claim, with mean
                               and std over seeds

    Standard deviation is the SAMPLE deviation (ddof=1) and is left empty for
    n=1, because a single observation has no spread and reporting 0.0 would
    read as perfect stability.

NO METRIC IS COMPUTED HERE
    Every value is copied from a record, which copied it from the artifact the
    pipeline step wrote. This file only groups and averages.

FAILED RUNS ARE EXCLUDED - BY A RULE FIXED IN ADVANCE
    A fine-tuning run is FAILED when its held-out accuracy is no better than
    always answering the majority class (Dodge et al., 2020; Mosbach et al.,
    2021). Such a model predicts one class for everything, so it never flips
    on a paraphrase: RFR 0, PC 1, verdict no_problem - numbers that describe
    a constant function, not a model. The rule here: test accuracy <= the
    majority-class share of that dataset's test split + FAILED_RUN_MARGIN.
    A failed run stays in phase_a_runs.csv, flagged `failed_run`, and is
    left out of every summary and of every Phase B table.

Run:  python aggregate_seeds.py
      python aggregate_seeds.py --phase A
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

import pandas as pd

from common.config_loader import list_dataset_keys, list_model_keys
from common.logging_utils import banner, log
from common import seed_registry

PHASE_A_RESULTS = seed_registry.PHASE_A_RESULTS
FAILED_RUN_MARGIN = 0.01        # one accuracy point above the majority class
PHASE_B_RESULTS = REPO_ROOT / "Research-Pipeline" / "PhaseB" / "results"

ID_COLS = ("model", "dataset", "seed")
# Columns that are labels, not quantities: averaging them is meaningless, so
# the summary reports the SET of values seen across seeds instead. A set with
# more than one member is itself a finding - it says the diagnosis moved.
TEXT_COLS = ("credibility_verdict", "credibility_scenario",
             "layer_distance_region", "scenario_measured_on")


def _flatten(prefix, value, out):
    """One record -> flat columns. Nested dicts become dotted names."""
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else k, v, out)
    elif isinstance(value, (list, tuple)):
        out[prefix] = json.dumps(value)
    else:
        out[prefix] = value


def load_phase_a_rows():
    rows = []
    for model in list_model_keys():
        for dataset in list_dataset_keys():
            for seed in seed_registry.completed_seeds(model, dataset, "A"):
                rec = seed_registry.read_phase_a_record(model, dataset, seed)
                if rec is None:
                    continue
                flat = {}
                _flatten("", rec, flat)
                flat.update({"model": model, "dataset": dataset, "seed": seed})
                # promote the fields the analysis reaches for most
                for src, dst in (("diagnosis.credibility_verdict", "credibility_verdict"),
                                 ("diagnosis.credibility_scenario", "credibility_scenario"),
                                 ("diagnosis.layer_distance_region", "layer_distance_region"),
                                 ("diagnosis.crossing_layer", "crossing_layer"),
                                 ("diagnosis.signals_agree", "signals_agree")):
                    if src in flat:
                        flat[dst] = flat[src]
                rows.append(flat)
    return pd.DataFrame(rows)


def load_phase_b_rows():
    arm_rows, exempt_rows = [], []
    for model in list_model_keys():
        for dataset in list_dataset_keys():
            for seed in seed_registry.completed_seeds(model, dataset, "B"):
                path = seed_registry.phase_b_record(model, dataset, seed)
                rec = json.loads(path.read_text())
                base = {"model": model, "dataset": dataset, "seed": seed,
                        "credibility_verdict": rec.get("credibility_verdict"),
                        "needs_phase_b": rec.get("needs_phase_b")}
                if not rec.get("needs_phase_b"):
                    exempt_rows.append({**base, "arm": None})
                    continue
                for arm, summary in (rec.get("arms") or {}).items():
                    flat = {}
                    _flatten("", summary, flat)
                    arm_rows.append({**base, "arm": arm, **flat})
    return pd.DataFrame(arm_rows), pd.DataFrame(exempt_rows)


def load_phase_b_significance():
    """One row per (model, dataset, seed, comparison) - the per-seed tests.

    phase_b_gate.py computes RFR and the paired tests when a seed is sealed,
    because the prediction tables they come from are overwritten by the next
    seed. So the records are the only place these numbers survive, and this
    is where they become a table.
    """
    rows = []
    for model in list_model_keys():
        for dataset in list_dataset_keys():
            for seed in seed_registry.completed_seeds(model, dataset, "B"):
                rec = json.loads(seed_registry.phase_b_record(model, dataset, seed).read_text())
                for comparison, stats in (rec.get("significance") or {}).items():
                    rows.append({"model": model, "dataset": dataset, "seed": seed,
                                 "comparison": comparison, **stats})
    return pd.DataFrame(rows)

def sign_test_across_combinations(sig):
    """Does targeted beat random in MORE combinations than chance would give?

    The within-combination question - is this difference real - is McNemar's,
    per seed. This is the other one: is the DIRECTION replicable across models
    and datasets. One vote per combination: targeted wins it when its RFR,
    averaged over that combination's seeds, is below random's. A combination
    whose mean difference is exactly zero is a tie and casts no vote, as the
    sign test requires. Combinations Phase A exempted have no arms and no vote.
    """
    import importlib.util
    path = (REPO_ROOT / "Research-Pipeline" / "PhaseB" / "Step-4_Significance"
            / "significance_tests.py")
    spec = importlib.util.spec_from_file_location("_sig_for_sign_test", path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)

    tvr = sig[sig["comparison"] == "targeted_vs_random"]
    per = (tvr.groupby(["model", "dataset"])
              .agg(n_seeds=("seed", "nunique"),
                   mean_rfr_difference=("rfr_difference", "mean"),
                   seeds_targeted_won=("rfr_difference", lambda s: int((s < 0).sum())))
              .reset_index())
    per["vote"] = per["mean_rfr_difference"].map(
        lambda d: "targeted" if d < 0 else ("random" if d > 0 else "tie"))
    votes = per[per["vote"] != "tie"]
    wins, n = int((votes["vote"] == "targeted").sum()), int(len(votes))
    summary = {"combinations_voting": n, "combinations_tied": int((per["vote"] == "tie").sum()),
               "targeted_wins": wins, "random_wins": n - wins,
               "sign_test_p_two_sided": S.sign_test_p(wins, n),
               "vote_rule": "mean over seeds of RFR(targeted) - RFR(random) < 0"}
    return per, summary

def majority_share(dataset):
    """Accuracy of always answering the most frequent label, on the TEST split."""
    from common.config_loader import load_config
    from common import data_loading
    labels = pd.Series(data_loading.load_nli(load_config(None, dataset), "test")["label"])
    return float(labels.value_counts(normalize=True).max())


def flag_failed_runs(df):
    """Add majority_class_share + failed_run to the Phase A rows (see docstring)."""
    df = df.copy()
    df["majority_class_share"] = df["dataset"].map(
        {d: majority_share(d) for d in df["dataset"].unique()})
    df["failed_run"] = df["report.test_accuracy"] <= df["majority_class_share"] + FAILED_RUN_MARGIN
    return df


def failed_run_keys():
    """(model, dataset, seed) of every failed Phase A run."""
    df = load_phase_a_rows()
    if df.empty:
        return set()
    df = flag_failed_runs(df)
    return {(r.model, r.dataset, r.seed) for r in df[df.failed_run].itertuples()}


def drop_failed(df, failed):
    """Rows of failed runs removed - for any table keyed by model/dataset/seed."""
    if df.empty or not failed:
        return df
    keep = [(m, d, s) not in failed for m, d, s in zip(df["model"], df["dataset"], df["seed"])]
    return df[keep]


def summarize(df, group_cols):
    """mean / std / n per group, for numeric columns. std empty at n=1."""
    if df.empty:
        return pd.DataFrame()
    numeric = [c for c in df.columns
               if c not in ID_COLS + group_cols + TEXT_COLS + ("arm",)
               and pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for keys, group in df.groupby(list(group_cols), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["n_seeds"] = int(group["seed"].nunique())
        row["seeds"] = ",".join(str(s) for s in sorted(group["seed"].unique()))
        for col in numeric:
            values = group[col].dropna()
            if values.empty:
                continue
            row[f"{col}_mean"] = float(values.mean())
            # SAMPLE std: undefined for one observation, and 0.0 there would
            # read as perfect stability rather than as no information
            row[f"{col}_std"] = (float(values.std(ddof=1))
                                 if len(values) > 1 else None)
        for col in TEXT_COLS:
            if col in group.columns:
                seen = sorted({str(v) for v in group[col].dropna().unique()})
                if seen:
                    row[f"{col}_values"] = "|".join(seen)
                    row[f"{col}_stable"] = len(seen) == 1
        out.append(row)
    return pd.DataFrame(out)


def improvement_table(arms):
    """targeted minus random, per (model, dataset, seed), then over seeds.

    This is the quantity the extension claims: the intervention's gain at a
    MATCHED row budget, so the difference is attributable to the selection
    signal rather than to the amount of added data. Reported per seed first,
    so its spread across seeds is visible rather than hidden inside a mean.
    """
    if arms.empty:
        return pd.DataFrame()
    metrics = [c for c in ("relaxed_fooling_rate", "strict_fooling_rate",
                           "paraphrastic_consistency", "pattern_accuracy",
                           "test_accuracy", "validation_accuracy",
                           "consistent_share")
               if c in arms.columns]
    if not metrics:
        return pd.DataFrame()
    wide = arms.pivot_table(index=["model", "dataset", "seed"], columns="arm",
                            values=metrics, aggfunc="first")
    rows = []
    for (model, dataset, seed), r in wide.iterrows():
        row = {"model": model, "dataset": dataset, "seed": seed}
        for m in metrics:
            for a in ("baseline", "targeted", "random", "oracle"):
                if (m, a) in r.index:
                    row[f"{m}_{a}"] = r[(m, a)]
            if (m, "targeted") in r.index and (m, "random") in r.index:
                row[f"{m}_targeted_minus_random"] = r[(m, "targeted")] - r[(m, "random")]
        rows.append(row)
    per_seed = pd.DataFrame(rows)
    summary = summarize(per_seed, ("model", "dataset"))
    return per_seed, summary


def main(phase):
    banner("AGGREGATE", "rebuilding every analysis CSV from the seed records")

    if phase in ("A", "both"):
        df = load_phase_a_rows()
        if df.empty:
            log("WARN", "no Phase A records yet - nothing to aggregate")
        else:
            PHASE_A_RESULTS.mkdir(parents=True, exist_ok=True)
            df = flag_failed_runs(df)
            runs = PHASE_A_RESULTS / "phase_a_runs.csv"
            df.sort_values(["model", "dataset", "seed"]).to_csv(runs, index=False)
            for _, r in df[df.failed_run].iterrows():
                log("NOTE", f"{r['model']} x {r['dataset']} seed {r['seed']}: FAILED RUN - "
                    f"test accuracy {r['report.test_accuracy']:.4f} <= majority class "
                    f"{r['majority_class_share']:.4f} + {FAILED_RUN_MARGIN} - excluded from "
                    f"every summary (kept, flagged, in {runs.name})")
            summary = summarize(df[~df.failed_run].drop(columns=["failed_run"]),
                                ("model", "dataset"))
            summary.to_csv(PHASE_A_RESULTS / "phase_a_summary.csv", index=False)
            log("AGGREGATE", f"Phase A: {len(df)} run(s) over "
                f"{df.groupby(['model','dataset']).ngroups} combination(s) -> "
                f"{runs.name}, phase_a_summary.csv")
            unstable = summary[summary.get("credibility_verdict_stable") == False] \
                if "credibility_verdict_stable" in summary.columns else pd.DataFrame()
            for _, r in unstable.iterrows():
                log("NOTE", f"{r['model']} x {r['dataset']}: verdict varies "
                    f"across seeds ({r['credibility_verdict_values']}) - a "
                    f"result about diagnostic stability, not an error")

    if phase in ("B", "both"):
        failed = failed_run_keys()
        arms, exempt = load_phase_b_rows()
        arms, exempt = drop_failed(arms, failed), drop_failed(exempt, failed)
        PHASE_B_RESULTS.mkdir(parents=True, exist_ok=True)
        combined = pd.concat([arms, exempt], ignore_index=True) \
            if not (arms.empty and exempt.empty) else pd.DataFrame()
        if combined.empty:
            log("WARN", "no Phase B records yet - nothing to aggregate")
            return
        combined.sort_values(["model", "dataset", "seed", "arm"],
                             na_position="first").to_csv(
            PHASE_B_RESULTS / "phase_b_runs.csv", index=False)
        summarize(arms, ("model", "dataset", "arm")).to_csv(
            PHASE_B_RESULTS / "phase_b_summary.csv", index=False)
        result = improvement_table(arms)
        if isinstance(result, tuple):
            per_seed, summary = result
            per_seed.to_csv(PHASE_B_RESULTS / "phase_b_improvement_per_seed.csv",
                            index=False)
            summary.to_csv(PHASE_B_RESULTS / "phase_b_improvement.csv", index=False)
        sig = drop_failed(load_phase_b_significance(), failed)
        if not sig.empty:
            sig.sort_values(["model", "dataset", "seed", "comparison"]).to_csv(
                PHASE_B_RESULTS / "phase_b_significance_per_seed.csv", index=False)
            per, summary = sign_test_across_combinations(sig)
            per.to_csv(PHASE_B_RESULTS / "phase_b_sign_test_per_combination.csv", index=False)
            (PHASE_B_RESULTS / "phase_b_sign_test.json").write_text(json.dumps(summary, indent=2))
            log("AGGREGATE", f"sign test: targeted wins {summary['targeted_wins']} of "
                f"{summary['combinations_voting']} combination(s), "
                f"p = {summary['sign_test_p_two_sided']:.4g}")
        log("AGGREGATE", f"Phase B: {len(arms)} arm row(s), {len(exempt)} "
            f"exemption(s) -> phase_b_runs.csv, phase_b_summary.csv, "
            f"phase_b_improvement.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["A", "B", "both"], default="both")
    args = parser.parse_args()
    main(args.phase)
