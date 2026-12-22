"""Phase B Step-1: fix the row budget every arm is trimmed to.

WHAT CHANGED, AND WHY THIS FILE IS SMALLER THAN IT WAS
    Generation used to live in Phase B: each run produced a fresh pool for the
    union of whatever arms of whatever combinations were eligible that run, and
    this script merged those shards before computing the budget. That made the
    pool a function of the model roster - add a model and the pool no longer
    covered what the experiment needed.

    The pool is now a dataset-level static asset, built once over EVERY
    hypothesis in the evaluation bank by
    setup-files/Paraphrase-Generator/generate_augmentation.py. Nothing is
    generated or merged here any more. What remains is the one thing that
    genuinely belongs to Phase B, because it depends on the credibility tables
    that only exist after Phase A has run: how many rows each arm may add.

THE BUDGET, AND WHY IT DECIDES THE EXPERIMENT
    The arms select hypotheses by different criteria, and the augmentation bank
    keeps whatever verified - so one arm can end up with more TRAINING ROWS
    than another purely because its sentences paraphrased more easily. If that
    arm then wins, nobody can say whether the criterion or the extra data did
    it.

    THE CLAIM is `targeted` against `random`, and those two are held to the
    same number of rows: the smaller of the two. They come out within half a
    percent of each other in practice, because `random` draws exactly as many
    hypotheses as `targeted` selected and the yield per hypothesis is uniform,
    so the trim is a rounding correction rather than a cut.

    THE ORACLE arm is a ceiling reference, not the claim, and it is sized
    differently on purpose. It selects the hypotheses whose paraphrases
    actually flipped, and that is a different population by construction -
    fewer on most combinations, more on ANLI. Forcing all three arms down to
    the oracle's size would cut the primary comparison to accommodate a
    secondary reference, so the oracle keeps its own row count, which is
    recorded, and the comparison reports the ceiling ratio with the size
    difference stated beside it.

    The trim removes the HIGHEST `para_idx` first, across all hypotheses, so
    the fifth paraphrase goes from everyone before anyone loses a fourth.
    Coverage stays uniform and the choice is deterministic.

Run:  python compute_arm_budget.py --dataset SNLI --combos BERT-base__SNLI
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]


def _phaseb_module(name):
    """Load a Phase B sibling module by ABSOLUTE path.

    Loading by path cannot be shadowed, cannot depend on the working
    directory, and when a file really is missing it names the exact path.
    """
    import importlib.util
    path = REPO_ROOT / "Research-Pipeline" / "PhaseB" / "common" / f"{name}.py"
    if not path.exists():
        raise SystemExit(f"[phase-b] missing module file:\n          {path}\n"
                         f"          The Phase B package is incomplete - "
                         f"re-extract it over the repository root.")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


import pandas as pd

from common import atomic_io
from common.logging_utils import banner, log

C = _phaseb_module("phaseb_context")
S = _phaseb_module("select_hypotheses")
E = _phaseb_module("eligibility")


def trim_to_budget(df, budget):
    """Keep `budget` rows, dropping the highest para_idx first.

    Uniform by construction: every hypothesis loses its last paraphrase
    before any hypothesis loses its second-to-last.
    """
    if len(df) <= budget:
        return df
    ordered = df.sort_values(["para_idx", "pair_id"],
                             ascending=[True, True]).reset_index(drop=True)
    return ordered.iloc[:budget].sort_values(["pair_id", "para_idx"]).reset_index(drop=True)


def resolve_combos(dataset_key, explicit, strict):
    """Hand-typed list if given, otherwise Phase A's verdict decides.

    The grid is always printed. A combination missing from a hand-typed
    --combos string is invisible everywhere downstream, so the full picture
    goes on screen before any work starts, whichever path produced the list.
    """
    print(E.report(dataset_key))
    print()
    if explicit:
        combos = [c.strip() for c in explicit.split(",")]
        log("PHASE-B", f"using the {len(combos)} hand-specified combination(s)",
            dataset=dataset_key)
        return combos
    rows = E.survey(dataset_key)
    pending = [r["combo"] for r in rows if not r["diagnosed"]]
    if pending and strict:
        raise SystemExit(f"[phase-b] --strict: no Phase A diagnosis for "
                         f"{', '.join(pending)}")
    if pending:
        log("WARN", f"not yet diagnosed and therefore NOT covered: "
            f"{', '.join(pending)} - run Phase A for them, or pass --strict to "
            f"make this fatal", dataset=dataset_key)
    combos = [r["combo"] for r in rows if r["eligible"]]
    if not combos:
        raise SystemExit(f"[phase-b] no combination on {dataset_key} has the "
                         f"'generalization' verdict - nothing for Phase B to do")
    log("PHASE-B", f"eligible on {dataset_key}: {', '.join(combos)}",
        dataset=dataset_key)
    return combos


def main(dataset_key, combos):
    banner("PHASE-B", "fixing the arm row budgets", dataset=dataset_key)

    pool_csv = C.augmentation_bank_csv(dataset_key)
    if not pool_csv.exists():
        raise SystemExit(
            f"[phase-b] no augmentation bank at {pool_csv}\n"
            f"          It is built once per dataset by\n"
            f"            setup-files/Paraphrase-Generator/generate_augmentation.py\n"
            f"          and assembled by merge_augmentation_shards.py.")
    pool = pd.read_csv(pool_csv, keep_default_na=False)
    pool["pair_id"] = pool["pair_id"].astype(str)
    log("PHASE-B", f"augmentation bank: {len(pool):,} rows over "
        f"{pool.pair_id.nunique():,} hypotheses (mean "
        f"{len(pool)/pool.pair_id.nunique():.2f}) <- {pool_csv}",
        dataset=dataset_key)

    budgets, contexts = {}, {}
    for combo in combos:
        model_key = combo.split("__")[0]
        # Resolved PER COMBINATION. This used to resolve the FIRST
        # combination once and reuse its run_seed for every combination in
        # the list. Each combination advances through the seed registry on
        # its own, so two models are routinely on different seeds - and the
        # random arm here was then drawn under ANOTHER model's seed, so the
        # budget no longer matched the draw train_arm.py makes for its arm.
        # The sbatch jobs pass a single combination, which hid it.
        ctx = C.resolve(model_key, dataset_key, require_checkpoint=False)
        contexts[combo] = ctx
        df = S.load_credibility(model_key, dataset_key)
        targeted = S.select_arm(df, "targeted", ctx["run_seed"])
        sizes, counts, uncovered = {}, {}, {}
        for arm in C.ARMS:
            ids = set(S.select_arm(df, arm, C.arm_seed(ctx["run_seed"], arm),
                                   size=len(targeted) if arm == "random" else None))
            counts[arm] = len(ids)
            sizes[arm] = int(pool["pair_id"].isin(ids).sum())
            uncovered[arm] = len(ids - set(pool["pair_id"].unique()))
        # the claim is targeted vs random - those two are matched to each other
        primary = min(sizes["targeted"], sizes["random"])
        per_arm = {"targeted": primary, "random": primary,
                   "oracle": sizes["oracle"]}
        budgets[combo] = {"rows_per_arm": per_arm,
                          "primary_budget": primary,
                          "available_rows": sizes,
                          "hypotheses_per_arm": counts,
                          "hypotheses_targeted": len(targeted),
                          "hypotheses_without_augmentation": uncovered,
                          "oracle_over_primary": sizes["oracle"] / primary if primary else 0.0}
        log("PHASE-B", f"{combo}: available rows {sizes}", dataset=dataset_key)
        log("PHASE-B", f"{combo}: targeted and random both trimmed to "
            f"{primary:,} - the claim is measured at equal size",
            dataset=dataset_key)
        log("PHASE-B", f"{combo}: oracle keeps its own {sizes['oracle']:,} rows "
            f"({sizes['oracle']/primary:.0%} of the primary budget) - it is a "
            f"ceiling reference, and forcing it on the others would cut the "
            f"claim to fit it", dataset=dataset_key)
        if any(uncovered.values()):
            log("WARN", f"{combo}: hypotheses with no augmentation row "
                f"{uncovered} - these verified nothing when the augmentation "
                f"bank was built and simply contribute no training rows",
                dataset=dataset_key)

    # One file PER COMBINATION, never one shared file per dataset - see
    # phaseb_context.arm_budget_json for why. Each file also records the
    # Phase A seed its budget was computed under, so train_arm.py can refuse
    # a budget left over from an earlier seed.
    for combo, entry in budgets.items():
        ctx = contexts[combo]
        payload = {"dataset": dataset_key, "combo": combo,
                   "phase_a_run": ctx["run_id"], "run_seed": ctx["run_seed"],
                   "augmentation_bank": str(pool_csv),
                   "pool_rows": int(len(pool)),
                   "pool_hypotheses": int(pool.pair_id.nunique()),
                   "budgets": {combo: entry}}
        out = C.arm_budget_json(dataset_key, combo)
        atomic_io.write_json(out, payload)
        log("PHASE-B", f"{combo}: budget for seed {ctx['run_seed']} -> {out}",
            dataset=dataset_key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["SNLI", "MNLI", "ANLI"])
    parser.add_argument("--combos", default=None,
                        help="comma-separated MODEL__DATASET list. Omit to use "
                             "every combination Phase A gave the "
                             "'generalization' verdict on this dataset.")
    parser.add_argument("--strict", action="store_true",
                        help="refuse to run if any candidate cell has no "
                             "Phase A diagnosis yet")
    args = parser.parse_args()
    main(args.dataset,
         resolve_combos(args.dataset, args.combos, args.strict))
