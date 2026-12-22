"""Derive WHICH combinations Phase B runs on, from Phase A's own verdict.

THE PROBLEM THIS REPLACES
    Every Phase B entry point used to carry a hand-typed list of the eight
    combinations the published study happened to use. That worked while the
    roster was fixed. It stops working the moment a model is added, and it
    fails in the worst possible way: a combination simply missing from a
    `--combos` string is not an error anywhere. compute_arm_budget writes no
    entry for it, and train_arm then dies on a KeyError after it has already
    loaded a model and started - or worse, the combination is quietly absent
    from the comparison and nobody notices the study covered less than it
    claims.

    With 7 models over 3 datasets there are 21 cells, and which of them are
    eligible is not known until Phase A has run. Hand-typing that list is a
    guaranteed source of error, so nothing hand-types it any more.

THE RULE, UNCHANGED FROM THE PUBLISHED STUDY
    Phase B runs on a combination if and only if Phase A's diagnosis returned
    the `generalization` verdict for it. That verdict means the paraphrases of
    flagged hypotheses landed where training data is thin, which is the only
    scenario whose instrument is data - and augmentation is a data
    instrument. A `classifier` verdict says only the decision moved, so adding
    data is not the fix, and a `representation` verdict says the encoder needs
    different pretraining. Running the intervention on those would test a
    remedy against a problem it does not address.

    This is exactly the gate the paper describes, now read from the artifact
    instead of transcribed by hand.

WHAT IT READS
    PhaseA/Step-4_Consistency-and-Diagnosis/results/<combo>/diagnosis.json
    field `credibility_verdict`

    The candidate grid is the cross product of the model and dataset
    registries (configs/models/*.yaml x configs/datasets/*.yaml), so a new
    model becomes visible here the moment its config exists - no list to
    update.

Run:  python eligibility.py                 (report the full grid)
      python eligibility.py --dataset SNLI  (one dataset)
"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

ELIGIBLE_VERDICT = "generalization"

DIAGNOSIS_DIR = (REPO_ROOT / "Research-Pipeline" / "PhaseA"
                 / "Step-4_Consistency-and-Diagnosis" / "results")
MODELS_CONFIG_DIR = REPO_ROOT / "configs" / "models"
DATASETS_CONFIG_DIR = REPO_ROOT / "configs" / "datasets"


def registry_models():
    """Every model with a config, in a stable order."""
    return sorted(p.stem for p in MODELS_CONFIG_DIR.glob("*.yaml"))


def registry_datasets():
    return sorted(p.stem for p in DATASETS_CONFIG_DIR.glob("*.yaml"))


def diagnosis_path(model_key, dataset_key):
    return DIAGNOSIS_DIR / f"{model_key}__{dataset_key}" / "diagnosis.json"


def verdict_of(model_key, dataset_key):
    """The Phase A verdict, or None when the diagnosis has not been produced.

    None and 'classifier' are different states and must not be conflated:
    'classifier' means Phase A ran and excluded the combination on purpose,
    None means Phase A has not run it yet. Callers report the two separately
    so a forgotten Phase A run can never be mistaken for a deliberate
    exclusion.
    """
    path = diagnosis_path(model_key, dataset_key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text()).get("credibility_verdict")
    except (json.JSONDecodeError, OSError):
        return None


def survey(dataset_key=None, models=None):
    """The full grid: every candidate cell with its verdict and eligibility."""
    datasets = [dataset_key] if dataset_key else registry_datasets()
    models = models or registry_models()
    rows = []
    for dataset in datasets:
        for model in models:
            v = verdict_of(model, dataset)
            rows.append({"combo": f"{model}__{dataset}",
                         "model": model,
                         "dataset": dataset,
                         "verdict": v,
                         "eligible": v == ELIGIBLE_VERDICT,
                         "diagnosed": v is not None})
    return rows


def eligible_combos(dataset_key=None, models=None, strict=True):
    """The combinations Phase B should run, newest diagnosis on disk.

    strict=True refuses to return a partial answer when some candidate cell
    has no diagnosis at all. A silently short list is the failure mode this
    module exists to remove, so the default is to stop and name the missing
    cells rather than proceed with whatever happens to be there.
    """
    rows = survey(dataset_key, models)
    undiagnosed = [r["combo"] for r in rows if not r["diagnosed"]]
    if strict and undiagnosed:
        raise SystemExit(
            "[eligibility] no Phase A diagnosis for:\n"
            + "".join(f"            {c}\n" for c in undiagnosed)
            + "          Phase B's gate is Phase A's verdict, so a missing\n"
              "          diagnosis is an unanswered question, not an exclusion.\n"
              "          Run Phase A for these, or pass --allow-undiagnosed to\n"
              "          proceed with only the cells that have been diagnosed.")
    return [r["combo"] for r in rows if r["eligible"]]


def report(dataset_key=None, models=None):
    """Human-readable grid - what runs, what does not, and why."""
    rows = survey(dataset_key, models)
    width = max((len(r["combo"]) for r in rows), default=20)
    lines = [f"{'combination'.ljust(width)}  {'verdict'.ljust(16)}  Phase B",
             f"{'-' * width}  {'-' * 16}  -------"]
    for r in rows:
        v = r["verdict"] or "NOT DIAGNOSED"
        mark = "RUN" if r["eligible"] else ("-- pending --" if not r["diagnosed"]
                                           else "skip")
        lines.append(f"{r['combo'].ljust(width)}  {v.ljust(16)}  {mark}")
    n_elig = sum(1 for r in rows if r["eligible"])
    n_undx = sum(1 for r in rows if not r["diagnosed"])
    lines.append("")
    lines.append(f"{len(rows)} candidate cell(s), {n_elig} eligible, "
                 f"{n_undx} not yet diagnosed")
    if n_elig:
        lines.append(f"arms to run: {n_elig} x 3 = {n_elig * 3} jobs")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None,
                        help="restrict the grid to one dataset")
    parser.add_argument("--combos-only", action="store_true",
                        help="print just the eligible combos, comma-separated "
                             "(for scripting)")
    parser.add_argument("--allow-undiagnosed", action="store_true",
                        help="do not stop when a candidate cell has no diagnosis")
    args = parser.parse_args()
    if args.combos_only:
        print(",".join(eligible_combos(args.dataset,
                                       strict=not args.allow_undiagnosed)))
    else:
        print(report(args.dataset))
