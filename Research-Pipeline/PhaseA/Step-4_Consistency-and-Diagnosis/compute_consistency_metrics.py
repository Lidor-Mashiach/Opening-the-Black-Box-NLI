"""Step-4a: the four output-consistency metrics, per (model, dataset) pair.

Relaxed and Strict Fooling Rate (anchor paper, Arakelyan et al. 2024),
Paraphrastic Consistency (Srikanth et al. 2024) and Pattern Accuracy (MERGE,
Zgreaban et al. 2025) - all four computed exactly as their source papers
define them, via eval_metrics/.

GOLD LABELS. The source definitions score a paraphrase's prediction against
the TRUE label of the underlying problem, not against the hypothesis's own
prediction. This project's evaluation population happens to make the two
equal - only hypotheses the model already answers correctly are tested, so
`hypothesis_pred` in paraphrase_predictions.csv equals the gold label by
construction - but the label is still read from the frozen bank
(paraphrases_used.csv) explicitly rather than assumed, so this script keeps
working correctly even if that population design ever changes.

Read only, CPU only, minutes: this recomputes from paraphrase_predictions.csv
and paraphrases_used.csv, both already on disk. No model, no paraphrase, and
no training run is touched.

Run:  python compute_consistency_metrics.py            (all combinations)
      python compute_consistency_metrics.py --models BERT-base --datasets SNLI
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

import pandas as pd

from common import atomic_io

from common.config_loader import (list_dataset_keys, list_model_keys,
                                  load_config, step_results_dir)
from eval_metrics import (pattern_accuracy, pattern_accuracy_family,
                          paraphrastic_consistency, relaxed_fooling_rate,
                          relaxed_fooling_rate_per_row, strict_fooling_rate,
                          strict_fooling_rate_per_row)

STEP2_DIRNAME = "Step-2_Paraphrase-Inference"


def _gold_labels(model_key, dataset_key):
    """(pair_id, para_idx) -> true label, from the frozen evaluation bank."""
    path = REPO_ROOT / "Runtime-Data" / model_key / dataset_key / "paraphrases_used.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, keep_default_na=False, usecols=["pair_id", "para_idx", "label"])
    df["pair_id"] = df["pair_id"].astype(str)
    return df


def combo_metrics(model_key, dataset_key):
    cfg = load_config(model_key, dataset_key)
    csv_path = step_results_dir(STEP2_DIRNAME, cfg) / "paraphrase_predictions.csv"
    if not csv_path.exists():
        print(f"[step-4] SKIP {model_key} x {dataset_key}: Step-2 output missing")
        return None
    df = pd.read_csv(csv_path)
    df["pair_id"] = df["pair_id"].astype(str)

    gold = _gold_labels(model_key, dataset_key)
    if gold is None:
        print(f"[step-4] SKIP {model_key} x {dataset_key}: no frozen bank "
              f"(Runtime-Data/{model_key}/{dataset_key}/paraphrases_used.csv) "
              f"to read gold labels from")
        return None
    before = len(df)
    m = metrics_from_predictions(df, gold)
    if m["paraphrase_rows"] != before:
        print(f"[step-4] WARN {model_key} x {dataset_key}: {before - m['paraphrase_rows']} "
              f"prediction rows had no matching gold label and were dropped")
    return {"model": model_key, "dataset": dataset_key, **m}


def metrics_from_predictions(df, gold):
    """The consistency metrics of ONE prediction table.

    Shared by Phase A (above) and by every Phase B arm (phase_b_gate.py), so
    the numbers on both sides of the comparison come from exactly the same
    code - a copy could drift, and then "the arm improved PA" would partly be
    "the two sides were computed differently".
    """
    df = df.copy()
    df["pair_id"] = df["pair_id"].astype(str)
    df = df.merge(gold, on=["pair_id", "para_idx"], how="inner")

    ids = df["pair_id"].to_numpy()
    h = df["hypothesis_pred"].to_numpy()
    p = df["paraphrase_pred"].to_numpy()
    y = df["label"].to_numpy()

    pa_family = pattern_accuracy_family(ids, p, y)
    return {
        "relaxed_fooling_rate": relaxed_fooling_rate(ids, h, p),
        "strict_fooling_rate": strict_fooling_rate(ids, h, p, y),
        "paraphrastic_consistency": paraphrastic_consistency(ids, p, y),
        "pattern_accuracy": pa_family[1.0],
        "pattern_accuracy_50": pa_family[0.5],
        "pattern_accuracy_75": pa_family[0.75],
        # diagnostic, row-level rates - NOT the literature definition, kept
        # alongside it because "how often does one reworded input flip the
        # answer" is a different and also useful question
        "relaxed_fooling_rate_per_row": relaxed_fooling_rate_per_row(h, p),
        "strict_fooling_rate_per_row": strict_fooling_rate_per_row(h, p, y),
        "paraphrase_rows": len(df),
        "hypotheses": df["pair_id"].nunique(),
    }


def main(models, datasets):
    rows = []
    for model in models:
        for dataset in datasets:
            metrics = combo_metrics(model, dataset)
            if metrics is not None:
                rows.append(metrics)
                print(f"[step-4] {model} x {dataset}: "
                      f"RFR={metrics['relaxed_fooling_rate']:.4f} "
                      f"SFR={metrics['strict_fooling_rate']:.4f} "
                      f"PC={metrics['paraphrastic_consistency']:.4f} "
                      f"PA={metrics['pattern_accuracy']:.4f} "
                      f"(row-level RFR={metrics['relaxed_fooling_rate_per_row']:.4f})")
    if not rows:
        print("[step-4] nothing to aggregate yet")
        return

    # PER-COMBINATION FIRST. Each combination's metrics are written to its own
    # folder, and that file is the one anything downstream reads.
    #
    # This used to write ONLY the shared consistency_metrics.csv, holding just
    # the combinations this call computed. Several combinations run as
    # separate jobs at the same time, so each job overwrote the file with its
    # own row, and final_report.py - which reads it back to build the row the
    # seed record is sealed from - could find another combination's contents
    # instead. It then built the row WITHOUT RFR/SFR/PC/PA, silently, and the
    # record was sealed missing the study's headline metrics.
    for m in rows:
        atomic_io.write_json(metrics_json(m["model"], m["dataset"]), m)

    rebuild_consolidated()


def metrics_json(model_key, dataset_key):
    """This combination's metrics - the file final_report.py reads."""
    return HERE / "results" / f"{model_key}__{dataset_key}" / "consistency_metrics.json"


def rebuild_consolidated():
    """The shared table, rebuilt from every combination's own file.

    A READ-ONLY SUMMARY for people - nothing is ever computed from it. It is
    rebuilt from the per-combination files rather than from this call's rows,
    so it always holds every combination that has one, and it is written
    atomically, so a job running at the same moment can only ever see a
    complete table, never a torn one.
    """
    import json
    out = HERE / "results" / "consistency_metrics.csv"
    found = sorted((HERE / "results").glob("*__*/consistency_metrics.json"))
    if not found:
        return
    table = pd.DataFrame([json.loads(f.read_text()) for f in found])
    atomic_io.to_csv(table, out, index=False)
    print(f"[step-4] consolidated table ({len(table)} combination(s)) -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=None)
    parser.add_argument("--datasets", default=None)
    args = parser.parse_args()
    main(args.models.split(",") if args.models else list_model_keys(),
         args.datasets.split(",") if args.datasets else list_dataset_keys())
