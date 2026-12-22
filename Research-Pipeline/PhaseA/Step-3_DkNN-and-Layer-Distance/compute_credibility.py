"""Step-3b: compute DkNN Credibility for every hypothesis and paraphrase.

Uses the K chosen by select_k.py (override with --k). The neighbour tables
were computed once by Step-2's fused GPU pass at k_max, so this script is a
pure CPU slice: per-row credibilities, drops, the data-derived
anomalous-drop threshold, the methodology's scenario diagnosis
(generalization / representation / within_normal_range) - plus the Phase-A
key finding: does a low-credibility hypothesis predict that its paraphrase
will flip? (correlation on the TEST portion, which K selection never saw).

Run:  python compute_credibility.py --model BERT-base --dataset SNLI
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

import numpy as np
import pandas as pd

from common.alignment import load_aligned
from common.config_loader import load_config, step_results_dir
from eval_metrics import (anomalous_drop_threshold,
                          credibility_from_neighbor_labels,
                          diagnose_credibility_scenario)

STEP_DIRNAME = "Step-3_DkNN-and-Layer-Distance"


def main(model_key, dataset_key, k=None):
    cfg = load_config(model_key, dataset_key)
    out_dir = step_results_dir(STEP_DIRNAME, cfg)
    if k is None:
        with open(out_dir / "k_selection.json") as f:
            k = json.load(f)["chosen_k"]

    data = load_aligned(cfg)
    print(f"[credibility] {model_key} x {dataset_key} with K={k}")

    nl_hypo = np.asarray(data["hypo_votes"])
    nl_para = np.asarray(data["para_votes"])
    hypo_final = data["bank_labels"][data["hypo_vote_rows"]]

    cred_h_unique = credibility_from_neighbor_labels(nl_hypo, hypo_final, k=k)
    cred_h = cred_h_unique[data["hypo_pos"]]
    cred_p = credibility_from_neighbor_labels(nl_para, data["para_preds"], k=k)
    drops = cred_h - cred_p

    threshold = anomalous_drop_threshold(drops)
    anomalous = drops > threshold
    inconsistent = data["inconsistent"].astype(bool)
    test = ~data["val_mask"]

    # Two different jobs, deliberately kept apart:
    #
    # OPERATIONAL - the threshold and the anomalous flag run over EVERY row,
    # because they define the population Phase B would actually treat, and an
    # intervention treats whatever it can reach.
    #
    # REPORTED - the scenario is a finding that gates a decision, so it is
    # measured on the held-out TEST portion of those rows. K was selected on
    # the validation portion, so any credibility-derived number reported from
    # those rows would be partly fitted on itself.
    #
    # The scenario is also measured on the anomalous subset rather than on
    # every paraphrase: over the full set the answer is decided by the
    # consistent majority (typically 85 to 94 percent of rows) and can only
    # come back "within_normal_range", which says nothing about the cases the
    # study is about.
    test_hypotheses = np.unique(data["hypo_pos"][test])
    cred_h_test = cred_h_unique[test_hypotheses]
    reported = anomalous & test
    scenario_all = diagnose_credibility_scenario(cred_h_unique, cred_p)
    scenario = (diagnose_credibility_scenario(cred_h_test, cred_p[reported])
                if reported.any() else dict(scenario_all))
    scenario["measured_on"] = ("anomalous_drop rows, held-out test portion"
                               if reported.any()
                               else "all rows - no anomalous drop on the test portion")
    scenario["n_rows_measured"] = int(reported.sum()) if reported.any() else int(len(cred_p))

    def _corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0

    df = pd.DataFrame({
        "pair_id": data["pair_ids"],
        "para_idx": data["para_idx"],
        "split": np.where(data["val_mask"], "validation", "test"),
        "cred_hypothesis": cred_h,
        "cred_paraphrase": cred_p,
        "drop": drops,
        "anomalous_drop": anomalous.astype(int),
        "inconsistent": inconsistent.astype(int),
    })
    df.to_csv(out_dir / "credibility.csv", index=False)

    summary = {
        "model": model_key,
        "dataset": dataset_key,
        "k": int(k),
        "scenario": scenario,
        "scenario_all_rows": scenario_all,
        "n_anomalous_rows": int(anomalous.sum()),
        "n_anomalous_rows_test": int(reported.sum()),
        "anomalous_drop_threshold": threshold,
        "threshold_measured_on": "all rows - it defines the set an intervention would treat",
        "mean_drop_consistent_test":
            float(drops[test & ~inconsistent].mean()) if (test & ~inconsistent).any() else None,
        "mean_drop_inconsistent_test":
            float(drops[test & inconsistent].mean()) if (test & inconsistent).any() else None,
        "share_anomalous_given_inconsistent_test":
            float(anomalous[test & inconsistent].mean()) if (test & inconsistent).any() else None,
        "share_anomalous_given_consistent_test":
            float(anomalous[test & ~inconsistent].mean()) if (test & ~inconsistent).any() else None,
        "phase_a_key_finding_corr_drop_vs_inconsistency_on_test":
            _corr(drops[test], inconsistent[test].astype(float)),
        "n_rows": int(len(df)),
    }
    with open(out_dir / "credibility_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[credibility] scenario: {scenario['scenario']} | "
          f"test corr(drop, inconsistency) = "
          f"{summary['phase_a_key_finding_corr_drop_vs_inconsistency_on_test']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--k", type=int, default=None,
                        help="override the K chosen by select_k.py")
    args = parser.parse_args()
    main(args.model, args.dataset, args.k)
