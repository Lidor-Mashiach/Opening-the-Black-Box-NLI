"""Do the findings of Phase A depend on the threshold of one standard deviation?

Phase A uses one standard deviation in three places. This repeats each of them
with other values, from results that are already saved. Nothing is measured
again, no model is loaded and no GPU is used.

    results/threshold_flip_ratio.csv      the flip ratio, when low Credibility is 0.5 to 2 standard
                                          deviations below the mean (seed 2134331396)
    results/threshold_crossing_layer.csv  the crossing layer, when the threshold is 0.5 to 2 standard
                                          deviations above the mean (seed 2134331396)
    results/threshold_phase_b_rule.csv    how many of the 105 runs enter Phase B, when the rule asks for
                                          0.5 to 2 standard deviations

Run:  python Research-Pipeline/Flip-Analysis/check_thresholds.py
"""
import io
import json
import zipfile

import numpy as np
import pandas as pd

from analyze_flips import CORPORA, EXPORT, MODELS, REPO_ROOT, RESULTS, Export

PHASE_A = REPO_ROOT / "Research-Pipeline" / "PhaseA"
THRESHOLDS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
NO_CREDIBILITY = 65535      # as export_predictions.py marks a hypothesis that was not evaluated


def flip_ratios():
    """The flip ratio on the reported 80% of the hypotheses, for every threshold."""
    rows = []
    with zipfile.ZipFile(EXPORT) as archive:
        summary = pd.read_csv(io.BytesIO(archive.read("summary.csv"))).set_index(["corpus", "model"])
        for corpus in CORPORA:
            export = Export(archive, corpus)
            hypothesis, label = export["hypothesis_of_row"], export["label"]
            for model in MODELS:
                predicted = export[f"prediction__{model}"]
                count = export[f"credibility_count__{model}"].astype(np.float64)
                count[count == NO_CREDIBILITY] = np.nan
                reported = export[f"in_report__{model}"] == 1
                mean, deviation = count[reported].mean(), count[reported].std(ddof=1)
                tested = (predicted >= 0) & reported[hypothesis]
                flip, of_row = (predicted != label)[tested], count[hypothesis][tested]
                for threshold in THRESHOLDS:
                    low = of_row < mean - threshold * deviation
                    rows.append((corpus, model, threshold, (count[reported] < mean - threshold * deviation).mean(),
                                 flip[low].mean() / flip[~low].mean()))
                same = rows[-len(THRESHOLDS) + THRESHOLDS.index(1.0)][-1]
                if abs(same - summary.loc[(corpus, model), "flip_ratio_80"]) > 1e-3:
                    raise SystemExit(f"{model} on {corpus}: one standard deviation does not give the reported ratio.")
    return pd.DataFrame(rows, columns=["corpus", "model", "standard_deviations", "share_of_low_hypotheses", "flip_ratio"])


def crossing_layers():
    """The first layer at which the pairs that flip are above the threshold, and its third of the network."""
    rows = []
    for corpus in CORPORA:
        for model in MODELS:
            folder = PHASE_A / "Step-3_DkNN-and-Layer-Distance" / "results" / f"{model}__{corpus}"
            profile = pd.read_csv(folder / "layer_profile.csv")
            recorded = json.loads((folder / "distance_summary.json").read_text())["crossing_layer"]
            mean, layers = profile["mean_distance_consistent"], len(profile)
            deviation = profile["threshold_consistent_mean_plus_std"] - mean
            for threshold in THRESHOLDS:
                above = profile.loc[profile["mean_distance_inconsistent"] > mean + threshold * deviation, "layer"]
                layer = int(above.iloc[0]) if len(above) else None
                third = ("none" if layer is None else "lower" if layer <= layers / 3
                         else "middle" if layer <= 2 * layers / 3 else "upper")
                rows.append((corpus, model, threshold, layers, layer, third))
                if threshold == 1.0 and layer != recorded:
                    raise SystemExit(f"{model} on {corpus}: one standard deviation does not give the recorded layer.")
    return pd.DataFrame(rows, columns=["corpus", "model", "standard_deviations", "layers", "crossing_layer", "third"])


def phase_b_rule():
    """How far below the mean the paraphrases with an anomalous drop fall, in every run."""
    distance, enters = [], []
    for path in sorted((PHASE_A / "results" / "records").glob("*/seed_*.json")):
        record = json.loads(path.read_text())
        measured = record["credibility"]["scenario"]
        distance.append((measured["mean_cred_hypothesis"] - measured["mean_cred_paraphrase"])
                        / measured["std_cred_hypothesis"])
        enters.append(record["needs_phase_b"])
    distance, enters = np.array(distance), np.array(enters)
    if not np.array_equal(distance > 1, enters):
        raise SystemExit("One standard deviation does not give the recorded runs of Phase B.")
    return pd.DataFrame([(t, int((distance > t).sum()), len(distance)) for t in THRESHOLDS],
                        columns=["standard_deviations", "runs_that_enter_phase_b", "runs"])


def main():
    tables = {"threshold_flip_ratio": flip_ratios(), "threshold_crossing_layer": crossing_layers(),
              "threshold_phase_b_rule": phase_b_rule()}
    for name, table in tables.items():
        if "crossing_layer" in table:
            table["crossing_layer"] = table["crossing_layer"].astype("Int64")
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
    ratio = tables["threshold_flip_ratio"].groupby("standard_deviations")["flip_ratio"].agg(["min", "mean", "max"])
    print("The flip ratio over the 21 combinations\n" + ratio.round(2).to_string())
    third = pd.crosstab(tables["threshold_crossing_layer"]["standard_deviations"],
                        tables["threshold_crossing_layer"]["third"])
    print("\nThe third of the network that holds the crossing layer, in combinations\n" + third.to_string())
    print("\nThe rule for Phase B\n" + tables["threshold_phase_b_rule"].to_string(index=False))


if __name__ == "__main__":
    main()
