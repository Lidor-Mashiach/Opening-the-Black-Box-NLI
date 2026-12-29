"""Collect the finished runs into the exports and the tables. No model and no GPU.

Safe to run at any time, also after a clone from git, where only the exports
exist. It uses only runs that are complete, and names the ones that are missing.

    1. Held-Out-Export-<CORPUS>.zip   from the finished folders, when they are here
    2. results/*.csv                  from the exports, never from the folders

    coverage.csv             each corpus: how many hypotheses kept a paraphrase, and what each gate rejected
    coverage_by_model.csv    each combination: the same share among the hypotheses the model classifies correctly
    layer_profiles.csv       each combination and layer: the paraphrases, and the random pairs of the control
    held_out_summary.csv     each combination: every metric on the test hypotheses, next to the training ones

Every value in the tables is also compared with the one that the run itself
wrote in metrics.json. The training values are the ones of the same seed, not the
mean of the five.

Run:  python summarize.py
"""
import argparse
import sys

import held_out                                      # first, it sets the import paths
import measure
import numpy as np
import pandas as pd
import signal_metrics
from evaluate_held_out import GATE_2_FOLDER, control_distance
from held_out_export import HeldOutExport, build, export_path

from common import atomic_io
from common.config_loader import dataset_dir, load_config

GATES = ("rejected_length", "rejected_equivalence", "rejected_relation")
FIVE_PARAPHRASES = held_out.PHASE_A_EXPORT.parent / "results" / "rfr_by_paraphrase_count.csv"
SIGNALS = ("confidence", "margin")


def combinations():
    return [(model, dataset) for model in held_out.MODELS for dataset in held_out.DATASETS]


# ---- the training values of the same seed ------------------------------------

def training_flip_rate(model, dataset, recorded):
    """Flipping paraphrases over all the paraphrases of the population, from the export of Phase A."""
    export = held_out.PhaseAExport(dataset)
    prediction = export("prediction", model)
    population = prediction != -1
    rate = float((prediction != export("label"))[population].mean())
    if abs(rate - recorded["metrics"]["relaxed_fooling_rate_per_row"]) > 1e-9:
        sys.exit(f"STOP: Predictions-Export.zip and consistency_metrics.json disagree on {model} x {dataset}")
    return rate


def training_with_five(model, dataset):
    table = pd.read_csv(FIVE_PARAPHRASES)
    row = table[(table["corpus"] == dataset) & (table["model"] == model) & (table["paraphrases_per_hypothesis"] == 5)]
    return float(row["rfr"].iloc[0]), int(row["hypotheses"].iloc[0])


# ---- the tables -------------------------------------------------------------------

def coverage(smoke):
    rows = []
    for dataset in held_out.DATASETS:
        folder = held_out.bank_dir(dataset, smoke)
        names = ("test_bank_stats.json", "test_bank_no_label_gate_stats.json", "train_overlap.json")
        if not all((folder / name).exists() for name in names):
            print(f"  MISSING  the test bank of {dataset}")
            continue
        test, extra, overlap = (held_out.read_json(folder / name) for name in names)
        train = held_out.read_json(dataset_dir(load_config(dataset_key=dataset)) / "paraphrases"
                                   / "paraphrase_bank_stats.json")
        row = {"dataset": dataset,
               "hypotheses_test": test["pool_size"], "hypotheses_train": train["pool_size"],
               "covered_test": test["hypotheses_kept"], "covered_train": train["hypotheses_kept"],
               "covered_share_test": test["hypotheses_kept"] / test["pool_size"],
               "covered_share_train": train["hypotheses_kept"] / train["pool_size"],
               "paraphrases_test": test["paraphrase_rows"], "paraphrases_train": train["paraphrase_rows"]}
        for gate in GATES:                           # the corpora differ in size, so also for each hypothesis
            for name, stats in (("test", test), ("train", train)):
                row[f"{gate}_{name}"] = stats["gate_rejections"][gate]
                row[f"{gate}_per_hypothesis_{name}"] = stats["gate_rejections"][gate] / stats["pool_size"]
        row["covered_only_without_label_gate"] = extra["hypotheses_kept"]
        row["test_pairs_also_in_training"] = overlap["also_in_training"]
        rows.append(row)
    return pd.DataFrame(rows)


def one_combination(export, model, dataset):
    """Every row that one combination adds to the tables, calculated from the export."""
    old = held_out.recorded(f"{model}__{dataset}")
    train, old_distance = old["metrics"], old["layer_distance"]
    prediction, population = export("hypothesis_prediction", model), export("in_population", model) == 1
    correct = prediction == export.label

    table, rows = export.paraphrases(model)
    flipped = (table["prediction"] != table["hypothesis_prediction"]).to_numpy()
    test = measure.consistency(table)
    distance, profile = measure.layer_distance(flipped, export("paraphrase_distances", model)[rows])
    control, control_profile = control_distance(export("control_different_label", model) == 1,
                                                export("control_distances", model))
    extra = measure.consistency(export.paraphrases(model, "no_label_gate")[0])

    # the confidence of the model as a signal, over the hypotheses of the population
    confidence, margin = signal_metrics.confidence_and_margin(export("hypothesis_probabilities", model))
    flips = np.bincount(table["hypothesis"], weights=flipped, minlength=len(prediction))
    paraphrases = np.bincount(table["hypothesis"], minlength=len(prediction))
    signals = {name: signal_metrics.evaluate(values[population], flips[population], paraphrases[population])
               for name, values in (("confidence", confidence), ("margin", margin))}

    low, high = test.get("relaxed_fooling_rate_ci95", (None, None))
    extra_low, extra_high = extra.get("relaxed_fooling_rate_ci95", (None, None))
    five_train, with_five_train = training_with_five(model, dataset)
    row = {"model": model, "dataset": dataset, "seed": held_out.LAST_SEED,
           "accuracy_test": float(correct.mean()), "accuracy_train": old["train_accuracy"],
           "rfr_test": test.get("relaxed_fooling_rate"), "rfr_test_ci95_low": low, "rfr_test_ci95_high": high,
           "rfr_train": train["relaxed_fooling_rate"]}
    for short, name in (("sfr", "strict_fooling_rate"), ("pc", "paraphrastic_consistency"), ("pa", "pattern_accuracy")):
        row[f"{short}_test"], row[f"{short}_train"] = test.get(name), train[name]
    row.update({
        "flip_rate_per_paraphrase_test": test.get("relaxed_fooling_rate_per_row"),
        "flip_rate_per_paraphrase_train": training_flip_rate(model, dataset, old),
        "rfr_with_five_paraphrases_test": test.get("relaxed_fooling_rate_with_five"),
        "rfr_with_five_paraphrases_train": five_train,
        "hypotheses_with_five_paraphrases_test": test.get("hypotheses_with_five"),
        "hypotheses_with_five_paraphrases_train": with_five_train,
        "hypotheses_test": test["hypotheses"], "hypotheses_train": train["hypotheses"],
        "paraphrases_test": test["paraphrase_rows"], "paraphrases_train": train["paraphrase_rows"],
        "paraphrases_per_hypothesis_test": test.get("paraphrases_per_hypothesis"),
        "paraphrases_per_hypothesis_train": train["paraphrase_rows"] / train["hypotheses"],
        "layers": distance["n_layers"],
        "crossing_layer_test": distance["crossing_layer"], "crossing_layer_train": old_distance["crossing_layer"],
        "crossing_layer_control": control["crossing_layer"],
        "region_test": distance["region"], "region_train": old_distance["region"],
        "region_control": control["region"],
        "flipping_paraphrases_test": distance["n_inconsistent"],
        "flipping_paraphrases_train": old_distance["n_inconsistent"],
        "other_paraphrases_test": distance["n_consistent"], "other_paraphrases_train": old_distance["n_consistent"],
        "control_pairs_different_label": control["pairs_different_label"],
        "control_pairs_same_label": control["pairs_same_label"],
        "covered_share_of_correct_test": test["hypotheses"] / int(correct.sum()),
        "covered_share_of_correct_train": train["hypotheses"] / old["correct_hypotheses"],
        "no_label_gate_hypotheses_test": extra["hypotheses"],
        "no_label_gate_rfr_test": extra.get("relaxed_fooling_rate"),
        "no_label_gate_rfr_test_ci95_low": extra_low, "no_label_gate_rfr_test_ci95_high": extra_high,
        "distinct_confidence_values_test": len(np.unique(confidence[population]))})
    for name in SIGNALS:
        for measured, value in signals[name].items():
            row[f"{name}_{measured}_test"] = value
            row[f"{name}_{measured}_train"] = None   # measured on the training hypotheses by Signal-Comparison

    profiles = []
    for kind, part, columns in (
            ("paraphrases", profile, ("mean_distance_inconsistent", "mean_distance_consistent",
                                      "threshold_consistent_mean_plus_std")),
            ("random_pairs", control_profile, ("mean_distance_different_label", "mean_distance_same_label",
                                               "threshold_same_label_mean_plus_std"))):
        if part is not None:
            profiles.append(pd.DataFrame({
                "model": model, "dataset": dataset, "pairs": kind, "layer": part["layer"],
                "mean_distance_different_prediction": part[columns[0]],
                "mean_distance_same_prediction": part[columns[1]],
                "threshold_same_prediction_mean_plus_std": part[columns[2]]}))
    covered = {"model": model, "dataset": dataset,
               "correct_test": int(correct.sum()), "correct_train": old["correct_hypotheses"],
               "covered_correct_test": test["hypotheses"], "covered_correct_train": train["hypotheses"],
               "covered_share_of_correct_test": test["hypotheses"] / int(correct.sum()),
               "covered_share_of_correct_train": train["hypotheses"] / old["correct_hypotheses"]}
    return row, profiles, covered, {"main": {"consistency": test, "layer_distance": distance},
                                    "control": control, "no_label_gate": {"consistency": extra}}


def same_as_run(combo, now, smoke):
    """The export must give exactly the metrics that the run wrote."""
    path = held_out.result_dir(combo, smoke) / "metrics.json"
    if not path.exists():
        return
    run = held_out.read_json(path)
    pairs = [(now["main"]["consistency"], run["main"]["consistency"]),
             (now["main"]["layer_distance"], run["main"]["layer_distance"]),
             (now["control"], run["control"]),
             (now["no_label_gate"]["consistency"], run["no_label_gate"]["consistency"])]
    different = [name for new, old in pairs for name in old if new.get(name) != old[name]]
    if different:
        sys.exit(f"STOP: the export of {combo} does not give the metrics of the run: {different}")


# ---- what is printed ----------------------------------------------------------------

def show_gates(smoke):
    print("\nGATES 1 AND 1b, at the start of every run")
    finished = 0
    for model, dataset in combinations():
        folder = held_out.result_dir(f"{model}__{dataset}", smoke)
        name = f"  {model + ' x ' + dataset:28s}"
        if not (folder / "gates.json").exists():
            print(f"{name}  not started, or stopped before the gates (its log says why)")
            continue
        gates = held_out.read_json(folder / "gates.json")
        first, second = gates["gate_1"], gates.get("gate_1b")
        text = (f"accuracy {first['test_accuracy']:.5f} recorded {first['recorded_test_accuracy']:.5f} "
                f"{'PASSED' if first['passed'] else 'FAILED'}")
        if second:
            text += f"   identical {second['identical_share']:.4%} {'PASSED' if second['passed'] else 'FAILED'}"
        done = (folder / "metrics.json").exists()     # written after everything else
        finished += done
        print(f"{name}  {text}   {'FINISHED' if done else 'NOT FINISHED'}")
    path = held_out.gate_dir(GATE_2_FOLDER, smoke) / "gates.json"
    print("\nGATE 2, BERT-base x ANLI on the training hypotheses")
    gate = held_out.read_json(path).get("gate_2") if path.exists() else None
    if gate is None:
        print("  not run, or stopped before its end (its log says why)")
    else:
        for line in gate["quantities"]:
            print(f"  {line['name']:32s}{line['now']:>16.6g}  recorded {line['recorded']:>12.6g}  "
                  f"{'ok' if line['ok'] else 'DIFFERENT'}")
        print(f"  {'PASSED' if gate['passed'] else 'FAILED'}")
    return finished


def save(table, name, smoke):
    path = atomic_io.to_csv(table, held_out.root(smoke) / "results" / f"{name}.csv", index=False)
    print(f"\n{name.upper()}: {len(table)} rows -> {path.relative_to(held_out.PIPELINE_DIR)}")


def main(smoke=None):
    finished = show_gates(smoke)

    table = coverage(smoke)
    if len(table):
        save(table, "coverage", smoke)
        print(table.set_index("dataset").T.to_string(float_format=lambda x: f"{x:,.4f}".removesuffix(".0000")))

    print("\nEXPORTS")
    rows, profiles, covered, missing = [], [], [], []
    for dataset in held_out.DATASETS:
        size = build(dataset, smoke)
        if size is not None:
            print(f"  {export_path(dataset, smoke).name}  {size:.1f} MB")
        export = HeldOutExport(dataset, smoke) if export_path(dataset, smoke).exists() else None
        for model in held_out.MODELS:
            if export is None or model not in export.models:
                missing.append(f"{model}__{dataset}")
                continue
            row, profile, share, metrics = one_combination(export, model, dataset)
            same_as_run(f"{model}__{dataset}", metrics, smoke)
            rows.append(row)
            profiles.extend(profile)
            covered.append(share)
    if not rows:
        print("  no run is finished yet")
        return
    order = {combination: i for i, combination in enumerate(combinations())}
    in_order = lambda t: t.iloc[np.argsort([order[c] for c in zip(t["model"], t["dataset"])], kind="stable")]

    save(in_order(pd.DataFrame(covered)), "coverage_by_model", smoke)
    print(in_order(pd.DataFrame(covered)).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    save(in_order(pd.concat(profiles)), "layer_profiles", smoke)

    summary = in_order(pd.DataFrame(rows))
    for column in summary.columns:                   # a missing layer would turn whole numbers into fractions
        if column.startswith("crossing_layer"):
            summary[column] = summary[column].astype("Int64")
    save(summary, "held_out_summary", smoke)
    views = (["accuracy_test", "hypotheses_test", "rfr_test", "rfr_test_ci95_low", "rfr_test_ci95_high", "rfr_train"],
             ["layers", "crossing_layer_test", "crossing_layer_train", "crossing_layer_control",
              "region_test", "region_train", "region_control"],
             ["confidence_auroc_test", "confidence_flip_ratio_test", "margin_auroc_test", "margin_flip_ratio_test",
              "distinct_confidence_values_test"])
    for columns in views:
        print("\n" + summary[["model", "dataset", *columns]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nFINISHED: {finished} of {len(combinations())} combinations")
    if missing:
        print(f"MISSING:  {', '.join(sorted(missing, key=lambda c: order[tuple(c.split('__'))]))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", metavar="NAME", help="read and write smoke/NAME/")
    main(parser.parse_args().smoke)
