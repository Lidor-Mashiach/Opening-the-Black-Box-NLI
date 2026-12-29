"""Collect the finished runs into the exports and the tables. No model and no GPU.

Safe to run at any time, also after a clone from git, where only the exports
exist. It uses only runs that are complete, and names the ones that are missing.

    signal_comparison.csv           each combination, group and signal: AUROC and flip ratios
    credibility_vs_confidence.csv   each combination and group: the difference in AUROC with its interval,
                                    and the logistic regressions
    per_layer.csv                   each combination, group and layer: agreement, AUROC and the label probe
    example_neighbors.csv           the nearest training examples of a few hypotheses and paraphrases
    gates.csv                       each combination: what every gate measured, and how many hypotheses

The flips of the training hypotheses come from Flip-Analysis/Predictions-Export.zip.
The flips of the test hypotheses come from Held-Out-Export-<CORPUS>.zip, so the test
rows of a combination appear after its held-out run is in that file.

Run:  python summarize.py
"""
import argparse
import sys

import signal_paths                                  # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import compare_signals
import neighbor_counts
import numpy as np
import pandas as pd
import signal_metrics
from held_out_export import HeldOutExport
from held_out_export import export_path as held_out_path
from signal_paths import K, export_path, result_dir, root
from signals_export import SignalsExport, build

from common import atomic_io

# signal: the saved values, and how many layers are behind them. None: a value and not a count
SIGNALS = {"confidence": ("confidence", None), "margin": ("margin", None),
           "credibility": ("credibility_count", "all"), "lower_third": ("lower_third_count", "lower_third"),
           "middle_third": ("middle_third_count", "middle_third"), "upper_third": ("upper_third_count", "upper_third"),
           "last_layer": ("last_layer_count", "last")}


def combinations():
    return [(model, dataset) for model in held_out.MODELS for dataset in held_out.DATASETS]


def read_signals(export, model, group, n_layers):
    """{signal: [hypothesis] value}. A count is divided by the number of neighbors behind it."""
    layers = {"all": n_layers, "last": 1,
              **{name: int(mask.sum()) for name, mask in neighbor_counts.thirds(n_layers).items()}}
    signals = {}
    for name, (saved, behind) in SIGNALS.items():
        values = export(model, group, saved)
        signals[name] = values if behind is None else values / (K * layers[behind])
    return signals


# ---- the flips -----------------------------------------------------------------

def train_flips(dataset, model, position):
    """Flipping paraphrases, and all the paraphrases, of the measured training hypotheses."""
    phase_a = held_out.PhaseAExport(dataset)
    row = phase_a("prediction", model) != -1
    hypothesis, flipped = phase_a("hypothesis_of_row"), phase_a("prediction", model) != phase_a("label")
    size = len(phase_a.pair_id)
    return (np.bincount(hypothesis[row], weights=flipped[row], minlength=size).astype(np.int64)[position],
            np.bincount(hypothesis[row], minlength=size)[position])


def test_flips(dataset, model, export, smoke):
    """The same for the test hypotheses, and which of them are in the population. None before the held-out run."""
    if smoke or not held_out_path(dataset).exists():
        return None
    held = HeldOutExport(dataset)
    if model not in held.models:
        return None
    if not np.array_equal(held.pair_id, export.pair_id["test"]):
        sys.exit(f"STOP: the two exports of {dataset} do not hold the same test hypotheses")
    table, _ = held.paraphrases(model)
    size = len(held.pair_id)
    flips = np.bincount(table["hypothesis"], weights=table["prediction"] != table["hypothesis_prediction"],
                        minlength=size).astype(np.int64)
    population = held("in_population", model) == 1
    same = held("hypothesis_prediction", model) == export(model, "test", "prediction")
    return flips, np.bincount(table["hypothesis"], minlength=size), population & same, int((population & ~same).sum())


# ---- the tables ------------------------------------------------------------------

def compare(name, group, signals, flips, paraphrases):
    """The rows of signal_comparison.csv, and the row of credibility_vs_confidence.csv."""
    has_flip = flips > 0
    shared = {**name, "group": group, "hypotheses": len(flips), "hypotheses_with_a_flip": int(has_flip.sum())}
    rows = [{**shared, "signal": signal, **signal_metrics.evaluate(values, flips, paraphrases)}
            for signal, values in signals.items()]
    difference = compare_signals.auroc_difference(signals["credibility"], signals["confidence"], has_flip)
    fits = {f"logistic_auroc_{title}": compare_signals.logistic_auroc([signals[s] for s in used], has_flip)
            for title, used in (("confidence", ["confidence"]), ("credibility", ["credibility"]),
                                ("both", ["confidence", "credibility"]))}
    aurocs = {row["signal"]: row.get("auroc") for row in rows}
    return rows, {**shared, "auroc_credibility": aurocs["credibility"], "auroc_confidence": aurocs["confidence"],
                  **{f"auroc_{key}": value for key, value in difference.items()}, **fits}


def layer_rows(name, group, tables, probe):
    """One row for each layer. tables is [layer, agreement, without a flip or with one]."""
    steps = np.arange(K + 1)                         # whole numbers, so every computer gives the same last digit
    rows = []
    for layer, table in enumerate(tables, start=1):
        without, with_flip = table[:, 0], table[:, 1]
        mean = lambda counts: float((counts * steps).sum() / (K * counts.sum())) if counts.sum() else None
        rows.append({**name, "group": group, "layer": layer, "layers": len(tables),
                     "mean_agreement_with_a_flip": mean(with_flip), "mean_agreement_without_a_flip": mean(without),
                     "auroc": signal_metrics.auroc_from_counts(with_flip, without),
                     **{key: float(values[layer - 1]) for key, values in probe.items()}})
    return rows


def one_combination(export, dataset, model, smoke):
    """Every row that one combination adds to the tables, calculated from the exports."""
    name, gates = {"model": model, "dataset": dataset}, export.gates(model)
    n_layers = gates["layers"]
    comparison, against, layers = [], [], []

    # ---- train: the population of Phase A -----------------------------------------
    position, table = export(model, "train", "position"), export(model, "train", "agreement_table")
    flips, paraphrases = train_flips(dataset, model, position)
    if not (table.sum(axis=(1,)) == [(flips == 0).sum(), (flips > 0).sum()]).all():
        sys.exit(f"STOP: the count table of {model} x {dataset} does not hold the flips of Predictions-Export.zip")
    rows, row = compare(name, "train", read_signals(export, model, "train", n_layers), flips, paraphrases)
    comparison += rows
    against.append(row)
    share = export(model, "train", "probe_is_gold") / len(position)      # here the prediction is the gold label
    layers += layer_rows(name, "train", table, {"probe_is_gold_label": share, "probe_is_prediction": share})

    # ---- test: the population of Held-Out-Evaluation ----------------------------------
    held = test_flips(dataset, model, export, smoke)
    changed = None
    if held is not None:
        flips, paraphrases, population, changed = held
        agreement, probe = export(model, "test", "agreement"), export(model, "test", "probe")
        signals = {signal: values[population] for signal, values in read_signals(export, model, "test", n_layers).items()}
        rows, row = compare(name, "test", signals, flips[population], paraphrases[population])
        comparison += rows
        against.append(row)
        everyone = {"probe_is_gold_label": (probe == export.test_label[:, None]).mean(axis=0),
                    "probe_is_prediction": (probe == export(model, "test", "prediction")[:, None]).mean(axis=0)}
        layers += layer_rows(name, "test", neighbor_counts.agreement_table(agreement[population], flips[population] > 0),
                             everyone)
    return comparison, against, layers, gate_row(name, gates, changed)


def gate_row(name, gates, changed):
    """What the gates of one run measured, in one row."""
    one, one_b, three, group = gates["gate_1"], gates["gate_1b"], gates["gate_3"], gates["train_group"]
    return {**name, "test_accuracy": one["test_accuracy"], "recorded_test_accuracy": one["recorded_test_accuracy"],
            "gate_1_passed": one["passed"], "gate_1b_identical_share": one_b["identical_share"],
            "gate_1b_passed": one_b["passed"],
            "correct_training_hypotheses": gates["filter"]["kept_correct_rows"],
            "recorded_correct_training_hypotheses": gates["filter"]["recorded_kept_correct_rows"],
            "gate_3_mean_absolute_difference": three["mean_absolute_difference"],
            "gate_3_correlation": three["correlation"], "gate_3_flip_ratio": three["flip_ratio"],
            "gate_3_recorded_flip_ratio": three["recorded_flip_ratio"], "gate_3_passed": three["passed"],
            "population_of_phase_a": group["population_of_phase_a"],
            "left_out_train": group["left_out_not_classified_correctly_now"],
            "left_out_train_percent": group["left_out_percent"], "left_out_test_other_prediction": changed,
            "distinct_confidence_values_train": gates["probabilities"]["train"]["distinct_confidence_values"],
            "distinct_confidence_values_test": gates["probabilities"]["test"]["distinct_confidence_values"],
            "largest_probability_is_another_label_train":
                gates["probabilities"]["train"]["largest_probability_is_another_label"],
            "largest_probability_is_another_label_test":
                gates["probabilities"]["test"]["largest_probability_is_another_label"]}


# ---- what is printed ----------------------------------------------------------------

def show_gates(smoke):
    print("\nTHE GATES OF EVERY RUN")
    finished = 0
    for model, dataset in combinations():
        folder = result_dir(f"{model}__{dataset}", smoke)
        text = f"  {model + ' x ' + dataset:28s}"
        if not (folder / "gates.json").exists():
            print(f"{text}  not started, or stopped before the gates (its log says why)")
            continue
        gates = held_out.read_json(folder / "gates.json")
        done = "minutes" in gates                    # written after everything else
        finished += done
        for key in ("gate_1", "gate_1b", "filter", "gate_3"):
            state = "PASSED" if gates.get(key, {}).get("passed") else "FAILED" if key in gates else "not reached"
            text += f"  {key} {state}"
        print(f"{text}   {'FINISHED' if done else 'NOT FINISHED'}")
    return finished


def main(smoke=None):
    finished = show_gates(smoke)
    print("\nEXPORTS")
    parts, missing = {"comparison": [], "against": [], "layers": [], "gates": [], "examples": []}, {"train": [], "test": []}
    for dataset in held_out.DATASETS:
        size = build(dataset, smoke)
        if size is not None:
            print(f"  {export_path(dataset, smoke).name}  {size:.1f} MB")
        export = SignalsExport(dataset, smoke) if export_path(dataset, smoke).exists() else None
        for model in held_out.MODELS:
            if export is None or model not in export.models:
                missing["train"].append((model, dataset))
                continue
            comparison, against, layers, gates = one_combination(export, dataset, model, smoke)
            parts["comparison"] += comparison
            parts["against"] += against
            parts["layers"] += layers
            parts["gates"].append(gates)
            parts["examples"].append(export.examples(model))
            if len(against) == 1:
                missing["test"].append((model, dataset))
    if not parts["gates"]:
        print("  no run is finished yet")
        return
    order = {combination: i for i, combination in enumerate(combinations())}

    def save(table, name):
        table = table.iloc[np.argsort([order[c] for c in zip(table["model"], table["dataset"])], kind="stable")]
        path = atomic_io.to_csv(table, root(smoke) / "results" / f"{name}.csv", index=False)
        print(f"\n{name.upper()}: {len(table)} rows -> {path.relative_to(held_out.PIPELINE_DIR)}")
        return table

    show = lambda table: print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    gates = pd.DataFrame(parts["gates"])
    gates["left_out_test_other_prediction"] = gates["left_out_test_other_prediction"].astype("Int64")
    gates = save(gates, "gates")
    show(gates[["model", "dataset", "gate_1b_identical_share", "gate_3_mean_absolute_difference", "gate_3_correlation",
                "gate_3_flip_ratio", "gate_3_recorded_flip_ratio", "left_out_train", "left_out_train_percent",
                "distinct_confidence_values_train"]])
    save(pd.DataFrame(parts["layers"]), "per_layer")
    save(pd.concat(parts["examples"]), "example_neighbors")
    comparison = save(pd.DataFrame(parts["comparison"]), "signal_comparison")
    for title, column in (("AUROC", "auroc"), ("FLIP RATIO, MEAN MINUS ONE STANDARD DEVIATION", "flip_ratio"),
                          ("FLIP RATIO, LOWEST 10%", "flip_ratio_lowest_10")):
        print(f"\n{title}")
        wide = comparison.pivot(index=["model", "dataset", "group"], columns="signal", values=column)
        rows = comparison[["model", "dataset", "group"]].drop_duplicates()
        show(rows.merge(wide[list(SIGNALS)].reset_index(), how="left").sort_values("group", ascending=False, kind="stable"))
    against = save(pd.DataFrame(parts["against"]), "credibility_vs_confidence")
    show(against.drop(columns=["auroc_credibility", "auroc_confidence"])
         .sort_values("group", ascending=False, kind="stable"))

    names = lambda pairs: ", ".join(f"{m}__{d}" for m, d in sorted(pairs, key=order.get))
    print(f"\nFINISHED: {finished} of {len(combinations())} combinations")
    if missing["train"]:
        print(f"MISSING:  {names(missing['train'])}")
    if missing["test"]:
        print(f"WITHOUT TEST ROWS, their held-out run is not in Held-Out-Export: {names(missing['test'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", metavar="NAME", help="read and write smoke/NAME/")
    main(parser.parse_args().smoke)
