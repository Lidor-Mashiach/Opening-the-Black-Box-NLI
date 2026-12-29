"""Collect the finished arms into the exports and the tables. No model and no GPU.

Safe to run at any time, also after a clone from git, where only the exports
exist. It uses only arms that are complete, and names the ones that are missing.

    control_arms.csv         each combination, arm and place of measurement: accuracy, RFR, SFR, PC, PA and sizes
    control_arms_tests.csv   paired comparisons of two arms over the same hypotheses: the difference in RFR, its
                             95% bootstrap interval, and the exact McNemar p-value
    gates.csv                each arm: gates 1, 1b and 5

`baseline` is the model of Phase A. On the evaluation paraphrases its predictions are in
Flip-Analysis/Predictions-Export.zip, and on the test bank in Held-Out-Export-<CORPUS>.zip.
Rows with recorded = 1 are the arms of Phase B on this seed, for comparison only. No test
uses them.

The bootstrap of a large corpus takes minutes, so a finished comparison is kept in
results/tests/ and calculated again only when the predictions behind it change.

Run:  python summarize.py
"""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import control_paths                                 # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import measure
import numpy as np
import pandas as pd
import selections
from arms_export import ArmsExport, build
from check_gate_5 import REPEATED, compare, recorded_runs
from control_paths import ARMS, SEED, export_path, result_dir, root
from held_out_export import HeldOutExport
from held_out_export import export_path as held_out_path

from common import atomic_io

PLACES = ("evaluation", "test_bank")
METRICS = {"rfr": "relaxed_fooling_rate", "sfr": "strict_fooling_rate", "pc": "paraphrastic_consistency",
           "pa": "pattern_accuracy", "flip_rate_per_paraphrase": "relaxed_fooling_rate_per_row",
           "hypotheses": "hypotheses", "paraphrases": "paraphrase_rows"}
COMPARISONS = (("no-data", "baseline"), ("random", "no-data"), ("targeted", "no-data"), ("targeted", "random"),
               ("repeat-data", "no-data"), ("targeted", "repeat-data"), ("random", "repeat-data"),
               ("low-credibility", "random"), ("low-credibility", "targeted"))
RESAMPLES, BOOTSTRAP_SEED = 10_000, 0

significance = held_out.load_script(selections.PHASE_B / "Step-4_Significance" / "significance_tests.py")


# ---- the predictions of the two places ------------------------------------------------

class Population:
    """The rows of one place for one model: the hypothesis, the paraphrase number, the gold label, the baseline."""

    def __init__(self, dataset, model, place):
        if place == "evaluation":
            export = held_out.PhaseAExport(dataset)
            prediction, label = export("prediction", model), export("label")
            self.rows = np.flatnonzero(prediction != -1)
            hypothesis = export("hypothesis_of_row")[self.rows]
            self.ids, para_idx, self.label = export.pair_id, export("para_idx")[self.rows], label[self.rows]
            answer = self.label                      # Phase A keeps only hypotheses that its model gets right
            self.baseline = prediction[self.rows]
        else:
            export = HeldOutExport(dataset)
            table, self.rows = export.paraphrases(model)
            hypothesis, para_idx = table["hypothesis"].to_numpy(), table["para_idx"].to_numpy()
            self.ids, self.label = export.pair_id, table["label"].to_numpy()
            answer, self.baseline = table["hypothesis_prediction"].to_numpy(), table["prediction"].to_numpy()
        self.hypothesis, self.place = hypothesis, place
        self.table = pd.DataFrame({"pair_id": self.ids[hypothesis], "para_idx": para_idx, "label": self.label})
        self.unique = np.unique(hypothesis)          # one order of the hypotheses for every arm, so they are paired
        self.arms = {"baseline": (answer, self.baseline)}

    def add(self, export, model, arm):
        answer = export(model, arm, f"{self.place}_hypothesis_prediction")[self.hypothesis]
        prediction = export(model, arm, f"{self.place}_paraphrase_prediction")
        if (answer == -1).any() or (prediction[self.rows] == -1).any() or (prediction != -1).sum() != len(self.rows):
            sys.exit(f"STOP: the arm {arm} of {model} was measured on other hypotheses than the {self.place} population")
        self.arms[arm] = (answer, prediction[self.rows])

    def metrics(self, arm):
        answer, prediction = self.arms[arm]
        result = measure.consistency(self.table.assign(hypothesis_prediction=answer, prediction=prediction))
        _, first = np.unique(self.hypothesis, return_index=True)
        result["hypotheses_still_correct"] = float((answer == self.label)[first].mean())
        return result

    def flips(self, arm):
        """1 for each hypothesis with at least one flipping paraphrase, in the order of self.unique."""
        answer, prediction = self.arms[arm]
        flipped = np.bincount(self.hypothesis, weights=answer != prediction, minlength=len(self.ids)) > 0
        return flipped[self.unique].astype(np.int8)


# ---- the tables -----------------------------------------------------------------------

def measured_row(name, arm, place, metrics, recorded=0, **more):
    return {**name, "arm": arm, "place": place, "recorded": recorded, **more,
            **{short: metrics.get(long) for short, long in METRICS.items()},
            "hypotheses_still_correct": metrics.get("hypotheses_still_correct")}


def baseline_check(model, dataset, metrics):
    """The baseline from the export has to be the one that Phase A recorded."""
    table = pd.read_csv(held_out.PHASE_A / "Step-4_Consistency-and-Diagnosis" / "results" / "phase_a_runs.csv")
    row = table[(table["model"] == model) & (table["dataset"] == dataset) & (table["seed"] == SEED)].iloc[0]
    if abs(row["report.relaxed_fooling_rate"] - metrics["relaxed_fooling_rate"]) > 1e-9:
        sys.exit(f"STOP: Predictions-Export.zip and phase_a_runs.csv disagree on {model} x {dataset}")
    return {"validation_accuracy": row["report.validation_accuracy"], "test_accuracy": row["report.test_accuracy"]}


def one_test(job):
    """One paired comparison. The two functions are the ones of Phase B."""
    first, second = job
    lost, won = int(((first == 1) & (second == 0)).sum()), int(((second == 1) & (first == 0)).sum())
    low, high, _ = significance.paired_bootstrap(pd.Series(first), pd.Series(second), RESAMPLES, BOOTSTRAP_SEED)
    return {"rfr_a": float(first.mean()), "rfr_b": float(second.mean()),
            "rfr_difference": float(first.mean() - second.mean()), "ci95_low": low, "ci95_high": high,
            "flipped_only_in_a": lost, "flipped_only_in_b": won,
            "mcnemar_exact_p": significance.exact_mcnemar_p(won, lost)}


def run_tests(jobs, smoke):
    """[(name, flips of a, flips of b)] to rows, in parallel, with the finished ones read from results/tests/."""
    folder = root(smoke) / "results" / "tests"
    results, waiting = {}, {}
    for i, (_, first, second) in enumerate(jobs):
        content = first.tobytes() + b"|" + second.tobytes() + f"|{RESAMPLES}|{BOOTSTRAP_SEED}".encode()
        key = hashlib.sha256(content).hexdigest()[:24]
        if (folder / f"{key}.json").exists():
            results[i] = held_out.read_json(folder / f"{key}.json")
        else:
            waiting[i] = (folder / f"{key}.json", first, second)
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if waiting:
        print(f"\n{len(waiting)} paired tests are calculated with {workers} processes, "
              f"{len(results)} were already done", flush=True)
        with ProcessPoolExecutor(workers) as pool:
            for i, result in zip(waiting, pool.map(one_test, [(a, b) for _, a, b in waiting.values()])):
                atomic_io.write_json(waiting[i][0], result)
                results[i] = result
    return [{**name, **results[i]} for i, (name, _, _) in enumerate(jobs)]


def one_combination(export, model, dataset, smoke):
    """The rows of one combination, and the comparisons that its finished arms allow."""
    name = {"model": model, "dataset": dataset, "left_out_by_the_rule": int(not selections.ran_in_phase_b(model, dataset))}
    runs = {arm: export.run(model, arm) for arm in export.arms(model)}
    recorded, rows, tests, gates, about = recorded_runs(model, dataset), [], [], [], {}
    for arm, run in runs.items():
        about[arm] = {key: run[key] for key in ("arm_seed", "selected_hypotheses", "added_rows", "train_rows_total",
                                                "optimizer_steps", "validation_accuracy", "test_accuracy")}
        gate_5 = (compare(arm, run["evaluation"]["relaxed_fooling_rate"], recorded)
                  if arm in REPEATED and arm in recorded and not smoke else {})
        gates.append({**name, "arm": arm, "test_accuracy_before_training": run["gate_1"]["test_accuracy"],
                      "recorded_test_accuracy": run["gate_1"]["recorded_test_accuracy"],
                      "gate_1_passed": run["gate_1"]["passed"],
                      "gate_1b_identical_share": run["gate_1b"]["identical_share"],
                      "gate_1b_passed": run["gate_1b"]["passed"],
                      "gate_5_rfr": gate_5.get("rfr"), "gate_5_recorded_rfr": gate_5.get("recorded_rfr"),
                      "gate_5_difference": gate_5.get("difference"), "gate_5_passed": gate_5.get("passed")})
    for place in PLACES:
        if place == "test_bank" and not (held_out_path(dataset).exists() and model in HeldOutExport(dataset).models):
            print(f"  {model} x {dataset}: no rows for the test bank, its held-out run is not in Held-Out-Export")
            continue
        population = Population(dataset, model, place)
        for arm in runs:
            population.add(export, model, arm)
        baseline = population.metrics("baseline")
        if place == "evaluation":
            accuracy = baseline_check(model, dataset, baseline)
        rows.append(measured_row(name, "baseline", place, baseline, **accuracy))
        for arm, run in runs.items():
            metrics = population.metrics(arm)
            different = [key for key in run[place] if metrics.get(key) != run[place][key]]
            if different:
                sys.exit(f"STOP: the export of {model} x {dataset}, {arm} does not give the metrics of the run: {different}")
            rows.append(measured_row(name, arm, place, metrics, **about[arm]))
        if place == "evaluation":
            for arm, row in recorded.items():
                if arm != "baseline":
                    metrics = {**row, "hypotheses": int(row["hypotheses"]), "paraphrase_rows": int(row["paraphrase_rows"])}
                    rows.append(measured_row(name, arm, place, metrics, recorded=1, arm_seed=int(row["arm_seed"]),
                                             selected_hypotheses=int(row["hypotheses_selected"]),
                                             added_rows=int(row["augmentation_rows"]),
                                             train_rows_total=int(row["train_rows_total"]),
                                             validation_accuracy=row["validation_accuracy"],
                                             test_accuracy=row["test_accuracy"]))
        flips = {arm: population.flips(arm) for arm in population.arms}
        tests += [({**name, "place": place, "arm_a": a, "arm_b": b, "hypotheses": len(flips[a])}, flips[a], flips[b])
                  for a, b in COMPARISONS if a in flips and b in flips]
    return rows, tests, gates


# ---- what is printed --------------------------------------------------------------------

def gate_passed(name):
    """From the files of the gate that are in git, so it is known also after a clone."""
    folder = control_paths.gate_dir(name)
    if name == "gate_4":
        path = folder / "selections.csv"
        return path.exists() and bool(pd.read_csv(path)["same_as_expected"].all())
    return (folder / "gate_5.json").exists() and held_out.read_json(folder / "gate_5.json")["passed"]


def show_runs(wanted, smoke):
    """The state of every arm that has a folder, or that this summary was asked about."""
    print("\nTHE GATES OF EVERY ARM")
    finished, missing = 0, []
    for model in held_out.MODELS:
        for dataset in held_out.DATASETS:
            for arm in ARMS:
                combo = f"{model}__{dataset}"
                folder = result_dir(combo, arm, smoke)
                if not folder.exists() and f"{combo}:{arm}" not in wanted:
                    continue
                gates = held_out.read_json(folder / "gates.json") if (folder / "gates.json").exists() else {}
                state = {key: "PASSED" if gate["passed"] else "FAILED"
                         for key, gate in gates.items() if key.startswith("gate_")}
                text = "".join(f"  {key} {state.get(key, 'not reached')}" for key in ("gate_1", "gate_1b"))
                done = (folder / "arm.json").exists()    # written after everything else
                finished += done
                print(f"  {model + ' x ' + dataset:28s}{arm:16s}{text}   {'FINISHED' if done else 'NOT FINISHED'}")
                if not done:
                    missing.append(f"{combo}:{arm}")
    for name, title in (("gate_4", "GATE 4, the selections"), ("gate_5", "GATE 5, BERT-base x ANLI")):
        state = "PASSED" if gate_passed(name) else "FAILED or not run (its log says why)"
        print(f"  {title}: {state}")
    return finished, missing


def main(wanted=(), smoke=None):
    finished, missing = show_runs(set(wanted), smoke)
    print("\nEXPORTS")
    rows, jobs, gates = [], [], []
    for dataset in held_out.DATASETS:
        size = build(dataset, smoke)
        if size is not None:
            print(f"  {export_path(dataset, smoke).name}  {size:.1f} MB")
        if not export_path(dataset, smoke).exists():
            continue
        export = ArmsExport(dataset, smoke)
        for model in held_out.MODELS:
            if export.arms(model) and not smoke:     # a smoke test measures 50 hypotheses, so it has no table
                parts = one_combination(export, model, dataset, smoke)
                for total, part in zip((rows, jobs, gates), parts):
                    total += part
    if not rows:
        print("  no arm is finished yet" if not smoke else "  a smoke test has no tables")
        return
    order = {(m, d): i for i, (m, d) in enumerate((m, d) for m in held_out.MODELS for d in held_out.DATASETS)}

    def save(table, name):
        table = table.iloc[np.argsort([order[c] for c in zip(table["model"], table["dataset"])], kind="stable")]
        for column in ("arm_seed", "selected_hypotheses", "added_rows", "train_rows_total", "optimizer_steps"):
            if column in table:
                table[column] = pd.to_numeric(table[column]).astype("Int64")
        path = atomic_io.to_csv(table, root(smoke) / "results" / f"{name}.csv", index=False)
        print(f"\n{name.upper()}: {len(table)} rows -> {path.relative_to(held_out.PIPELINE_DIR)}")
        return table

    show = lambda table, **more: print(table.to_string(index=False, **{"float_format": lambda x: f"{x:.4f}", **more}))
    gates = save(pd.DataFrame(gates), "gates")
    five = gates[gates["gate_5_rfr"].notna()]
    if len(five):
        show(five[["model", "dataset", "arm", "gate_5_rfr", "gate_5_recorded_rfr", "gate_5_difference", "gate_5_passed"]])
        outside = five[~five["gate_5_passed"].astype(bool)]
        for _, row in outside.iterrows():
            print(f"  OUTSIDE GATE 5: {row['model']} x {row['dataset']}, {row['arm']}, difference {row['gate_5_difference']:+.4f}")
    arms = save(pd.DataFrame(rows), "control_arms")
    show(arms[["model", "dataset", "arm", "place", "recorded", "added_rows", "optimizer_steps", "test_accuracy", "rfr", "sfr",
               "pc", "pa", "hypotheses_still_correct", "hypotheses"]])
    if jobs:
        tests = save(pd.DataFrame(run_tests(jobs, smoke)), "control_arms_tests")
        show(tests[["model", "dataset", "place", "arm_a", "arm_b", "rfr_a", "rfr_b", "rfr_difference", "ci95_low",
                    "ci95_high", "mcnemar_exact_p"]], formatters={"mcnemar_exact_p": "{:.3g}".format})
    print(f"\nFINISHED: {finished} arms")
    if missing:
        print(f"MISSING:  {', '.join(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expect", nargs="*", default=(), metavar="COMBO:ARM",
                        help="arms to name as missing when they are not finished, for example BERT-base__ANLI:no-data")
    parser.add_argument("--smoke", metavar="NAME", help="read smoke/NAME/")
    args = parser.parse_args()
    main(args.expect, args.smoke)
