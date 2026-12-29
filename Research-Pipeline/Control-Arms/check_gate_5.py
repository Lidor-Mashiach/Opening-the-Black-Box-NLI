"""Gate 5: the arms that repeat a run of Phase B give the same fooling rate.

targeted and random were already trained in Phase B with the same seed. The RFR on
the evaluation paraphrases has to be within 0.01 of the one in phase_b_runs.csv.
Training on a GPU is not deterministic, so it is close and not identical.

On BERT-base x ANLI this gate decides whether any other arm is trained. On the
other combinations summarize.py only reports it.

Run:  python check_gate_5.py
"""
import sys

import control_paths                                 # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import pandas as pd
from control_paths import SEED, gate_dir, result_dir

from common import atomic_io

COMBINATION = ("BERT-base", "ANLI")
REPEATED = ("targeted", "random")
TOLERANCE = 0.01
RUNS = held_out.PIPELINE_DIR / "PhaseB" / "results" / "phase_b_runs.csv"


def recorded_runs(model, dataset):
    """The rows of Phase B on this seed, {arm: row}. Empty when it did not run this combination."""
    table = pd.read_csv(RUNS)
    table = table[(table["model"] == model) & (table["dataset"] == dataset) & (table["seed"] == SEED)]
    return {row["arm"]: row for _, row in table.iterrows() if isinstance(row["arm"], str)}


def compare(arm, now, recorded):
    was = float(recorded[arm]["relaxed_fooling_rate"])
    return {"arm": arm, "rfr": now, "recorded_rfr": was, "difference": now - was, "passed": abs(now - was) <= TOLERANCE}


def main():
    folder = held_out.start_folder(gate_dir("gate_5"))
    if folder is None:
        return
    model, dataset = COMBINATION
    recorded, lines = recorded_runs(model, dataset), []
    for arm in REPEATED:
        run = result_dir(f"{model}__{dataset}", arm)
        if not held_out.is_done(run):
            sys.exit(f"STOP: the arm {arm} of {model} x {dataset} is not complete")
        lines.append(compare(arm, held_out.read_json(run / "arm.json")["evaluation"]["relaxed_fooling_rate"], recorded))
        print(f"[gate 5]  {model} x {dataset}, {arm}: RFR {lines[-1]['rfr']:.5f}, recorded {lines[-1]['recorded_rfr']:.5f}, "
              f"allowed difference {TOLERANCE} -> {'PASSED' if lines[-1]['passed'] else 'FAILED'}")
    atomic_io.write_json(folder / "gate_5.json", {"arms": lines, "passed": all(line["passed"] for line in lines)})
    if not all(line["passed"] for line in lines):
        sys.exit("STOP: gate 5 failed. The training here is not the training of Phase B, so no other arm starts")
    held_out.finish_folder(folder)


if __name__ == "__main__":
    main()
