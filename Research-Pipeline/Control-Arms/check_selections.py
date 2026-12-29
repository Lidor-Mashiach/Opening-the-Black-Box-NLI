"""Gate 4: the selections of all the 21 combinations, before any training. No GPU.

Every number must be exactly the one of expected_selections.csv. For the 19
combinations that ran Phase B on this seed, the added rows must also be the
primary_budget that Phase B recorded in arm_budget.json.

Run:  python check_selections.py
"""
import sys

import control_paths                                 # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import pandas as pd
import selections

from common import atomic_io


def recorded_budget(model, dataset):
    """What Phase B recorded on this seed, or None when it did not run this combination."""
    if not selections.ran_in_phase_b(model, dataset):
        return None
    combo = f"{model}__{dataset}"
    payload = held_out.read_json(selections.PHASE_B / "generated" / dataset / combo / "arm_budget.json")
    if payload["run_seed"] != control_paths.SEED:
        sys.exit(f"STOP: arm_budget.json of {combo} belongs to seed {payload['run_seed']}")
    return payload["budgets"][combo]["primary_budget"]


def main():
    folder = held_out.start_folder(control_paths.gate_dir("gate_4"))
    if folder is None:
        return
    rows, failed = [], []
    for dataset in held_out.DATASETS:
        bank = selections.augmentation_bank(dataset)
        for model in held_out.MODELS:
            selection = selections.Selection(model, dataset, bank)
            now, wanted, budget = selection.table_row(), selections.expected(model, dataset), recorded_budget(model, dataset)
            ok = now == wanted and budget in (None, now["added_rows"])
            low = selection.added("low-credibility", None)
            rows.append({"model": model, "dataset": dataset, **now, "recorded_budget_of_phase_b": budget,
                         "low_credibility_selected": selection.selected("low-credibility"),
                         "low_credibility_added_rows": len(low), "same_as_expected": ok})
            print(f"[gate 4]  {model + ' x ' + dataset:28s}{'ok' if ok else 'DIFFERENT'}  {now}", flush=True)
            if not ok:
                failed.append(f"{model} x {dataset}")
                print(f"          expected {wanted}, budget of Phase B {budget}")
            if len(low) != now["added_rows"]:
                failed.append(f"{model} x {dataset} (low-credibility adds {len(low)} rows)")
    table = pd.DataFrame(rows)
    table["recorded_budget_of_phase_b"] = table["recorded_budget_of_phase_b"].astype("Int64")
    atomic_io.to_csv(table, folder / "selections.csv", index=False)
    if failed:
        sys.exit(f"STOP: gate 4 FAILED for {', '.join(failed)}")
    print("[gate 4]  PASSED, all 21 selections are exactly the expected ones")
    held_out.finish_folder(folder)


if __name__ == "__main__":
    main()
