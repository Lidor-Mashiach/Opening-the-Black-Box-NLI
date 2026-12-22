"""Step-4f: write this (combination, seed) record, then release its disk.

WHY THIS EXISTS
    The published study kept every combination's derived data alive until one
    aggregation job had read all of it, then archived the whole run together.
    That does not scale: 21 cells, some of them 8B decoders whose
    representation bank alone runs to hundreds of gigabytes, cannot all be on
    disk at once.

    This inverts it. Each combination finishes ALONE, distils everything the
    analysis will ever need into one small JSON record, and then deletes its
    heavy artifacts. Mean and standard deviation are computed later from the
    records, so nothing has to be held alive for anyone else.

THE RECORD IS ALSO THE MARKER
    seed_registry picks a combination's next seed by looking for the record.
    So the record is written LAST and ATOMICALLY: everything it describes has
    already succeeded, and a job killed mid-write leaves no file rather than a
    half-written one. A half-written record would take the combination out of
    the seed rotation while holding no usable numbers - the worst of both.

WHAT IS DELETED, AND WHEN
    Only after the record is safely on disk, and only this combination's own
    artifacts:

      Runtime-Data/<MODEL>/<DATASET>/   the reduced dataset copy, the
                                       per-model paraphrase copy and the
                                       layer encodings - the bulk of it
      Models/finetuned/<COMBO>/         the fine-tuned weights, UNLESS this
                                       combination still needs Phase B, or the
                                       checkpoint is a published one that was
                                       never ours to delete

    Nothing shared is touched: the datasets, the paraphrase banks, the
    augmentation banks, the tuned configs and the Optuna studies all survive,
    and so do every other combination's artifacts.

    --keep-weights and --keep-runtime suspend either half for debugging.

Run automatically at the end of run_pipeline.py. Standalone:
    python record_seed.py --model BERT-base --dataset SNLI --seed 1238762169
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

import pandas as pd

from common.config_loader import (checkpoint_dir, combo_runtime_dir,
                                  load_config, step_results_dir)
from common.logging_utils import banner, log
from common import seed_registry

RESULTS = HERE / "results"

# Verdict that sends a combination on to Phase B. Identical to the published
# study's gate: only `generalization` says the paraphrases landed where
# training data is thin, and augmentation is a data instrument.
PHASE_B_VERDICT = "generalization"

# Runtime files Phase B READS rather than rebuilds. Kept when the diagnosis
# says Phase B is indicated on this seed, deleted with everything else when it
# is not. Both are small next to the encodings they sit beside.
PHASE_B_INPUTS = ("paraphrases_used.csv", "train_correct.csv")

# The four consistency metrics every sealed record must carry. A record
# missing any of them is refused rather than sealed - see collect_record.
HEADLINE_METRICS = ("relaxed_fooling_rate", "strict_fooling_rate",
                    "paraphrastic_consistency", "pattern_accuracy")


def collect_record(model_key, dataset_key, seed):
    """Everything the analysis will ever need from this run, in one payload.

    Pulled from the artifacts the steps already produced rather than
    recomputed, so the record cannot disagree with the files it summarises.
    No metric is calculated here.
    """
    combo = f"{model_key}__{dataset_key}"
    record = {}

    # --- this combination's report row, read from ITS OWN file ------------
    # Never from the shared final_report.csv: other combinations' jobs rewrite
    # that table while this one runs, and reading it back once returned
    # another combination's contents, so records were sealed without RFR,
    # SFR, PC and PA - the study's headline metrics - and nothing said so.
    row_file = RESULTS / combo / "report_row.json"
    if not row_file.exists():
        raise SystemExit(
            f"[record] no report row at {row_file}\n"
            f"          Step-4 final_report.py writes it. The record is the "
            f"completion marker, so it is never written without one. Re-run "
            f"Step-4 for {combo}.")
    row = json.loads(row_file.read_text())
    record["report"] = {k: (None if isinstance(v, float) and v != v else v)
                        for k, v in row.items()}

    # A record without its headline metrics must NEVER be sealed. Sealing
    # claims the seed, so a silently incomplete record would drop these
    # numbers from the study for good while the rotation moved on. Refusing
    # here leaves the seed unclaimed, so it is simply run again.
    missing = [k for k in HEADLINE_METRICS if record["report"].get(k) is None]
    if missing:
        raise SystemExit(
            f"[record] REFUSING TO SEAL {combo} seed {seed}: the report row is "
            f"missing {missing}.\n"
            f"          These are the study's headline metrics. Re-run Step-4 "
            f"for this combination - the seed stays unclaimed until then.")

    # --- the diagnosis, verbatim ------------------------------------------
    diagnosis = RESULTS / combo / "diagnosis.json"
    if not diagnosis.exists():
        raise SystemExit(
            f"[record] no diagnosis at {diagnosis}\n"
            f"          The record is the completion marker, so it is only "
            f"written when the run actually produced a diagnosis. Re-run "
            f"Step-4 for {combo}.")
    record["diagnosis"] = json.loads(diagnosis.read_text())

    # --- supporting summaries, when the steps wrote them ------------------
    step3 = step_results_dir("Step-3_DkNN-and-Layer-Distance",
                             load_config(model_key, dataset_key))
    for name, key in (("k_selection.json", "k_selection"),
                      ("credibility_summary.json", "credibility"),
                      ("distance_summary.json", "layer_distance")):
        path = step3 / name
        if path.exists():
            record[key] = json.loads(path.read_text())

    step1 = step_results_dir("Step-1_Train-Filter-Encode",
                             load_config(model_key, dataset_key))
    for name, key in (("baseline_eval.json", "accuracy"),
                      ("filter_stats.json", "filtering"),
                      ("train_metrics.json", "training")):
        path = step1 / name
        if path.exists():
            record[key] = json.loads(path.read_text())

    verdict = record["diagnosis"].get("credibility_verdict")
    record["credibility_verdict"] = verdict
    record["needs_phase_b"] = verdict == PHASE_B_VERDICT
    record["phase_b_gate_reason"] = (
        f"verdict '{verdict}' - augmentation is a data instrument and only "
        f"'{PHASE_B_VERDICT}' says the failure is a data problem")
    return record


def release_disk(model_key, dataset_key, needs_phase_b,
                 keep_runtime=False, keep_weights=False):
    """Delete this combination's heavy artifacts. Record already written."""
    cfg = load_config(model_key, dataset_key)
    combo = f"{model_key}__{dataset_key}"
    freed = 0

    def _size(path):
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    runtime = combo_runtime_dir(cfg)
    if keep_runtime:
        log("CLEAN", "runtime data kept (--keep-runtime)", model_key, dataset_key)
    elif runtime.exists():
        # The bulk here is the layer-wise encodings - [n, L, dim] in fp16,
        # tens to hundreds of gigabytes - and the reduced dataset copy. Their
        # only consumers ran earlier in this same pipeline.
        #
        # TWO SMALL CSVs ARE NOT DELETED WHEN PHASE B IS INDICATED. Phase B
        # does not rebuild them, it reads them:
        #
        #   paraphrases_used.csv  the TEST SET, copied verbatim into every arm
        #                         so all four arms are measured on exactly the
        #                         hypotheses Phase A measured. compare_arms
        #                         and significance_tests also read it for the
        #                         gold labels, and they run after every arm.
        #   train_correct.csv     the training base each arm augments.
        #
        # Deleting them would make the intervention impossible for this seed,
        # and would do it silently at the START of a Phase B job rather than
        # here. They are a rounding error against the encodings.
        for item in sorted(runtime.iterdir()):
            if needs_phase_b and item.name in PHASE_B_INPUTS:
                continue
            if item.is_dir():
                freed += _size(item)
                shutil.rmtree(item, ignore_errors=True)
            else:
                freed += item.stat().st_size
                item.unlink(missing_ok=True)
        remaining = sorted(p.name for p in runtime.iterdir()) if runtime.exists() else []
        if remaining:
            log("CLEAN", f"runtime released, KEPT for Phase B: "
                f"{', '.join(remaining)}", model_key, dataset_key)
        else:
            shutil.rmtree(runtime, ignore_errors=True)
            log("CLEAN", f"runtime data fully released -> {runtime}",
                model_key, dataset_key)

    ckpt = checkpoint_dir(cfg)
    published = bool((cfg.get("nli_checkpoints") or {}).get(dataset_key))
    if keep_weights:
        log("CLEAN", "weights kept (--keep-weights)", model_key, dataset_key)
    elif published:
        # Not ours: resolve_checkpoint downloaded a published checkpoint into
        # this folder, and deleting it would force a re-download on every seed.
        log("CLEAN", f"weights kept - {combo} uses a PUBLISHED checkpoint, "
            f"which is shared across seeds and was never run-derived",
            model_key, dataset_key)
    elif needs_phase_b:
        # Phase B continues training FROM these weights. Deleting them here
        # would make the intervention impossible for this seed.
        log("CLEAN", f"weights kept - {combo} needs Phase B on this seed and "
            f"Phase B continues from them", model_key, dataset_key)
    elif ckpt.exists():
        freed += _size(ckpt)
        shutil.rmtree(ckpt, ignore_errors=True)
        log("CLEAN", f"weights released - no Phase B on this seed -> {ckpt}",
            model_key, dataset_key)

    if freed:
        log("CLEAN", f"{freed / 1024**3:.2f} GB released for {combo}",
            model_key, dataset_key)
    return freed


def main(model_key, dataset_key, seed, keep_runtime, keep_weights):
    banner("RECORD", f"sealing seed {seed}", model_key, dataset_key)
    record = collect_record(model_key, dataset_key, seed)

    verdict = record["credibility_verdict"]
    if record["needs_phase_b"]:
        log("RECORD", f"verdict '{verdict}' -> Phase B WILL run on this seed",
            model_key, dataset_key)
    else:
        log("RECORD", f"verdict '{verdict}' -> Phase B is NOT indicated on "
            f"this seed", model_key, dataset_key)

    # written LAST: it is the completion marker for the seed rotation
    seed_registry.write_phase_a_record(model_key, dataset_key, seed, record)

    release_disk(model_key, dataset_key, record["needs_phase_b"],
                 keep_runtime, keep_weights)

    done = seed_registry.completed_seeds(model_key, dataset_key)
    remaining = seed_registry.next_seed(model_key, dataset_key)
    total = len(seed_registry.load_seeds())
    if remaining is None:
        log("RECORD", f"all {total} registry seed(s) complete for this "
            f"combination", model_key, dataset_key)
    else:
        log("RECORD", f"{len(done)}/{total} seed(s) done - next is {remaining}",
            model_key, dataset_key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--keep-runtime", action="store_true",
                        help="do not delete the encodings and dataset copies")
    parser.add_argument("--keep-weights", action="store_true",
                        help="do not delete the fine-tuned weights even when "
                             "Phase B is not indicated")
    args = parser.parse_args()
    main(args.model, args.dataset, args.seed, args.keep_runtime,
         args.keep_weights)
