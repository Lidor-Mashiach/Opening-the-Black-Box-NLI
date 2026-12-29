"""The measurement of one combination. Started by measure_signals.py, which sets the folders first.

    1. gates 1 and 1b     the loaded model is the one that Phase A measured
    2. the bank           every training hypothesis that the model classifies correctly, at every layer
    3. the neighbors      the labels of the 75 nearest at every layer, for the hypotheses of the
                          population of Phase A (without themselves) and for ALL the test hypotheses
    4. gate 3             the new Credibility is the one that Phase A recorded
    5. the signals        exact counts, and the class probabilities from predict()

A gate that fails ends the job with an error, and no result is written. No
paraphrase goes through the model, except the twelve of example_neighbors.py.
"""
import gc
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import signal_paths                                  # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import example_neighbors
import measure
import neighbor_counts
import numpy as np
import pandas as pd
import signal_metrics
import torch
from evaluate_held_out import encode_hypotheses
from signal_paths import K, SEED

from common import atomic_io, data_loading, model_utils
from common.config_loader import bank_dir, checkpoint_dir, combo_name, load_config
from common.dknn_engine import neighbor_labels_pass
from common.encoding import encode_hypothesis_bank, load_bank
from common.filtering import build_filtered_dataset

NOT_IN_POPULATION = 65535
KEPT_TOLERANCE = 0.001
CREDIBILITY_TOLERANCE = 0.005
CREDIBILITY_CORRELATION = 0.999
RATIO_TOLERANCE = 0.05
SMOKE_TRAIN_ROWS = 2000                              # a small bank, for the smoke test only


# ---- using the functions of Phase A ------------------------------------------

def link_weights(cfg, weights):
    """The place where resolve_checkpoint looks first, as a link to Models/finetuned/<COMBO>/."""
    link = checkpoint_dir(cfg)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(weights.resolve(), target_is_directory=True)


@contextmanager
def loaded_once(model, tokenizer, device, weights, train_rows=None):
    """Inside this block the functions of Phase A get the model that is already loaded.

    Each of them loads the classifier by itself. Two copies of a decoder do not
    fit on one GPU, and the probabilities have to come from the same pass as the
    predictions. So the loader hands them this model, after checking that they
    asked for the same weights. train_rows shortens the training split, for the
    smoke test only.
    """
    def loader(cfg, checkpoint=None):
        print(f"[weights] resolve_checkpoint returned {checkpoint}")
        print(f"[weights] which points to {Path(checkpoint).resolve()}", flush=True)
        if Path(checkpoint).resolve() != Path(weights).resolve():
            sys.exit("STOP: these are not the weights that passed the gates")
        return model, tokenizer, device

    load_split = data_loading.load_nli

    def short_split(cfg, split):
        rows = load_split(cfg, split)
        return rows if split != "train" or train_rows is None else rows.select(range(min(train_rows, len(rows))))

    with mock.patch.object(model_utils, "load_model_and_tokenizer", loader), \
            mock.patch.object(data_loading, "load_nli", short_split):
        yield


def check_kept(kept, recorded, smoke):
    """The model classifies correctly as many training hypotheses as Phase A recorded."""
    passed = abs(kept - recorded) <= KEPT_TOLERANCE * recorded
    print(f"[filter]  {kept:,} training hypotheses are classified correctly, recorded {recorded:,}, "
          f"allowed difference {KEPT_TOLERANCE:.1%} -> "
          f"{'PASSED' if passed else 'not compared in a smoke test' if smoke else 'FAILED'}", flush=True)
    if not passed and not smoke:
        sys.exit("STOP: the correct training hypotheses are not the ones of Phase A")
    return {"kept_correct_rows": kept, "recorded_kept_correct_rows": recorded, "passed": passed}


# ---- the two groups of hypotheses ----------------------------------------------

def phase_a_population(dataset, model_key):
    """The population of Phase A: one row for each hypothesis, with its flips and its recorded Credibility."""
    export = held_out.PhaseAExport(dataset)
    hypothesis, prediction, label = export("hypothesis_of_row"), export("prediction", model_key), export("label")
    row = prediction != -1
    table = pd.DataFrame({
        "pair_id": export.pair_id,
        "position": np.arange(len(export.pair_id), dtype=np.int32),
        "recorded_count": export("credibility_count", model_key).astype(np.int64),
        "in_report": export("in_report", model_key),
        "flips": np.bincount(hypothesis[row], weights=(prediction != label)[row],
                             minlength=len(export.pair_id)).astype(np.int64),
        "paraphrases": np.bincount(hypothesis[row], minlength=len(export.pair_id))})
    table["label"] = 0
    table.loc[hypothesis[row], "label"] = label[row]
    return table[table["recorded_count"] != NOT_IN_POPULATION].reset_index(drop=True)


def count_train(bank_reps, bank_labels, rows, predictions, cfg):
    """The counts of hypotheses that are in the bank, each without itself, as Phase A does it."""
    superbatch, tile = int(cfg["dknn"]["superbatch_rows"]), int(cfg["dknn"]["query_tile"])
    parts = []
    for start in range(0, len(rows), superbatch):
        part = rows[start:start + superbatch]
        queries = np.empty((len(part), bank_reps.shape[0], bank_reps.shape[2]), dtype=np.float16)
        for layer in range(bank_reps.shape[0]):      # one layer at a time, so the bank is read in order
            queries[:, layer] = bank_reps[layer][part]
        labels = neighbor_labels_pass(bank_reps, bank_labels, queries, K, exclude_self_rows=part, query_tile=tile)
        del queries
        parts.append(neighbor_counts.count(labels, predictions[start:start + superbatch]))
        print(f"  [train neighbors] {start + len(part):,}/{len(rows):,}", flush=True)
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def signals(predictions, probabilities, counts):
    """What is saved for every hypothesis."""
    confidence, margin = signal_metrics.confidence_and_margin(probabilities)
    saved = {"prediction": np.asarray(predictions, dtype=np.int8), "probabilities": probabilities,
             "confidence": confidence, "margin": margin}
    saved.update({name: values for name, values in counts.items() if name not in ("agreement", "probe")})
    return saved


# ---- gate 3 -------------------------------------------------------------------------

def gate_3(combo, train, counts, n_layers, recorded_ratio, smoke):
    """The Credibility of the training hypotheses, against the one that Phase A recorded."""
    new = counts["credibility_count"] / (K * n_layers)
    old = train["recorded_count"].to_numpy() / (K * n_layers)
    difference = float(np.abs(new - old).mean())
    correlation = 1.0 if np.array_equal(new, old) else float(np.corrcoef(new, old)[0, 1])
    report = train["in_report"].to_numpy() == 1
    ratio = signal_metrics.ratio(signal_metrics.below_one_std(new[report]), train["flips"].to_numpy()[report],
                                 train["paraphrases"].to_numpy()[report])
    if ratio is None or recorded_ratio is None:
        same_ratio = ratio is None and recorded_ratio is None
    else:
        same_ratio = abs(ratio - recorded_ratio) <= RATIO_TOLERANCE
    passed = bool(difference < CREDIBILITY_TOLERANCE and correlation > CREDIBILITY_CORRELATION and same_ratio)
    show = lambda x: "none" if x is None else f"{x:.4f}"
    print(f"[gate 3]  {combo}: mean absolute difference of Credibility {difference:.6f}, "
          f"needed below {CREDIBILITY_TOLERANCE}")
    print(f"          correlation {correlation:.6f}, needed above {CREDIBILITY_CORRELATION}")
    print(f"          flip ratio {show(ratio)}, recorded {show(recorded_ratio)}, allowed difference {RATIO_TOLERANCE}")
    print(f"          -> {'PASSED' if passed else 'not compared in a smoke test' if smoke else 'FAILED'}", flush=True)
    return {"mean_absolute_difference": difference, "correlation": correlation,
            "identical_share": float((counts["credibility_count"] == train["recorded_count"].to_numpy()).mean()),
            "flip_ratio": ratio, "recorded_flip_ratio": recorded_ratio, "passed": passed}


# ---- one run ------------------------------------------------------------------------

def measure_combination(cfg, folder, smoke):
    combo, clock = combo_name(cfg), time.time()

    def stage(text):
        print(f"\n===== {(time.time() - clock) / 60:7.1f} min  {text}", flush=True)

    recorded = held_out.recorded(combo)
    weights, proof = held_out.checked_weights(cfg)
    print(f"[signals] {combo}. Weights verified by: {proof}", flush=True)
    link_weights(cfg, weights)
    model, tokenizer, device = model_utils.load_model_and_tokenizer(cfg, checkpoint=weights)

    stage("gates 1 and 1b")
    test = measure.load_split(cfg, "test")
    hypotheses, gates = measure.opening_gates(model, tokenizer, device, cfg, test,
                                              measure.about(cfg, proof, device), folder / "gates.json")
    if smoke:
        test = test.head(held_out.SMOKE_HYPOTHESES)
        hypotheses = hypotheses.head(held_out.SMOKE_HYPOTHESES).copy()

    stage("the training hypotheses that the model classifies correctly")
    with loaded_once(model, tokenizer, device, weights, SMOKE_TRAIN_ROWS if smoke else None):
        with measure.LogitRecorder(model, recompute=True) as recorder:
            kept = build_filtered_dataset(cfg["model_key"], cfg["dataset_key"])
        gates["filter"] = check_kept(len(kept), recorded["correct_hypotheses"], smoke)
        atomic_io.write_json(folder / "gates.json", gates)
        stage("the bank of representations")
        encode_hypothesis_bank(cfg["model_key"], cfg["dataset_key"])
        train_ids = pd.Index(measure.load_split(cfg, "train")["pair_id"])
    bank_reps, bank_labels, bank_ids = load_bank(cfg)
    if not np.array_equal(bank_ids, kept["pair_id"].to_numpy(dtype=str)):
        sys.exit("STOP: the rows of the bank are not the correct training hypotheses")
    n_layers = bank_reps.shape[0]

    # ---- the training group: the population of Phase A, in the order of the bank ----
    population = phase_a_population(cfg["dataset_key"], cfg["model_key"])
    population["bank_row"] = pd.Index(bank_ids).get_indexer(population["pair_id"])
    train = population[population["bank_row"] >= 0].sort_values("bank_row").reset_index(drop=True)
    if smoke:
        train = train.head(held_out.SMOKE_HYPOTHESES)
    if not np.array_equal(train["label"], np.asarray(bank_labels)[train["bank_row"]]):
        sys.exit("STOP: the gold labels of the bank and of Predictions-Export.zip differ")
    left = 0 if smoke else len(population) - len(train)
    gates["train_group"] = {"population_of_phase_a": len(population), "measured": len(train),
                            "left_out_not_classified_correctly_now": left,
                            "left_out_percent": 100 * left / len(population)}
    print(f"[train]   {len(train):,} of the {len(population):,} hypotheses of Phase A are measured. "
          f"{left} ({gates['train_group']['left_out_percent']:.4f}%) are not classified correctly now")
    probabilities = recorder.probabilities(train["label"].to_numpy(), train_ids.get_indexer(train["pair_id"]))
    del recorder

    stage("the test hypotheses and the examples")
    vectors, _ = encode_hypotheses(model, tokenizer, device, test.to_dict("list"), hypotheses, cfg)
    examples = example_neighbors.find(model, tokenizer, device, cfg, bank_reps, bank_labels, bank_ids, kept)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stage("the neighbors of the test hypotheses")
    test_counts = neighbor_counts.count(
        neighbor_labels_pass(bank_reps, bank_labels, vectors, K, query_tile=int(cfg["dknn"]["query_tile"])),
        hypotheses["prediction"])
    del vectors
    stage("the neighbors of the training hypotheses")
    train_counts = count_train(bank_reps, bank_labels, train["bank_row"].to_numpy(), train["label"].to_numpy(), cfg)

    stage("gate 3")
    gates["gate_3"] = gate_3(combo, train, train_counts, n_layers, recorded["low_over_high_ratio"], smoke)
    atomic_io.write_json(folder / "gates.json", gates)
    if not gates["gate_3"]["passed"] and not smoke:
        sys.exit("STOP: gate 3 failed. This is not the Credibility that Phase A measured")

    # ---- what is kept -----------------------------------------------------------------
    test_table = hypotheses[["pair_id", "label", "prediction", *measure.PROBABILITIES]]
    train_table = train.assign(prediction=train["label"])
    train_table[measure.PROBABILITIES] = probabilities
    gates["probabilities"] = {"train": measure.precision_report(train_table), "test": measure.precision_report(test_table)}
    np.savez(folder / "train.npz", position=train["position"].to_numpy(np.int32),
             label=train["label"].to_numpy(np.int8), **signals(train["label"], probabilities, train_counts),
             agreement_table=neighbor_counts.agreement_table(train_counts["agreement"], train["flips"] > 0),
             probe_is_gold=(train_counts["probe"] == train["label"].to_numpy()[:, None]).sum(axis=0).astype(np.int32))
    np.savez(folder / "test.npz", pair_id=test["pair_id"].to_numpy(dtype=str), label=test["label"].to_numpy(np.int8),
             **signals(hypotheses["prediction"], hypotheses[measure.PROBABILITIES].to_numpy(np.float32), test_counts),
             agreement=test_counts["agreement"], probe=test_counts["probe"])
    atomic_io.to_csv(examples, folder / "example_neighbors.csv", index=False)
    gates["layers"], gates["k"], gates["bank_rows"] = n_layers, K, int(bank_reps.shape[1])
    gates["minutes"] = round((time.time() - clock) / 60, 1)
    atomic_io.write_json(folder / "gates.json", gates)
    print(f"\n[signals] {combo}: {len(train):,} training and {len(test):,} test hypotheses, bank of "
          f"{bank_reps.shape[1]:,} x {n_layers} layers, {gates['minutes']} minutes -> FINISHED")


def run(model_key, dataset_key, work, smoke=None):
    cfg = load_config(model_key, dataset_key)
    if cfg["seed"] != SEED:
        sys.exit(f"STOP: the seed is {cfg['seed']}, expected {SEED}")
    folder = held_out.start_folder(signal_paths.result_dir(combo_name(cfg), smoke))
    if folder is None:
        return
    shutil.rmtree(bank_dir(cfg), ignore_errors=True)     # left by a job that was stopped
    try:
        measure_combination(cfg, folder, smoke)
    finally:
        shutil.rmtree(bank_dir(cfg), ignore_errors=True)
    shutil.rmtree(work)                                  # the copy of the correct hypotheses, and the link
    held_out.finish_folder(folder)
