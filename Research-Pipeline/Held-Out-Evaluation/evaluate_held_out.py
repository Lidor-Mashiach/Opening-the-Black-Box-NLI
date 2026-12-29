"""Measure one fine-tuned model on hypotheses that it did not see in training.

Inference only. The measurement is the one of Phase A, through the same
functions: predict() decides which hypotheses the model classifies correctly,
iter_predictions_and_reps() gives the prediction and the representations of
every paraphrase in one pass, and eval_metrics/ computes every number.

Two stages:
    gate2   on the TRAINING bank of BERT-base x ANLI, this script must reproduce Phase A
    full    the test bank. Runs only after gate 2 passed

Both begin with gate 1 (test accuracy) and gate 1b (the predictions of Phase A on
20,000 paraphrases). A gate that fails ends the job with an error and no result.

Run:  python evaluate_held_out.py --model BERT-base --dataset ANLI --stage gate2
      python evaluate_held_out.py --model BERT-base --dataset ANLI
"""
import argparse
import sys

import held_out                                      # first, it sets the import paths
import control_pairs
import measure
import numpy as np
import pandas as pd
from measure import PROBABILITIES

from common import atomic_io, model_utils, rep_stream
from common.config_loader import combo_name, load_config, paraphrase_bank_csv
from common.dknn_engine import layer_cosine_distances

GATE_2 = ("BERT-base", "ANLI")
GATE_2_FOLDER = "gate_2_BERT-base__ANLI"
COUNT_TOLERANCE = 0.001
DISTANCE_CHUNK = 4096


# ---- running the model ------------------------------------------------------

def encode_hypotheses(model, tokenizer, device, split, hypotheses, cfg):
    """Representations [hypothesis, layer, dimension] of every hypothesis.

    The correct ones come first, in their original order. This is the order in
    which Phase A encodes them, so the batches are the same.
    """
    order = np.argsort(~hypotheses["correct"].to_numpy(), kind="stable")
    premises, texts = np.asarray(split["premise"], dtype=object), np.asarray(split["hypothesis"], dtype=object)
    vectors, predictions = None, np.empty(len(order), dtype=np.int64)
    for start, end, batch_predictions, batch in rep_stream.iter_predictions_and_reps(
            model, tokenizer, device, premises[order].tolist(), texts[order].tolist(), cfg, desc="encode"):
        if vectors is None:
            vectors = np.empty((len(order), *batch.shape[1:]), dtype=np.float16)
        vectors[order[start:end]] = batch
        predictions[order[start:end]] = batch_predictions
    return vectors, predictions


def run_paraphrases(model, tokenizer, device, bank, hypotheses, vectors, cfg):
    """One row for each paraphrase, and its distance to its own hypothesis at every layer.

    Paraphrases of the population come first, again to keep the batches of Phase A.
    """
    place = pd.Series(np.arange(len(hypotheses)), index=hypotheses["pair_id"])
    rows = place.loc[bank["pair_id"]].to_numpy()
    in_population = hypotheses["correct"].to_numpy()[rows]
    order = np.argsort(~in_population, kind="stable")
    bank, rows, in_population = bank.iloc[order].reset_index(drop=True), rows[order], in_population[order]

    predictions = np.empty(len(bank), dtype=np.int64)
    distances = np.empty((len(bank), vectors.shape[1]), dtype=np.float16)
    with measure.LogitRecorder(model) as recorder:
        for start, end, batch_predictions, batch in rep_stream.iter_predictions_and_reps(
                model, tokenizer, device, bank["premise"].tolist(), bank["paraphrase"].tolist(),
                cfg, desc="paraphrases"):
            predictions[start:end] = batch_predictions
            distances[start:end] = layer_cosine_distances(vectors[rows[start:end]], batch)
    table = pd.DataFrame({
        "pair_id": bank["pair_id"], "para_idx": bank["para_idx"], "label": bank["label"],
        "hypothesis_prediction": hypotheses["prediction"].to_numpy()[rows],
        "prediction": predictions,
    })
    table[PROBABILITIES] = recorder.probabilities(predictions)
    table["in_population"] = in_population
    return table, distances


def control(hypotheses, split, vectors):
    """Layer distances of random pairs of hypotheses of the population."""
    population = np.flatnonzero(hypotheses["in_population"])
    pairs, different = control_pairs.draw(hypotheses["prediction"].to_numpy()[population],
                                          np.asarray(split["premise"], dtype=object)[population])
    pairs = population[pairs] if len(pairs) else np.empty((0, 2), dtype=np.int64)
    distances = np.empty((len(pairs), vectors.shape[1]), dtype=np.float16)
    for start in range(0, len(pairs), DISTANCE_CHUNK):
        part = pairs[start:start + DISTANCE_CHUNK]
        distances[start:start + len(part)] = layer_cosine_distances(vectors[part[:, 0]], vectors[part[:, 1]])
    ids = hypotheses["pair_id"].to_numpy()
    table = pd.DataFrame({"pair_id_1": ids[pairs[:, 0]], "pair_id_2": ids[pairs[:, 1]], "different_label": different})
    return table, distances


def control_distance(different, distances):
    """The control crossing layer, and the profile of all the layers."""
    different = np.asarray(different, dtype=bool)
    summary, profile = measure.crossing(distances[different], distances[~different])
    summary.update(pairs_different_label=int(different.sum()), pairs_same_label=int((~different).sum()))
    if profile is not None:
        profile = pd.DataFrame({"layer": np.arange(1, summary["n_layers"] + 1),
                                "mean_distance_different_label": profile[0],
                                "mean_distance_same_label": profile[1],
                                "threshold_same_label_mean_plus_std": profile[2]})
    return summary, profile


def check_bank(bank, split):
    """Every paraphrase must point at the hypothesis it was made from."""
    text = pd.Series(split["hypothesis"], index=split["pair_id"])
    unknown = ~bank["pair_id"].isin(text.index)
    if unknown.any():
        sys.exit(f"STOP: {int(unknown.sum())} rows of the bank have a pair_id that is not in the split")
    words = lambda texts: texts.str.split().str.join(" ").to_numpy()
    if len(bank) and not np.array_equal(words(bank["hypothesis"]), words(text.loc[bank["pair_id"]].astype(str))):
        sys.exit("STOP: the hypotheses in the bank are not the hypotheses of the split")


# ---- gate 2 -------------------------------------------------------------------

def gate_2(combo, metrics, distance):
    """Every number of Phase A on the training hypotheses, reproduced by this script."""
    old, old_distance = held_out.recorded(combo)["metrics"], held_out.recorded(combo)["layer_distance"]
    lines = []
    for name in ("relaxed_fooling_rate", "strict_fooling_rate", "paraphrastic_consistency",
                 "pattern_accuracy", "relaxed_fooling_rate_per_row"):
        lines.append((name, metrics[name], old[name], abs(metrics[name] - old[name]) <= measure.RATE_TOLERANCE))
    for name, new, was in (("hypotheses", metrics["hypotheses"], old["hypotheses"]),
                           ("paraphrase_rows", metrics["paraphrase_rows"], old["paraphrase_rows"]),
                           ("n_consistent", distance["n_consistent"], old_distance["n_consistent"]),
                           ("n_inconsistent", distance["n_inconsistent"], old_distance["n_inconsistent"])):
        lines.append((name, new, was, abs(new - was) <= COUNT_TOLERANCE * was))
    for name in ("n_layers", "crossing_layer"):
        lines.append((name, distance[name], old_distance[name], distance[name] == old_distance[name]))
    print(f"\n[gate 2]  {combo}, the training hypotheses, against Phase A")
    print(f"  {'quantity':32s}{'now':>14s}{'recorded':>14s}")
    for name, new, was, ok in lines:
        show = (lambda x: f"{x:.5f}") if isinstance(was, float) else str
        print(f"  {name:32s}{show(new):>14s}{show(was):>14s}  {'ok' if ok else 'DIFFERENT'}")
    passed = all(ok for *_, ok in lines)
    print(f"[gate 2]  {'PASSED' if passed else 'FAILED'}\n", flush=True)
    return {"quantities": [dict(zip(("name", "now", "recorded", "ok"), line)) for line in lines], "passed": passed}


# ---- one run ----------------------------------------------------------------

def main(model_key, dataset_key, stage="full", smoke=None):
    cfg = load_config(model_key, dataset_key)
    combo = combo_name(cfg)
    if stage == "gate2" and (model_key, dataset_key) != GATE_2:
        sys.exit(f"STOP: gate 2 is defined on {' x '.join(GATE_2)}")
    test_bank = held_out.bank_dir(dataset_key, smoke)
    if stage == "full":
        if not smoke and not held_out.is_done(held_out.gate_dir(GATE_2_FOLDER)):
            sys.exit("STOP: gate 2 has not passed, so the test bank is not measured")
        if not held_out.is_done(test_bank):
            sys.exit(f"STOP: the test bank of {dataset_key} is not complete")

    folder = held_out.start_folder(held_out.result_dir(combo, smoke) if stage == "full"
                                   else held_out.gate_dir(GATE_2_FOLDER, smoke))
    if folder is None:
        return

    weights, proof = held_out.checked_weights(cfg)
    print(f"[held-out] {combo}, stage {stage}. Weights verified by: {proof}", flush=True)
    model, tokenizer, device = model_utils.load_model_and_tokenizer(cfg, checkpoint=weights)
    about = measure.about(cfg, proof, device)

    # ---- the gates come before anything else -----------------------------------
    test = measure.load_split(cfg, "test")
    hypotheses, gates = measure.opening_gates(model, tokenizer, device, cfg, test, about, folder / "gates.json")

    # ---- the hypotheses and their banks ------------------------------------------
    split = test
    banks = {"main": test_bank / "test_bank.csv", "no_label_gate": test_bank / "test_bank_no_label_gate.csv"}
    if stage == "gate2":
        split, banks = measure.load_split(cfg, "train"), {"main": paraphrase_bank_csv(cfg)}
    if smoke:
        split = split.head(held_out.SMOKE_HYPOTHESES)
    banks = {name: held_out.read_bank(path) for name, path in banks.items()}
    if smoke:
        banks = {name: bank[bank["pair_id"].isin(split["pair_id"])] for name, bank in banks.items()}
    if banks["main"].empty:
        sys.exit("STOP: the bank has no paraphrase for these hypotheses")
    split = split.to_dict("list")
    for bank in banks.values():
        check_bank(bank, split)

    if stage == "gate2":
        hypotheses = measure.classify_hypotheses(model, tokenizer, device, split, cfg)
    elif smoke:
        hypotheses = hypotheses.head(held_out.SMOKE_HYPOTHESES).copy()
    hypotheses["in_population"] = hypotheses["correct"] & hypotheses["pair_id"].isin(banks["main"]["pair_id"])
    vectors, stream_predictions = encode_hypotheses(model, tokenizer, device, split, hypotheses, cfg)

    # ---- the paraphrases ------------------------------------------------------------
    results = {**about, "split": "train" if stage == "gate2" else "test",
               "correct_hypotheses": int(hypotheses["correct"].sum()),
               "population": measure.precision_report(hypotheses[hypotheses["in_population"]]),
               "all_hypotheses": {
                   **measure.precision_report(hypotheses),
                   "label_differs_in_the_mixed_precision_pass":
                       int((stream_predictions != hypotheses["prediction"].to_numpy()).sum())}}
    for name, bank in banks.items():
        suffix = "" if name == "main" else f"_{name}"
        if bank.empty:
            results[name] = {"consistency": measure.consistency(bank)}
            continue
        paraphrases, distances = run_paraphrases(model, tokenizer, device, bank, hypotheses, vectors, cfg)
        atomic_io.to_csv(paraphrases, folder / f"paraphrases{suffix}.csv", index=False)
        np.save(folder / f"paraphrase_distances{suffix}.npy", distances)
        population = paraphrases["in_population"].to_numpy()
        rows = paraphrases[population]
        results[name] = {"consistency": measure.consistency(rows)}
        if name == "main":
            results[name]["layer_distance"], profile = measure.layer_distance(
                rows["prediction"] != rows["hypothesis_prediction"], distances[population])
            if profile is not None:
                atomic_io.to_csv(profile, folder / "layer_profile.csv", index=False)

    # ---- the control for Layer Distance ----------------------------------------------
    pairs, distances = control(hypotheses, split, vectors)
    atomic_io.to_csv(pairs, folder / "control_pairs.csv", index=False)
    np.save(folder / "control_distances.npy", distances)
    results["control"], profile = control_distance(pairs["different_label"], distances)
    if profile is not None:
        atomic_io.to_csv(profile, folder / "control_layer_profile.csv", index=False)

    atomic_io.to_csv(hypotheses, folder / "hypotheses.csv", index=False)
    atomic_io.write_json(folder / "metrics.json", results)

    if stage == "gate2" and not smoke:
        gates["gate_2"] = gate_2(combo, results["main"]["consistency"], results["main"]["layer_distance"])
        atomic_io.write_json(folder / "gates.json", gates)
        if not gates["gate_2"]["passed"]:
            sys.exit("STOP: gate 2 failed. This script does not measure what Phase A measured")
    held_out.finish_folder(folder)
    done = results["main"]["consistency"]
    print(f"[held-out] {combo}: {done['hypotheses']:,} hypotheses, {done['paraphrase_rows']:,} paraphrases, "
          f"RFR {done.get('relaxed_fooling_rate', float('nan')):.4f}, crossing layer "
          f"{results['main']['layer_distance']['crossing_layer']}, control {results['control']['crossing_layer']} "
          f"-> FINISHED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=held_out.MODELS)
    parser.add_argument("--dataset", required=True, choices=held_out.DATASETS)
    parser.add_argument("--stage", choices=("gate2", "full"), default="full")
    parser.add_argument("--smoke", metavar="NAME", help="50 hypotheses, into smoke/NAME/")
    args = parser.parse_args()
    main(args.model, args.dataset, args.stage, args.smoke)
