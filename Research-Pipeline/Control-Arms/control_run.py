"""One arm of one combination, from the selection to its predictions. Started by train_control_arm.py.

    1. the selection    has to be exactly the one of expected_selections.csv
    2. gates 1 and 1b   the loaded weights are the ones that Phase A measured
    3. the training     one epoch, in training.py
    4. the hypotheses   with predict(), on the model right after its training, as Phase B did
    5. the paraphrases  with iter_predictions_and_reps(), after the weights were saved and loaded
                        again, as Phase B did

Two places of measurement, both with the hypotheses that the Phase A model classifies
correctly, so all the arms are measured on the same ones:

    evaluation   the evaluation paraphrases of the training hypotheses, the ones of Phase A
    test_bank    the test hypotheses and their paraphrases, the ones of Held-Out-Evaluation
"""
import gc
import os
import shutil
import sys
import time
from pathlib import Path
from unittest import mock

import control_paths                                 # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import measure
import numpy as np
import pandas as pd
import selections
import torch
import training
from control_paths import SEED, arm_seed, result_dir

from common import atomic_io, data_loading, encoding, model_utils, rep_stream
from common.config_loader import combo_name, encoded_dir, load_config, paraphrase_bank_csv

EPOCHS, LR_SCALE = 1.0, 0.2                          # the values of Phase B
SMOKE_TRAIN_ROWS = 200


# ---- where the arm is measured ------------------------------------------------------

def evaluation_place(cfg):
    """The evaluation bank, and which of its rows belong to the population of Phase A."""
    export = held_out.PhaseAExport(cfg["dataset_key"])
    bank = held_out.read_bank(paraphrase_bank_csv(cfg))
    if (len(bank) != len(export("label"))
            or not np.array_equal(bank["pair_id"], export.pair_id[export("hypothesis_of_row")])):
        sys.exit("STOP: paraphrase_bank.csv is not the bank of Predictions-Export.zip")
    return bank, export("prediction", cfg["model_key"]) != -1, export.pair_id


def test_place(cfg):
    """The test bank, and which of its rows belong to the population of the held-out run of this combination."""
    combo, dataset = combo_name(cfg), cfg["dataset_key"]
    run, folder = held_out.result_dir(combo), held_out.bank_dir(dataset)
    if not held_out.is_done(run) or not held_out.is_done(folder):
        sys.exit(f"STOP: the held-out run of {combo} is not complete")
    hypotheses = pd.read_csv(run / "hypotheses.csv", keep_default_na=False)
    population = set(hypotheses.loc[hypotheses["in_population"].astype(str) == "True", "pair_id"])
    bank = held_out.read_bank(folder / "test_bank.csv")
    text = measure.load_split(cfg, "test").set_index("pair_id")["hypothesis"]
    bank["hypothesis"] = text.loc[bank["pair_id"]].astype(str).to_numpy()
    return bank, bank["pair_id"].isin(population).to_numpy(), hypotheses["pair_id"].to_numpy(dtype=str)


class Place:
    """One place of measurement, and the predictions of the arm there."""

    def __init__(self, bank, in_population, all_hypotheses, smoke):
        self.size, self.all_hypotheses = len(bank), all_hypotheses
        self.rows = np.flatnonzero(in_population)
        if smoke:
            first = bank["pair_id"].iloc[self.rows].unique()[:held_out.SMOKE_HYPOTHESES]
            self.rows = self.rows[bank["pair_id"].iloc[self.rows].isin(first).to_numpy()]
        self.table = bank.iloc[self.rows][["pair_id", "para_idx", "premise", "hypothesis", "paraphrase", "label"]]
        self.table = self.table.reset_index(drop=True)
        self.heads = self.table.drop_duplicates("pair_id")       # one row for each hypothesis, in the order of the bank

    def run_hypotheses(self, model, tokenizer, device, cfg, name):
        self.hypothesis_prediction = model_utils.predict(
            model, tokenizer, device, self.heads["premise"].tolist(), self.heads["hypothesis"].tolist(), cfg,
            desc=f"{name} hypotheses")

    def run_paraphrases(self, model, tokenizer, device, cfg, name):
        self.prediction = np.empty(len(self.table), dtype=np.int64)
        for start, end, predictions, _ in rep_stream.iter_predictions_and_reps(
                model, tokenizer, device, self.table["premise"].tolist(), self.table["paraphrase"].tolist(), cfg,
                desc=f"{name} paraphrases"):
            self.prediction[start:end] = predictions

    def metrics(self):
        """The metrics of Phase A, against what this arm answers on the hypothesis."""
        answer = pd.Series(self.hypothesis_prediction, index=self.heads["pair_id"])
        rows = self.table[["pair_id", "para_idx", "label"]].assign(
            hypothesis_prediction=answer.loc[self.table["pair_id"]].to_numpy(), prediction=self.prediction)
        return {**measure.consistency(rows),
                "hypotheses_still_correct": float((self.hypothesis_prediction == self.heads["label"].to_numpy()).mean())}

    def arrays(self):
        """Predictions for every hypothesis and every row of the bank, -1 outside the population."""
        hypothesis = np.full(len(self.all_hypotheses), -1, dtype=np.int8)
        hypothesis[pd.Index(self.all_hypotheses).get_indexer(self.heads["pair_id"])] = self.hypothesis_prediction
        paraphrase = np.full(self.size, -1, dtype=np.int8)
        paraphrase[self.rows] = self.prediction
        return {"hypothesis_prediction": hypothesis, "paraphrase_prediction": paraphrase}


# ---- the local disk ------------------------------------------------------------------

def shrink_claim(weights):
    """Give back the part of the claimed local disk that the training copy needs, and keep the rest.

    A job claims its room with one file when it starts. The weights of the arm are written
    only after the training, which takes up to two days, and by then other jobs may have
    filled the disk. So 1.5 times the size of the weights stays claimed until they are saved.
    """
    claim = Path(os.environ.get("SLURM_SCRATCH_DIR", ".")) / encoding.SSD_CLAIM
    if claim.exists():
        keep = int(1.5 * sum(file.stat().st_size for file in Path(weights).rglob("*") if file.is_file()))
        os.truncate(claim, min(keep, claim.stat().st_size))
        print(f"[control] {claim.stat().st_size / 1024 ** 3:.1f} GB of the local disk stay claimed for the weights")


def saving_after_release(cfg):
    """Trainer.save_model, which first releases the claim, so the weights go into its room."""
    save_model = training.Trainer.save_model

    def save(trainer, *args, **kwargs):
        encoding._release_ssd_claim(cfg["model_key"], cfg["dataset_key"])
        return save_model(trainer, *args, **kwargs)

    return mock.patch.object(training.Trainer, "save_model", save)


# ---- one run ----------------------------------------------------------------------------

def check_selection(selection, model_key, dataset_key):
    now, wanted = selection.table_row(), selections.expected(model_key, dataset_key)
    print(f"[gate 4]  this combination: {now} -> {'PASSED' if now == wanted else 'FAILED'}", flush=True)
    if now != wanted:
        sys.exit(f"STOP: gate 4 failed, expected {wanted}")


def measure_arm(cfg, arm, folder, smoke):
    combo, clock = combo_name(cfg), time.time()
    model_key, dataset_key = cfg["model_key"], cfg["dataset_key"]

    def stage(text):
        print(f"\n===== {(time.time() - clock) / 60:7.1f} min  {text}", flush=True)

    stage("the selection and the two places of measurement")
    weights, proof = held_out.checked_weights(cfg)
    print(f"[control] {combo}, arm {arm}, seed {cfg['seed']}. Weights verified by: {proof}", flush=True)
    selection = selections.Selection(model_key, dataset_key)
    if not smoke:
        check_selection(selection, model_key, dataset_key)
    mine = selection.added(arm, measure.load_split(cfg, "train"))
    selected = selection.selected(arm)
    print(f"[control] {'no hypothesis is' if selected is None else f'{selected:,} hypotheses are'} selected, "
          f"{len(mine):,} rows are added", flush=True)
    del selection
    places = {"evaluation": Place(*evaluation_place(cfg), smoke), "test_bank": Place(*test_place(cfg), smoke)}

    gates = {}

    def before_training(model, tokenizer, device):
        stage("gates 1 and 1b")
        _, measured = measure.opening_gates(model, tokenizer, device, cfg, measure.load_split(cfg, "test"),
                                            measure.about(cfg, proof, device), folder / "gates.json")
        gates.update(measured)
        gc.collect()
        torch.cuda.empty_cache()                     # the training gets the whole card
        stage("the training")

    # ---- the training --------------------------------------------------------------------
    shrink_claim(weights)
    runtime = encoded_dir(cfg)
    runtime.mkdir(parents=True, exist_ok=True)
    published = bool((cfg.get("nli_checkpoints") or {}).get(dataset_key))
    ctx = {"seed": cfg["seed"], "phase_a": {"checkpoint": str(weights)}, "checkpoint_is_published": published}
    load_split = data_loading.load_nli

    def short_split(cfg, split):
        rows = load_split(cfg, split)
        return rows.select(range(SMOKE_TRAIN_ROWS)) if smoke and split == "train" else rows

    with mock.patch.object(data_loading, "load_nli", short_split), saving_after_release(cfg):
        trained = training.train(ctx, cfg, mine.head(SMOKE_TRAIN_ROWS) if smoke else mine, runtime,
                                 EPOCHS, LR_SCALE, before_training)
    model, tokenizer, device = trained.pop("model"), trained.pop("tokenizer"), trained.pop("device")
    trainer, saved = trained.pop("trainer"), trained.pop("weights")
    steps, history = int(trainer.state.global_step), trainer.state.log_history

    stage("the hypotheses, on the model right after its training")
    for name, place in places.items():
        place.run_hypotheses(model, tokenizer, device, cfg, name)
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    stage("the paraphrases, on the saved weights")
    model, tokenizer, device = model_utils.load_model_and_tokenizer(cfg, checkpoint=saved)
    for name, place in places.items():
        place.run_paraphrases(model, tokenizer, device, cfg, name)

    stage("the metrics")
    result = {**{key: value for key, value in gates.items() if not key.startswith("gate_")},
              "seed": SEED, "arm": arm, "arm_seed": cfg["seed"], "epochs": EPOCHS, "lr_scale": LR_SCALE,
              "continued_from_a_published_checkpoint": published, "selected_hypotheses": selected,
              **{key: trained[key] for key in ("train_rows_original", "added_rows", "train_rows_total")},
              "optimizer_steps": steps, **trained["accuracy"],
              **{name: place.metrics() for name, place in places.items()},
              "gate_1": gates["gate_1"], "gate_1b": gates["gate_1b"],
              "training_loss": [{"step": x["step"], "loss": x["loss"]} for x in history if "loss" in x],
              "minutes": round((time.time() - clock) / 60, 1)}
    np.savez(folder / "predictions.npz", **{f"{name}_{key}": values for name, place in places.items()
                                            for key, values in place.arrays().items()})
    atomic_io.write_json(folder / "arm.json", result)
    for name in places:
        print(f"[control] {combo}, {arm}, {name}: {result[name]['hypotheses']:,} hypotheses, "
              f"RFR {result[name]['relaxed_fooling_rate']:.4f}, "
              f"still correct {result[name]['hypotheses_still_correct']:.4f}")
    print(f"[control] {combo}, {arm}: {steps:,} optimizer steps, {result['minutes']} minutes -> FINISHED")


def run(model_key, dataset_key, arm, work, smoke=None):
    cfg = load_config(model_key, dataset_key)
    if cfg["seed"] != arm_seed(arm):
        sys.exit(f"STOP: the seed is {cfg['seed']}, expected {arm_seed(arm)}")
    folder = held_out.start_folder(result_dir(combo_name(cfg), arm, smoke))
    if folder is None:
        return
    shutil.rmtree(work, ignore_errors=True)
    try:
        measure_arm(cfg, arm, folder, smoke)
    finally:
        shutil.rmtree(work, ignore_errors=True)      # the training copy and the weights of the arm
    if (folder / "work").exists():
        (folder / "work").rmdir()
    held_out.finish_folder(folder)
