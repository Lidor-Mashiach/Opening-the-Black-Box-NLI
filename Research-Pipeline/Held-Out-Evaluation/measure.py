"""What every job on the last seed does with a loaded model, in one place.

    LogitRecorder           class probabilities from the same pass as a prediction
    classify_hypotheses     one row for each hypothesis of a split, with predict()
    gate_1, gate_1b         the loaded model is the one that Phase A measured
    opening_gates           both of them, at the start of every job
    consistency             RFR, SFR, PC and PA on a table of predictions
    layer_distance          the layer profile and the crossing layer

The predictions, the representations and the metrics come from the functions of
the project. Nothing here defines a metric again.
"""
import sys

import held_out                                      # first, it sets the import paths
import numpy as np
import pandas as pd
import torch
import transformers

from common import atomic_io, data_loading, model_utils, rep_stream
from common.config_loader import combo_name, paraphrase_bank_csv
from eval_metrics import (distance_threshold_per_layer, first_crossing_layer,
                          layer_region, mean_distance_profile)

consistency_script = held_out.load_script(
    held_out.PHASE_A / "Step-4_Consistency-and-Diagnosis" / "compute_consistency_metrics.py")

LABELS = ["entailment", "neutral", "contradiction"]
PROBABILITIES = [f"p_{name}" for name in LABELS]
RATE_TOLERANCE = 0.002
GATE_1B_ROWS = 20_000
GATE_1B_SHARE = 0.995
GATE_1B_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def about(cfg, proof, device):
    """What a result file says about the run that wrote it."""
    return {"model": cfg["model_key"], "dataset": cfg["dataset_key"], "seed": held_out.LAST_SEED,
            "weights_verified_by": proof,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__}


def load_split(cfg, name):
    """One split of the corpus as a table, with the pair_id of every row."""
    return data_loading.add_pair_ids(data_loading.load_nli(cfg, name), cfg, name).to_pandas()


# ---- probabilities -----------------------------------------------------------

class LogitRecorder:
    """Keeps the logits of every forward pass inside a `with` block.

    The project functions return only the predicted class. A forward hook reads
    the logits of the same pass, so nothing runs twice and no function changes.

    recompute=True is for models whose weights are bf16, the decoders. Their
    logits have about three digits, so many hypotheses would get exactly the same
    confidence. The input of the last layer, `score`, is taken from the same pass
    and this one layer is calculated again in float32. It serves the
    probabilities only. The prediction stays the one of the project function.
    """

    def __init__(self, model, recompute=False):
        self.model = model
        self.score = getattr(model, "score", None)
        self.recompute = bool(recompute and self.score is not None and self.score.weight.dtype != torch.float32)

    def __enter__(self):
        self.logits, self.precise = [], []
        self.hooks = [self.model.register_forward_hook(self._after_model, with_kwargs=True)]
        if self.recompute:
            self.hooks.append(self.score.register_forward_pre_hook(self._before_score))
        return self

    def __exit__(self, *error):
        for hook in self.hooks:
            hook.remove()

    def _before_score(self, module, inputs):
        self.hidden = inputs[0].detach()

    @torch.no_grad()
    def _after_model(self, module, inputs, kwargs, output):
        self.logits.append(output.logits.detach().float().cpu())
        if self.recompute:
            ids = kwargs["input_ids"]                # the last token that is not padding, as the model does
            places = torch.arange(ids.shape[1], device=ids.device)
            last = (places * (ids != module.config.pad_token_id)).argmax(dim=1)
            hidden = self.hidden[torch.arange(len(ids), device=ids.device), last].float()
            bias = None if self.score.bias is None else self.score.bias.float()
            with torch.autocast(device_type=ids.device.type, enabled=False):
                self.precise.append(torch.nn.functional.linear(hidden, self.score.weight.float(), bias).cpu())
            self.hidden = None

    def _ordered(self, batches):
        """Logits in the label order of the datasets."""
        logits = torch.cat(batches).numpy()
        remap = model_utils.prediction_remap(self.model)
        order = np.arange(len(LABELS)) if remap is None else np.asarray(remap)
        ordered = np.empty_like(logits)
        ordered[:, order] = logits                   # column i of the checkpoint is class order[i]
        return ordered

    def probabilities(self, predictions, rows=None):
        """float32 class probabilities, after checking that they belong to these predictions.

        rows   only these places in the pass, with one prediction for each of them
        """
        rows = slice(None) if rows is None else rows
        ordered = self._ordered(self.logits)[rows]
        # Two classes can have exactly the same logit in bf16, and then either one is a valid
        # prediction, so the test is that the predicted class has the highest logit.
        if (ordered[np.arange(len(ordered)), predictions] < ordered.max(axis=1)).any():
            sys.exit("STOP: the recorded logits do not agree with the predictions")
        if self.recompute:
            precise = self._ordered(self.precise)[rows]
            if np.abs(precise - ordered).mean() > 0.02 * max(1.0, np.abs(ordered).mean()):
                sys.exit("STOP: the last layer in float32 does not give the logits of the model")
            ordered = precise
        return torch.softmax(torch.from_numpy(ordered).double(), dim=1).float().numpy()


def classify_hypotheses(model, tokenizer, device, split, cfg, desc="hypotheses"):
    """One row for each hypothesis of the split, with predict(), as Phase A filters.

    predict() decides the label. The class with the largest probability can be
    another one in rare cases, because of the lower precision of bf16.
    """
    with LogitRecorder(model, recompute=True) as recorder:
        predictions = model_utils.predict(model, tokenizer, device, split["premise"],
                                          split["hypothesis"], cfg, desc=desc)
    table = pd.DataFrame({"pair_id": split["pair_id"], "label": split["label"], "prediction": predictions})
    table[PROBABILITIES] = recorder.probabilities(predictions)
    table["correct"] = table["prediction"] == table["label"]
    return table


def precision_report(hypotheses):
    """How the probabilities relate to predict(), and how finely they separate the hypotheses."""
    probabilities = hypotheses[PROBABILITIES].to_numpy(dtype=np.float32)
    return {"hypotheses": len(hypotheses),
            "largest_probability_is_another_label":
                int((probabilities.argmax(axis=1) != hypotheses["prediction"].to_numpy()).sum()),
            "distinct_confidence_values": int(len(np.unique(probabilities.max(axis=1))))}


# ---- the gates ----------------------------------------------------------------

def gate_1(cfg, hypotheses):
    """Accuracy on the full test split against the one that Phase A recorded."""
    combo = combo_name(cfg)
    accuracy, expected = float(hypotheses["correct"].mean()), held_out.recorded(combo)["test_accuracy"]
    passed = abs(accuracy - expected) <= RATE_TOLERANCE
    print(f"[gate 1]  {combo}: test accuracy {accuracy:.5f}, recorded {expected:.5f}, "
          f"allowed difference {RATE_TOLERANCE} -> {'PASSED' if passed else 'FAILED'}", flush=True)
    return {"test_accuracy": accuracy, "recorded_test_accuracy": expected,
            "test_hypotheses": len(hypotheses), "passed": passed}


def phase_a_batches(export, model_key, batch_size):
    """Rows of the evaluation bank, in the batches in which Phase A ran them.

    20,000 rows drawn with a fixed seed, as whole batches. The same rows in a
    batch means the same padding, so a prediction near the border between two
    labels cannot change only because of its neighbors in the batch.
    """
    rows = np.flatnonzero(export("prediction", model_key) != -1)
    full = len(rows) // batch_size
    wanted = -(-GATE_1B_ROWS // batch_size)
    if full <= wanted:
        return rows
    chosen = np.sort(np.random.default_rng(GATE_1B_SEED).choice(full, size=wanted, replace=False))
    return np.concatenate([rows[i * batch_size:(i + 1) * batch_size] for i in chosen])


def gate_1b(model, tokenizer, device, cfg):
    """The predictions of Phase A on 20,000 evaluation paraphrases, one by one."""
    combo, model_key = combo_name(cfg), cfg["model_key"]
    export = held_out.PhaseAExport(cfg["dataset_key"])
    bank = pd.read_csv(paraphrase_bank_csv(cfg), keep_default_na=False,
                       usecols=["pair_id", "premise", "paraphrase", "para_idx"])
    if (len(bank) != len(export("label")) or not np.array_equal(bank["para_idx"], export("para_idx"))
            or not np.array_equal(bank["pair_id"].astype(str), export.pair_id[export("hypothesis_of_row")])):
        sys.exit(f"STOP: paraphrase_bank.csv of {cfg['dataset_key']} is not the bank of Predictions-Export.zip")
    rows = phase_a_batches(export, model_key, cfg["encoding"]["batch_size"])
    sample = bank.iloc[rows]
    now = np.empty(len(rows), dtype=np.int64)
    for start, end, predictions, _ in rep_stream.iter_predictions_and_reps(
            model, tokenizer, device, sample["premise"].astype(str).tolist(),
            sample["paraphrase"].astype(str).tolist(), cfg, desc="gate 1b"):
        now[start:end] = predictions
    same = now == export("prediction", model_key)[rows]
    passed = bool(same.mean() >= GATE_1B_SHARE)
    print(f"[gate 1b] {combo}: {int(same.sum()):,} of {len(rows):,} predictions of Phase A are identical, "
          f"{same.mean():.5%}, needed {GATE_1B_SHARE:.1%} -> {'PASSED' if passed else 'FAILED'}", flush=True)
    return {"rows": len(rows), "identical": int(same.sum()), "identical_share": float(same.mean()),
            "needed_share": GATE_1B_SHARE, "passed": passed}


def opening_gates(model, tokenizer, device, cfg, test, about_run, path):
    """Gates 1 and 1b. What they measured is written to `path`, and the job stops if one fails.

    Returns the classified test hypotheses, and the content of the file.
    """
    hypotheses = classify_hypotheses(model, tokenizer, device, test.to_dict("list"), cfg)
    gates = {**about_run, "gate_1": gate_1(cfg, hypotheses)}
    atomic_io.write_json(path, gates)
    if not gates["gate_1"]["passed"]:
        sys.exit("STOP: gate 1 failed. The weights, the tokenizer or the label order are not right")
    gates["gate_1b"] = gate_1b(model, tokenizer, device, cfg)
    atomic_io.write_json(path, gates)
    if not gates["gate_1b"]["passed"]:
        sys.exit("STOP: gate 1b failed. These are not the weights that Phase A measured")
    return hypotheses, gates


# ---- the metrics ----------------------------------------------------------------

def rfr_interval(rfr, hypotheses):
    """95% bootstrap interval of the fooling rate, over the hypotheses.

    A hypothesis is either fooled or not. Drawing n of them with replacement and
    counting the fooled ones is a binomial draw, so this is the bootstrap itself
    and not an approximation of it.
    """
    draws = np.random.default_rng(BOOTSTRAP_SEED).binomial(hypotheses, rfr, BOOTSTRAP_RESAMPLES) / hypotheses
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def consistency(rows):
    """The consistency metrics of Phase A.

    rows   one row for each paraphrase of the population: pair_id, para_idx, label,
           hypothesis_prediction, prediction
    """
    if rows.empty:
        return {"hypotheses": 0, "paraphrase_rows": 0}
    table = rows.rename(columns={"hypothesis_prediction": "hypothesis_pred", "prediction": "paraphrase_pred"})
    metrics = consistency_script.metrics_from_predictions(
        table[["pair_id", "para_idx", "hypothesis_pred", "paraphrase_pred"]],
        table[["pair_id", "para_idx", "label"]])
    if metrics["paraphrase_rows"] != len(rows):
        sys.exit("STOP: the bank holds a repeated (pair_id, para_idx)")
    metrics["paraphrases_per_hypothesis"] = metrics["paraphrase_rows"] / metrics["hypotheses"]
    metrics["relaxed_fooling_rate_ci95"] = rfr_interval(metrics["relaxed_fooling_rate"], metrics["hypotheses"])

    full = table[table.groupby("pair_id")["para_idx"].transform("size") == 5]
    metrics["hypotheses_with_five"] = int(full["pair_id"].nunique())
    metrics["relaxed_fooling_rate_with_five"] = None if full.empty else float(
        consistency_script.relaxed_fooling_rate(full["pair_id"], full["hypothesis_pred"], full["paraphrase_pred"]))
    return metrics


def crossing(far, near):
    """The crossing layer of one group of pairs against another, as in Step 3 of Phase A.

    far, near   [pair, layer] cosine distances. The threshold is the mean plus one
                standard deviation of `near`, and the crossing layer is the first
                one where the mean of `far` is above it.
    Returns the summary, and the mean of far, the mean of near and the threshold at every layer.
    """
    far, near = np.asarray(far, dtype=np.float32), np.asarray(near, dtype=np.float32)
    n_layers = near.shape[1]
    if not len(far) or not len(near):
        return {"n_layers": n_layers, "crossing_layer": None, "region": None}, None
    far_mean, near_mean = mean_distance_profile(far), mean_distance_profile(near)
    threshold = distance_threshold_per_layer(near)
    layer = first_crossing_layer(far_mean, threshold)
    return ({"n_layers": n_layers, "crossing_layer": layer, "region": layer_region(layer, n_layers)},
            (far_mean, near_mean, threshold))


def layer_distance(flipped, distances):
    """The layer profile and the crossing layer of the paraphrases of the population."""
    flipped = np.asarray(flipped, dtype=bool)
    summary, profile = crossing(distances[flipped], distances[~flipped])
    summary.update(n_consistent=int((~flipped).sum()), n_inconsistent=int(flipped.sum()))
    if profile is not None:
        profile = pd.DataFrame({
            "layer": np.arange(1, summary["n_layers"] + 1),
            "mean_distance_consistent": profile[1],
            "mean_distance_inconsistent": profile[0],
            "threshold_consistent_mean_plus_std": profile[2]})
    return summary, profile
