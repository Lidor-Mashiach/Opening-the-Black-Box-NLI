"""Signal-Comparison-Export-<CORPUS>.zip: the values of every hypothesis behind the tables of this folder.

With it, and with the two exports of the flips (Flip-Analysis/Predictions-Export.zip
for training, Held-Out-Evaluation/Held-Out-Export-<CORPUS>.zip for test),
summarize.py computes every table again without a model and without a GPU.

    train_pair_id                every hypothesis of the evaluation bank, in the order of Predictions-Export.zip
    test_pair_id, test_label     every hypothesis of the test split

    <MODEL>/train/position       which hypotheses of train_pair_id were measured: the population of Phase A
    <MODEL>/<GROUP>/...          one value for each measured hypothesis, GROUP is train or test:
        label (train), prediction          the gold and the predicted label. 0, 1, 2 are entailment, neutral, contradiction
        confidence, margin                 float32
        probabilities (test)               [hypothesis, 3] float32. For train they stay in the folder of the run,
                                           because the file of SNLI would be too large for git
        credibility_count                  neighbors with the predicted label, over all layers.
                                           Credibility = count / (75 x layers)
        lower_third_count, middle_third_count, upper_third_count, last_layer_count
        label_counts                       [hypothesis, 3], neighbors with each label over all layers
        label_counts_last_layer            [hypothesis, 3], the same at the last layer
    <MODEL>/train/agreement_table          [layer, agreement 0 to 75, without a flip or with one], how many hypotheses
    <MODEL>/train/probe_is_gold            [layer], in how many hypotheses the most common neighbor label is the gold label
    <MODEL>/test/agreement                 [hypothesis, layer], how many of the 75 neighbors have the predicted label
    <MODEL>/test/probe                     [hypothesis, layer], the most common label among the neighbors
    <MODEL>/gates.json                     what every gate measured
    <MODEL>/example_neighbors.csv          the neighbors of the examples of this corpus
"""
import io
import json
import sys
import zipfile

import signal_paths                                  # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import numpy as np
import pandas as pd
from held_out_export import write_zip
from signal_paths import export_path, result_dir


def build(dataset, smoke=None):
    """Collect the finished runs of one corpus. Returns the size in MB, or None when there is none."""
    members = {}
    for model in held_out.MODELS:
        folder = result_dir(f"{model}__{dataset}", smoke)
        if not held_out.is_done(folder):
            continue
        with np.load(folder / "test.npz") as test:
            if "test_pair_id" not in members:
                members["train_pair_id"] = held_out.PhaseAExport(dataset)("pair_id")
                members["test_pair_id"] = np.char.encode(test["pair_id"], "utf-8")
                members["test_label"] = test["label"]
            elif not np.array_equal(members["test_pair_id"], np.char.encode(test["pair_id"], "utf-8")):
                sys.exit(f"STOP: {folder.name} was measured on other test hypotheses than the first model of {dataset}")
            members.update({f"{model}/test/{name}": test[name] for name in test.files
                            if name not in ("pair_id", "label")})
        with np.load(folder / "train.npz") as train:
            members.update({f"{model}/train/{name}": train[name] for name in train.files if name != "probabilities"})
        for name in ("gates.json", "example_neighbors.csv"):
            members[f"{model}/{name}"] = (folder / name).read_bytes()
    return write_zip(export_path(dataset, smoke), members) if members else None


class SignalsExport:
    """Read the export of one corpus."""

    def __init__(self, dataset, smoke=None):
        self.path = export_path(dataset, smoke)
        with zipfile.ZipFile(self.path) as archive:
            names = set(archive.namelist())
        self.models = [m for m in held_out.MODELS if f"{m}/gates.json" in names]
        self.pair_id = {group: np.array([x.decode("utf-8") for x in self._array(f"{group}_pair_id")])
                        for group in ("train", "test")}
        self.test_label = self._array("test_label")

    def _read(self, member):
        with zipfile.ZipFile(self.path) as archive:
            return archive.read(member)

    def _array(self, member):
        return np.load(io.BytesIO(self._read(f"{member}.npy")), allow_pickle=False)

    def __call__(self, model, group, name):
        return self._array(f"{model}/{group}/{name}")

    def gates(self, model):
        return json.loads(self._read(f"{model}/gates.json"))

    def examples(self, model):
        return pd.read_csv(io.BytesIO(self._read(f"{model}/example_neighbors.csv")), keep_default_na=False)
