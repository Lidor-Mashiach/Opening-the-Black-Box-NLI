"""Held-Out-Export-<CORPUS>.zip: the row values behind every table of this folder.

With it, the tables can be computed again on any computer, without a model and
without a GPU. summarize.py computes them from this file and from nothing else.

In the file of each corpus, L is the number of layers of the model:

    test_bank.csv, test_bank_no_label_gate.csv      the two paraphrase banks
    pair_id, label                                  every hypothesis of the test split
    <MODEL>/hypothesis_prediction                   the predicted label, for each hypothesis
    <MODEL>/hypothesis_probabilities                [hypothesis, 3], entailment, neutral, contradiction
    <MODEL>/in_population                           1 if it is classified correctly and is in the main bank
    <MODEL>/paraphrase_prediction                   for each row of test_bank.csv, in its order
    <MODEL>/paraphrase_probabilities                [row, 3]
    <MODEL>/paraphrase_distances                    [row, L], cosine distance to its own hypothesis
    <MODEL>/paraphrase_..._no_label_gate            the first two, for test_bank_no_label_gate.csv
    <MODEL>/control_pairs                           [pair, 2], positions in pair_id
    <MODEL>/control_different_label                 1 if the two predicted labels differ
    <MODEL>/control_distances                       [pair, L]
"""
import io
import os
import sys
import zipfile
from pathlib import Path

import held_out                                      # first, it sets the import paths
import numpy as np
import pandas as pd
from measure import PROBABILITIES

BANKS = {"main": ("test_bank.csv", ""), "no_label_gate": ("test_bank_no_label_gate.csv", "_no_label_gate")}
SIZE_LIMIT_MB = 95                                   # GitHub refuses a file above 100 MB


def export_path(dataset, smoke=None):
    return held_out.root(smoke) / f"Held-Out-Export-{dataset}.zip"


def write_zip(path, members):
    """Write {name: array or bytes} as one zip. The same content always gives the same file."""
    temporary = Path(path).with_suffix(f".{os.getpid()}.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, content in members.items():
                if not isinstance(content, bytes):
                    buffer = io.BytesIO()
                    np.save(buffer, content, allow_pickle=False)
                    name, content = f"{name}.npy", buffer.getvalue()
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, content)
        size = temporary.stat().st_size / 1024 ** 2
        if size > SIZE_LIMIT_MB:
            sys.exit(f"STOP: {path.name} is {size:.0f} MB, more than {SIZE_LIMIT_MB} MB")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return size


def one_model(folder, banks):
    """The arrays of one finished run, in the order of the split and of the banks."""
    hypotheses = pd.read_csv(folder / "hypotheses.csv", keep_default_na=False)
    place = pd.Index(hypotheses["pair_id"])
    arrays = {"hypothesis_prediction": hypotheses["prediction"].to_numpy(np.int8),
              "hypothesis_probabilities": hypotheses[PROBABILITIES].to_numpy(np.float32),
              "in_population": hypotheses["in_population"].to_numpy(np.int8)}
    for name, (_, suffix) in BANKS.items():
        bank, path = banks[name], folder / f"paraphrases{suffix}.csv"
        if not path.exists():                        # the run had no paraphrase in this bank
            arrays[f"paraphrase_prediction{suffix}"] = np.empty(0, np.int8)
            arrays[f"paraphrase_probabilities{suffix}"] = np.empty((0, 3), np.float32)
            continue
        rows = pd.read_csv(path, keep_default_na=False)
        order = pd.MultiIndex.from_frame(rows[["pair_id", "para_idx"]]).get_indexer(
            pd.MultiIndex.from_frame(bank[["pair_id", "para_idx"]]))
        if len(rows) != len(bank) or (order < 0).any():
            sys.exit(f"STOP: {folder.name}/{path.name} does not hold the rows of the bank")
        arrays[f"paraphrase_prediction{suffix}"] = rows["prediction"].to_numpy(np.int8)[order]
        arrays[f"paraphrase_probabilities{suffix}"] = rows[PROBABILITIES].to_numpy(np.float32)[order]
        if name == "main":
            arrays["paraphrase_distances"] = np.load(folder / "paraphrase_distances.npy")[order]
    pairs = pd.read_csv(folder / "control_pairs.csv", keep_default_na=False)
    arrays["control_pairs"] = np.stack([place.get_indexer(pairs["pair_id_1"]),
                                        place.get_indexer(pairs["pair_id_2"])], axis=1).astype(np.int32)
    arrays["control_different_label"] = pairs["different_label"].to_numpy(np.int8)
    arrays["control_distances"] = np.load(folder / "control_distances.npy")
    return hypotheses[["pair_id", "label"]], arrays


def build(dataset, smoke=None):
    """Collect the finished runs of one corpus. Returns the size in MB, or None when there is nothing."""
    folders = {model: held_out.result_dir(f"{model}__{dataset}", smoke) for model in held_out.MODELS}
    folders = {model: folder for model, folder in folders.items() if held_out.is_done(folder)}
    bank_folder = held_out.bank_dir(dataset, smoke)
    if not folders or not held_out.is_done(bank_folder):
        return None
    banks = {name: held_out.read_bank(bank_folder / file) for name, (file, _) in BANKS.items()}
    members, first = {file: (bank_folder / file).read_bytes() for file, _ in BANKS.values()}, None
    for model, folder in folders.items():
        hypotheses, arrays = one_model(folder, banks)
        if first is None:
            first = hypotheses
            members["pair_id"] = np.array([x.encode("utf-8") for x in hypotheses["pair_id"]])
            members["label"] = hypotheses["label"].to_numpy(np.int8)
        elif not first.equals(hypotheses):
            sys.exit(f"STOP: {folder.name} was measured on other hypotheses than the first model of {dataset}")
        members.update({f"{model}/{name}": array for name, array in arrays.items()})
    return write_zip(export_path(dataset, smoke), members)


class HeldOutExport:
    """Read the export of one corpus."""

    def __init__(self, dataset, smoke=None):
        self.path = export_path(dataset, smoke)
        with zipfile.ZipFile(self.path) as archive:
            self.names = set(archive.namelist())
            self.banks = {name: pd.read_csv(io.BytesIO(archive.read(file)), keep_default_na=False)
                          for name, (file, _) in BANKS.items()}
        self.models = [m for m in held_out.MODELS if f"{m}/hypothesis_prediction.npy" in self.names]
        self.pair_id = np.array([x.decode("utf-8") for x in self("pair_id")])
        self.label = self("label")
        self.place = pd.Index(self.pair_id)

    def __call__(self, name, model=None):
        member = f"{model}/{name}.npy" if model else f"{name}.npy"
        with zipfile.ZipFile(self.path) as archive:
            return np.load(io.BytesIO(archive.read(member)), allow_pickle=False)

    def paraphrases(self, model, bank="main"):
        """The paraphrases of the population of this model, and which rows of the bank they are.

        In the bank without the gold label gate there is no population of its own, so
        its rows are those whose hypothesis the model classifies correctly.
        """
        table, suffix = self.banks[bank], BANKS[bank][1]
        hypothesis = self.place.get_indexer(table["pair_id"])
        prediction = self("hypothesis_prediction", model)
        keep = self("in_population", model) == 1 if bank == "main" else prediction == self.label
        rows = np.flatnonzero(keep[hypothesis])
        return pd.DataFrame({
            "pair_id": table["pair_id"].to_numpy()[rows], "para_idx": table["para_idx"].to_numpy()[rows],
            "label": self.label[hypothesis[rows]], "hypothesis_prediction": prediction[hypothesis[rows]],
            "prediction": self(f"paraphrase_prediction{suffix}", model)[rows],
            "hypothesis": hypothesis[rows]}), rows
