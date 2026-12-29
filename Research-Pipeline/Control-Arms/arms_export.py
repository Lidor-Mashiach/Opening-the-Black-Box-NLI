"""Control-Arms-Export-<CORPUS>.zip: the predictions of every arm, which every table of this folder is computed from.

    <MODEL>/<ARM>/evaluation_hypothesis_prediction    for each hypothesis of Predictions-Export.zip, in its order
    <MODEL>/<ARM>/evaluation_paraphrase_prediction    for each row of paraphrase_bank.csv, in its order
    <MODEL>/<ARM>/test_bank_hypothesis_prediction     for each hypothesis of Held-Out-Export-<CORPUS>.zip, in its order
    <MODEL>/<ARM>/test_bank_paraphrase_prediction     for each row of its test_bank.csv, in its order
    <MODEL>/<ARM>/arm.json                            the seed, the rows, the steps, the gates and the metrics of the run

int8. 0, 1, 2 are entailment, neutral, contradiction. -1 means that the
hypothesis is not in the population, so the arm was not measured on it.
"""
import io
import json
import zipfile

import control_paths                                 # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import numpy as np
from control_paths import ARMS, export_path, result_dir
from held_out_export import write_zip


def build(dataset, smoke=None):
    """Collect the finished arms of one corpus. Returns the size in MB, or None when there is none."""
    members = {}
    for model in held_out.MODELS:
        for arm in ARMS:
            folder = result_dir(f"{model}__{dataset}", arm, smoke)
            if held_out.is_done(folder):
                with np.load(folder / "predictions.npz") as arrays:
                    members.update({f"{model}/{arm}/{name}": arrays[name] for name in arrays.files})
                members[f"{model}/{arm}/arm.json"] = (folder / "arm.json").read_bytes()
    return write_zip(export_path(dataset, smoke), members) if members else None


class ArmsExport:
    """Read the export of one corpus."""

    def __init__(self, dataset, smoke=None):
        self.path = export_path(dataset, smoke)
        with zipfile.ZipFile(self.path) as archive:
            self.names = set(archive.namelist())

    def arms(self, model):
        return [arm for arm in ARMS if f"{model}/{arm}/arm.json" in self.names]

    def __call__(self, model, arm, name):
        with zipfile.ZipFile(self.path) as archive:
            return np.load(io.BytesIO(archive.read(f"{model}/{arm}/{name}.npy")), allow_pickle=False)

    def run(self, model, arm):
        with zipfile.ZipFile(self.path) as archive:
            return json.loads(archive.read(f"{model}/{arm}/arm.json"))
