"""One small file with every prediction of Phase A on the evaluation paraphrases.

paraphrase_predictions.csv and credibility.csv have millions of rows and are
not in git. This keeps what the flip analysis needs from them, for all seven
models, in one file that is small enough to be:

    Predictions-Export.zip

It only reads the results of Phase A. It needs one CPU core, about 2 GB of
memory and a few minutes, and no GPU.

Run:  python Research-Pipeline/Flip-Analysis/export_predictions.py

What is inside, for each corpus (no sentences, only IDs and numbers):
    each paraphrase    the label that each model predicted, and whether its
                       drop in Credibility was anomalous
    each hypothesis    its Credibility in each model, and whether it is in the
                       80% on which the diagnosis reports

Before it writes anything, every model is compared with the record of seed
2134331396. If one value does not match, it stops and writes nothing.
"""

import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    sys.exit("numpy and pandas are missing. Activate the environment of the project first.")

SEED = 2134331396
MODELS = ("BERT-base", "RoBERTa-large", "DeBERTa-large", "DeBERTa-xlarge", "ModernBERT-large",
          "Qwen3-8B-Base", "Mistral-7B-v0.3")
CORPORA = {"SNLI": "SNLI-Stanford_NLI", "MNLI": "MNLI-MultiGenre_NLI", "ANLI": "ANLI-Adversarial_NLI"}
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
OUTPUT = HERE / "Predictions-Export.zip"
PHASE_A = REPO_ROOT / "Research-Pipeline" / "PhaseA"
MISSING = -1                # the model was not evaluated on this hypothesis
NO_CREDIBILITY = 65535      # the same, for Credibility


def paths(model, corpus):
    combo = f"{model}__{corpus}"
    return (PHASE_A / "Step-2_Paraphrase-Inference" / "results" / combo / "paraphrase_predictions.csv",
            PHASE_A / "Step-3_DkNN-and-Layer-Distance" / "results" / combo / "credibility.csv",
            PHASE_A / "results" / "records" / combo / f"seed_{SEED}.json")


def bank_path(folder):
    return REPO_ROOT / "Datasets" / folder / "paraphrases" / "paraphrase_bank.csv"


class Bank:
    """The rows of one evaluation bank, and where each (pair_id, para_idx) is."""

    def __init__(self, folder):
        table = pd.read_csv(bank_path(folder), usecols=["pair_id", "para_idx", "label"], keep_default_na=False)
        self.hypothesis_of_row, ids = pd.factorize(table["pair_id"])
        self.ids = pd.Index(ids)
        self.para_idx = table["para_idx"].to_numpy(dtype=np.int64)
        self.label = table["label"].to_numpy(dtype=np.int8)
        self.rows = len(table)
        self.width = int(self.para_idx.max()) + 1
        keys = self.hypothesis_of_row * self.width + self.para_idx
        if len(np.unique(keys)) != self.rows:
            sys.exit(f"{bank_path(folder)} has a repeated paraphrase. Stopped.")
        self.position = np.full(len(self.ids) * self.width, -1, dtype=np.int64)
        self.position[keys] = np.arange(self.rows)

    def locate(self, table, path):
        """The bank row of every row of a result table."""
        hypothesis = self.ids.get_indexer(table["pair_id"])
        para_idx = table["para_idx"].to_numpy(dtype=np.int64)
        if (hypothesis < 0).any() or para_idx.min() < 0 or para_idx.max() >= self.width:
            sys.exit(f"{path}\nhas a paraphrase that is not in the bank. Stopped.")
        rows = self.position[hypothesis * self.width + para_idx]
        if (rows < 0).any() or len(np.unique(rows)) != len(rows):
            sys.exit(f"{path}\ndoes not fit the rows of the bank. Stopped.")
        return rows


def read_model(model, corpus, bank):
    """Predictions, anomalous drops, Credibility and the 80% mark of one model, all checked."""
    prediction_path, credibility_path, record_path = paths(model, corpus)
    record = json.loads(record_path.read_text())
    report, summary = record["report"], record["credibility"]
    failed = []

    def check(name, value, expected, tolerance=0.0):
        if not abs(float(value) - float(expected)) <= tolerance:
            failed.append(f"{name}: found {value}, the record says {expected}")

    # 1. The predictions
    table = pd.read_csv(prediction_path, usecols=["pair_id", "para_idx", "hypothesis_pred", "paraphrase_pred"],
                        keep_default_na=False)
    rows = bank.locate(table, prediction_path)
    hypothesis_pred = table["hypothesis_pred"].to_numpy(dtype=np.int8)
    paraphrase_pred = table["paraphrase_pred"].to_numpy(dtype=np.int8)
    flip = hypothesis_pred != paraphrase_pred
    hypothesis = bank.hypothesis_of_row[rows]
    evaluated = len(np.unique(hypothesis))
    rfr = len(np.unique(hypothesis[flip])) / evaluated
    check("paraphrases", len(table), report["paraphrase_rows"])
    check("hypotheses", evaluated, report["hypotheses"])
    check("RFR", rfr, report["relaxed_fooling_rate"], 1e-9)
    check("hypotheses that the model gets wrong", (hypothesis_pred != bank.label[rows]).sum(), 0)
    check("predictions other than 0, 1 and 2", (~np.isin(paraphrase_pred, (0, 1, 2))).sum(), 0)

    predictions = np.full(bank.rows, MISSING, dtype=np.int8)
    predictions[rows] = paraphrase_pred
    flip_by_row = np.zeros(bank.rows, dtype=bool)
    flip_by_row[rows] = flip

    # 2. Credibility
    table = pd.read_csv(credibility_path, keep_default_na=False,
                        usecols=["pair_id", "para_idx", "split", "cred_hypothesis", "drop",
                                 "anomalous_drop", "inconsistent"])
    rows_2 = bank.locate(table, credibility_path)
    credibility = table["cred_hypothesis"].to_numpy(dtype=np.float64)
    drop = table["drop"].to_numpy(dtype=np.float64)
    anomalous_drop = table["anomalous_drop"].to_numpy(dtype=np.int8)
    inconsistent = table["inconsistent"].to_numpy(dtype=np.int8) == 1
    reported = (table["split"] == "test").to_numpy()
    hypothesis = bank.hypothesis_of_row[rows_2]
    same_rows = len(rows) == len(rows_2) and np.array_equal(np.sort(rows), np.sort(rows_2))
    check("rows that differ between the two files", 0 if same_rows else 1, 0)
    check("flips that differ between the two files", (flip_by_row[rows_2] != inconsistent).sum(), 0)
    check("anomalous drops", anomalous_drop.sum(), summary["n_anomalous_rows"])

    # Credibility is a count of neighbors divided by K times the number of layers. The count is exact.
    votes = report["chosen_k"] * record["layer_distance"]["n_layers"]
    count = np.rint(credibility * votes)
    check("Credibility values that are not a count of neighbors", (np.abs(credibility * votes - count) > 0.01).sum(), 0)
    counts = np.full(len(bank.ids), NO_CREDIBILITY, dtype=np.uint16)
    counts[hypothesis] = count
    check("hypotheses with two Credibility values", (counts[hypothesis] != count).sum(), 0)
    in_report = np.full(len(bank.ids), MISSING, dtype=np.int8)
    in_report[hypothesis] = reported
    check("hypotheses on both sides of the 80%", (in_report[hypothesis] != reported).sum(), 0)

    # 3. The two results of the diagnosis, on the 80% as reported and on all the hypotheses
    def flip_ratio(chosen):
        first = np.unique(hypothesis[chosen], return_index=True)[1]
        per_hypothesis = pd.Series(credibility[chosen][first])
        low = credibility[chosen] < per_hypothesis.mean() - per_hypothesis.std()
        return inconsistent[chosen][low].mean() / inconsistent[chosen][~low].mean()

    everything = np.ones(len(table), dtype=bool)
    ratio, ratio_all = flip_ratio(reported), flip_ratio(everything)
    link = np.corrcoef(drop[reported], inconsistent[reported])[0, 1]
    link_all = np.corrcoef(drop, inconsistent)[0, 1]
    check("flip ratio", ratio, report["low_over_high_ratio"], 1e-3)
    check("correlation", link, report["corr_drop_vs_inconsistency_test"], 1e-5)

    anomalous = np.full(bank.rows, MISSING, dtype=np.int8)
    anomalous[rows_2] = anomalous_drop

    print(f"  {model:<17} {len(rows):>9,} paraphrases  RFR {rfr:.4f}  flip ratio {ratio:.2f}  "
          f"{'DOES NOT MATCH THE RECORD' if failed else 'OK'}", flush=True)
    if failed:
        sys.exit(f"\n{model} on {corpus} is not the output of seed {SEED}:\n  " + "\n  ".join(failed)
                 + "\nStopped. Nothing was written.")
    return predictions, anomalous, counts, in_report, {
        "corpus": corpus, "model": model, "paraphrases": len(rows), "hypotheses": evaluated, "votes": votes,
        "rfr": rfr, "flip_ratio_80": ratio, "flip_ratio_100": ratio_all,
        "correlation_80": link, "correlation_100": link_all}


def main():
    started = time.time()
    needed = [bank_path(folder) for folder in CORPORA.values()]
    needed += [path for corpus in CORPORA for model in MODELS for path in paths(model, corpus)]
    absent = [str(path) for path in needed if not path.is_file()]
    if absent:
        sys.exit("These files were not found. Nothing was written:\n" + "\n".join(absent))

    temporary, summary = OUTPUT.with_suffix(".tmp"), []
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for corpus, folder in CORPORA.items():
                print(corpus, flush=True)
                bank = Bank(folder)
                results = [read_model(model, corpus, bank) for model in MODELS]
                arrays = {
                    "pair_id": np.array([str(name).encode("utf-8") for name in bank.ids]),
                    "hypothesis_of_row": bank.hypothesis_of_row.astype(np.int32),
                    "para_idx": bank.para_idx.astype(np.int8),
                    "label": bank.label,
                }
                for number, model in enumerate(MODELS):
                    predictions, anomalous, counts, in_report, line = results[number]
                    arrays[f"prediction__{model}"] = predictions
                    arrays[f"anomalous__{model}"] = anomalous
                    arrays[f"credibility_count__{model}"] = counts
                    arrays[f"in_report__{model}"] = in_report
                    summary.append(line)
                for name, array in arrays.items():
                    buffer = io.BytesIO()
                    np.save(buffer, array, allow_pickle=False)
                    archive.writestr(f"{corpus}/{name}.npy", buffer.getvalue())
            archive.writestr("summary.csv", pd.DataFrame(summary).to_csv(index=False))
        with zipfile.ZipFile(temporary) as archive:
            broken = archive.testzip()
        if broken:
            sys.exit(f"The new file is damaged at {broken}. Stopped.")
        os.replace(temporary, OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"\nDone in {(time.time() - started) / 60:.1f} minutes. All {len(summary)} combinations match the records."
          f"\n{OUTPUT}\n{OUTPUT.stat().st_size / 1024 ** 2:,.0f} MB")


if __name__ == "__main__":
    main()
