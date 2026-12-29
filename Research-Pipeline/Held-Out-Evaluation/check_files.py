"""Check every file that the analyses on the last seed need, before anything runs.

    weights     the 21 fine-tuned models, and that the 19 trained ones are of this seed
    banks       the three evaluation banks, row by row against Predictions-Export.zip,
                and the number of rows of the three augmentation banks
    splits      train, validation and test of the three corpora, with their sizes
    models      the paraphrase generator and its verifier
    results     what Phase A and Phase B recorded on this seed

No job downloads anything. If something is missing or is not the right file, this
one stops with its name. It reads the whole weights of the models that have no
model_card.json, so it can take many minutes.

Run:  python check_files.py
      python check_files.py --fetch-paraphrase-models    only downloads the generator and the verifier,
                                                         from Hugging Face into Models/raw/
"""
import argparse
import sys

import held_out                                      # first, it sets the import paths
import numpy as np
import pandas as pd

from common import atomic_io, data_loading
from common.config_loader import dataset_dir, load_config, paraphrase_bank_csv

FOLDER = "files"
RAW_MODELS = held_out.REPO_ROOT / "Models" / "raw"
TEST_SIZES = {"SNLI": 9_824, "MNLI": 9_832, "ANLI": 3_200}


def check_weights(model, dataset):
    cfg = load_config(model, dataset)
    folder, proof = held_out.checked_weights(cfg)
    names = {path.name for path in folder.iterdir()}
    if not any(name.endswith((".safetensors", ".bin")) for name in names):
        sys.exit("there are no weights in the folder")
    if not names & {"tokenizer.json", "vocab.txt", "vocab.json"}:
        sys.exit("there is no tokenizer in the folder")
    return proof


def check_bank(dataset):
    """The evaluation bank must be the one that Phase A was measured on."""
    export = held_out.PhaseAExport(dataset)
    bank = pd.read_csv(paraphrase_bank_csv(load_config(dataset_key=dataset)), keep_default_na=False,
                       usecols=["pair_id", "para_idx", "label"])
    same = (len(bank) == len(export("label")) and np.array_equal(bank["label"], export("label"))
            and np.array_equal(bank["para_idx"], export("para_idx"))
            and np.array_equal(bank["pair_id"].astype(str), export.pair_id[export("hypothesis_of_row")]))
    if not same:
        sys.exit("its rows are not the rows of Predictions-Export.zip")
    return f"{len(bank):,} rows, the same as in Predictions-Export.zip"


def check_augmentation_bank(dataset):
    folder = dataset_dir(load_config(dataset_key=dataset)) / "paraphrases"
    rows = len(pd.read_csv(folder / "augmentation_bank.csv", usecols=["para_idx"]))
    expected = held_out.read_json(folder / "augmentation_bank_stats.json")["augmentation_rows"]
    if rows != expected:
        sys.exit(f"it has {rows:,} rows, expected {expected:,}")
    return f"{rows:,} rows"


def check_splits(dataset):
    cfg = load_config(dataset_key=dataset)
    sizes = {}
    for split in ("train", "validation", "test"):
        if not (dataset_dir(cfg) / "raw" / f"{split}.parquet").exists():
            sys.exit(f"raw/{split}.parquet is missing")
        sizes[split] = len(data_loading.load_nli(cfg, split))
    train = held_out.read_json(dataset_dir(cfg) / "paraphrases" / "paraphrase_bank_stats.json")["pool_size"]
    if (sizes["train"], sizes["test"]) != (train, TEST_SIZES[dataset]):
        sys.exit(f"the sizes are {sizes}, expected {train:,} in train and {TEST_SIZES[dataset]:,} in test")
    return ", ".join(f"{name} {size:,}" for name, size in sizes.items())


def check_paraphrase_model(name):
    folder = RAW_MODELS / name
    if not (folder / "config.json").exists() or not list(folder.glob("*.safetensors")) + list(folder.glob("*.bin")):
        sys.exit("it is missing. Download it once with: python check_files.py --fetch-paraphrase-models")
    return "in Models/raw"


def check_records():
    for model in held_out.MODELS:
        for dataset in held_out.DATASETS:
            held_out.recorded(f"{model}__{dataset}")
    phase_a = pd.read_csv(held_out.PHASE_A / "Step-4_Consistency-and-Diagnosis" / "results" / "phase_a_runs.csv")
    phase_b = pd.read_csv(held_out.PIPELINE_DIR / "PhaseB" / "results" / "phase_b_runs.csv")
    found = (int((phase_a["seed"] == held_out.LAST_SEED).sum()), int((phase_b["run_seed"] == held_out.LAST_SEED).sum()))
    if found != (21, 57):
        sys.exit(f"phase_a_runs.csv and phase_b_runs.csv have {found} rows of this seed, expected (21, 57)")
    return "21 combinations of Phase A and 57 arms of Phase B"


def fetch_paraphrase_models():
    from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
    script = held_out.load_script(
        held_out.REPO_ROOT / "setup-files" / "Paraphrase-Generator" / "generate_paraphrases.py")
    settings = script.load_generator_config("ANLI")["paraphrases"]
    script._ensure_local_model(settings["generator_model"], "paraphrase-generator", AutoModelForSeq2SeqLM)
    script._ensure_local_model(settings["verifier_model"], "paraphrase-verifier", AutoModelForSequenceClassification)
    for name in ("paraphrase-generator", "paraphrase-verifier"):
        print(f"{name}: {check_paraphrase_model(name)}")


def main():
    folder = held_out.start_folder(held_out.gate_dir(FOLDER))
    if folder is None:
        return
    checks = [("records", check_records, ())]
    checks += [(f"{d} splits", check_splits, (d,)) for d in held_out.DATASETS]
    checks += [(f"{d} evaluation bank", check_bank, (d,)) for d in held_out.DATASETS]
    checks += [(f"{d} augmentation bank", check_augmentation_bank, (d,)) for d in held_out.DATASETS]
    checks += [(name, check_paraphrase_model, (name,)) for name in ("paraphrase-generator", "paraphrase-verifier")]
    checks += [(f"weights of {m}__{d}", check_weights, (m, d)) for m in held_out.MODELS for d in held_out.DATASETS]
    results, wrong = {}, []
    for name, check, arguments in checks:            # all of them, so that one run names everything that is missing
        try:
            results[name] = check(*arguments)
            print(f"  ok       {name:36s} {results[name]}", flush=True)
        except (SystemExit, OSError, KeyError, ValueError) as error:
            wrong.append(name)
            print(f"  WRONG    {name:36s} {type(error).__name__}: {error}", flush=True)
    if wrong:
        sys.exit(f"\nSTOP: {len(wrong)} of {len(checks)} checks failed: {', '.join(wrong)}")
    atomic_io.write_json(folder / "files.json", results)
    held_out.finish_folder(folder)
    print("\nALL FILES ARE IN PLACE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch-paraphrase-models", action="store_true")
    if parser.parse_args().fetch_paraphrase_models:
        fetch_paraphrase_models()
    else:
        main()
