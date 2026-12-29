"""Paths, checks and helpers that the scripts of this folder share.

The other analyses on the last seed import it too, so that a folder, a done
marker, the seed of the weights and the predictions of Phase A mean the same
thing everywhere.
"""
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE_DIR = HERE.parent
REPO_ROOT = PIPELINE_DIR.parent
sys.path[:0] = [str(REPO_ROOT), str(PIPELINE_DIR)]

import numpy as np
import pandas as pd

from common.config_loader import combo_name, finetuned_checkpoint_dir

PHASE_A = PIPELINE_DIR / "PhaseA"
PHASE_A_EXPORT = PIPELINE_DIR / "Flip-Analysis" / "Predictions-Export.zip"
LAST_SEED = 2134331396            # the only seed whose weights were kept
SMOKE_HYPOTHESES = 50

# The order in which the study lists its models and corpora.
MODELS = ["BERT-base", "RoBERTa-large", "DeBERTa-large", "DeBERTa-xlarge",
          "ModernBERT-large", "Mistral-7B-v0.3", "Qwen3-8B-Base"]
DATASETS = ["SNLI", "MNLI", "ANLI"]

DONE = "DONE"                     # written last, so it means that everything before it is complete


# ---- folders ----------------------------------------------------------------

def root(smoke=None):
    """Everything is written below this folder. Each smoke test has its own."""
    return HERE / "smoke" / smoke if smoke else HERE


def bank_dir(dataset, smoke=None):
    return root(smoke) / "banks" / dataset


def result_dir(combo, smoke=None):
    return root(smoke) / "results" / f"{combo}_seed_{LAST_SEED}"


def gate_dir(name, smoke=None):
    return root(smoke) / "results" / "gates" / name


def is_done(folder):
    return (Path(folder) / DONE).exists()


def start_folder(folder):
    """An empty folder for this job, or None when the work is already complete.

    A folder without the DONE marker was left by a job that stopped in the
    middle, so it is started again from the beginning.
    """
    if is_done(folder):
        print(f"[folder] {folder.name} is already complete, nothing to do")
        return None
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    return folder


def finish_folder(folder):
    (folder / DONE).write_text("complete\n")


# ---- reading ----------------------------------------------------------------

def load_script(path):
    """Import a script of the project by its path (its folder is not a package)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_bank(path):
    """Read a paraphrase bank as Phase A does.

    keep_default_na=False is required. Without it, pandas turns a text that is
    the word "None" or "null" into a missing value.
    """
    bank = pd.read_csv(path, keep_default_na=False)
    for column in ("pair_id", "premise", "hypothesis", "paraphrase"):
        bank[column] = bank[column].astype(str)
    return bank


class PhaseAExport:
    """The row values of Phase A on this seed for one corpus, from Predictions-Export.zip.

    Arrays with one value for each row follow the rows of paraphrase_bank.csv.
    Arrays with one value for each hypothesis follow pair_id.
    """

    def __init__(self, dataset, path=PHASE_A_EXPORT):
        self.dataset, self.path = dataset, Path(path)
        self.pair_id = np.array([x.decode("utf-8") for x in self("pair_id")])

    def __call__(self, name, model=None):
        member = f"{self.dataset}/{name}__{model}.npy" if model else f"{self.dataset}/{name}.npy"
        with zipfile.ZipFile(self.path) as archive:
            return np.load(io.BytesIO(archive.read(member)), allow_pickle=False)


def recorded(combo):
    """What Phase A recorded for this combination on the training hypotheses, with the last seed."""
    record = read_json(PHASE_A / "results" / "records" / combo / f"seed_{LAST_SEED}.json")
    step1 = PHASE_A / "Step-1_Train-Filter-Encode" / combo / "results"
    metrics = read_json(PHASE_A / "Step-4_Consistency-and-Diagnosis" / "results" / combo / "consistency_metrics.json")
    distance = read_json(PHASE_A / "Step-3_DkNN-and-Layer-Distance" / "results" / combo / "distance_summary.json")
    if metrics["relaxed_fooling_rate"] != record["report"]["relaxed_fooling_rate"]:
        sys.exit(f"STOP: consistency_metrics.json of {combo} does not belong to seed {LAST_SEED}")
    if any(distance[name] != record["layer_distance"][name] for name in ("crossing_layer", "n_inconsistent")):
        sys.exit(f"STOP: distance_summary.json of {combo} does not belong to seed {LAST_SEED}")
    return {
        "test_accuracy": read_json(step1 / "baseline_eval.json")["test_accuracy"],
        "train_accuracy": read_json(step1 / "filter_stats.json")["train_accuracy"],
        "correct_hypotheses": read_json(step1 / "filter_stats.json")["kept_correct_rows"],
        "metrics": metrics,
        "layer_distance": distance,
        "low_over_high_ratio": record["report"]["low_over_high_ratio"],
    }


# ---- the weights --------------------------------------------------------------

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_weights(cfg):
    """The fine-tuned model of this combination, after proving which seed it is.

    Two seeds have almost the same accuracy, so accuracy cannot tell them apart.
    The proof is the seed in model_card.json, or the sha256 of the released
    weights when the folder has no card.
    """
    combo = combo_name(cfg)
    folder = finetuned_checkpoint_dir(cfg)
    if not (folder / "config.json").exists():
        sys.exit(f"STOP: there is no model in Models/finetuned/{combo}")

    published = (cfg.get("nli_checkpoints") or {}).get(cfg["dataset_key"])
    if published:
        return folder, f"published checkpoint {published}, the same for every seed"

    card_path = folder / "model_card.json"
    if card_path.exists():
        card = read_json(card_path)
        found = (card["model"], card["dataset"], card["run_seed"])
        if found != (cfg["model_key"], cfg["dataset_key"], LAST_SEED):
            sys.exit(f"STOP: model_card.json of {combo} says {found}, expected seed {LAST_SEED}")
        return folder, f"model_card.json, seed {LAST_SEED}"

    released = read_json(HERE / "released_weights.json").get(combo)
    if released is None or released["seed"] != LAST_SEED:
        sys.exit(f"STOP: Models/finetuned/{combo} has no model_card.json, and its released weights are not known")
    weights = folder / released["file"]
    if not weights.exists() or sha256(weights) != released["sha256"]:
        sys.exit(f"STOP: {released['file']} of {combo} is not the released model of seed {LAST_SEED}")
    return folder, f"sha256 of the released weights, seed {LAST_SEED}"
