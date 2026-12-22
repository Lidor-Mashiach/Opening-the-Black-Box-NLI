"""Step-1d: baseline evaluation of the fine-tuned model.

Plain accuracy on the validation and test splits of the ORIGINAL dataset
(premise : hypothesis). This is the sanity baseline before any paraphrase is
involved - it should roughly reproduce the accuracies reported in the
literature for each model x dataset pair.

This step also completes the share-ready model card. Training writes the card
with the hyper-parameters and its own validation accuracy, but the test split
is only scored here, so the card would otherwise ship without the number a
reader cares about most. The card is updated in place, and only when it
exists - a combination that uses a published checkpoint has weights in
Models/finetuned/ that this project did not train, and it gets no card.
"""
import json

import numpy as np

from . import data_loading, model_utils
from .config_loader import (finetuned_checkpoint_dir, load_config,
                            resolve_checkpoint, step1_results_dir)
from .logging_utils import log


def _update_model_card(cfg, results, model_key, dataset_key):
    """Add the held-out accuracies to the exported card, if there is one."""
    card_path = finetuned_checkpoint_dir(cfg) / "model_card.json"
    if not card_path.exists():
        return
    with open(card_path) as f:
        card = json.load(f)
    splits = cfg.get("splits", {})
    card["baseline_eval"] = {
        "validation_accuracy": results["validation_accuracy"],
        "test_accuracy": results["test_accuracy"],
        "validation_examples": results["validation_examples"],
        "test_examples": results["test_examples"],
        "validation_split": splits.get("validation", "validation"),
        "test_split": splits.get("test", "test"),
    }
    with open(card_path, "w") as f:
        json.dump(card, f, indent=2)
    log("EVAL", f"model card completed with held-out accuracies -> {card_path}",
        model_key, dataset_key)


def evaluate_baseline(model_key, dataset_key):
    cfg = load_config(model_key, dataset_key)
    ckpt = resolve_checkpoint(cfg)

    model, tokenizer, device = model_utils.load_model_and_tokenizer(cfg, checkpoint=ckpt)
    results = {"model": model_key, "dataset": dataset_key}
    for split in ("validation", "test"):
        ds = data_loading.load_nli(cfg, split)
        preds = model_utils.predict(model, tokenizer, device,
                                    ds["premise"], ds["hypothesis"], cfg, desc=split)
        accuracy = float((preds == np.asarray(ds["label"])).mean())
        results[f"{split}_accuracy"] = accuracy
        results[f"{split}_examples"] = len(ds)
        # the HuggingFace split each logical name maps to - MNLI in particular
        # maps validation to matched and test to mismatched
        results[f"{split}_split"] = cfg.get("splits", {}).get(split, split)
        log("EVAL", f"{split} accuracy: {accuracy:.4f} ({len(ds)} examples, "
            f"split `{results[f'{split}_split']}`)", model_key, dataset_key)

    out_dir = step1_results_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "baseline_eval.json", "w") as f:
        json.dump(results, f, indent=2)
    _update_model_card(cfg, results, model_key, dataset_key)
    return results
