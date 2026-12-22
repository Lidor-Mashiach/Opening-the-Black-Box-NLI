"""OPTIONAL warm-up: prefetch every model the pipeline will need, once.

The pipeline does NOT depend on this script. Every job downloads what it
needs by itself, on first need, atomically (tmp dir -> rename through a
private cache, the first finisher wins) - so parallel jobs that share a
model can race the first download with zero corruption. The only cost of
skipping this warm-up is a one-time bandwidth waste on the very first run,
when two simultaneous jobs of the same model both pull it. Run this once
beforehand to avoid even that, or do not - both are correct.

This is the "models" step of main-setup.py, and like its siblings it is a
no-op when everything is already local: a model that exists on disk is
detected by its marker and NEVER re-downloaded or touched.

WHAT IT FETCHES (skipping anything already present)
    * the 4 pretrained backbones            -> Models/raw/<MODEL>/
    * the 3 official published checkpoints  -> Models/finetuned/<COMBO>/
      (resolve_checkpoint's own download path - the exact code the pipeline
      uses, so behaviour is identical, just earlier)

Nothing touches the HF home cache: downloads land inside the project via a
private per-process cache directory that is deleted afterwards, and a model
already on disk is loaded locally with zero network traffic.

Run:  python setup-files/prefetch_models.py        (or: python main-setup.py)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

from common.config_loader import (list_dataset_keys, list_model_keys,
                                  load_config, resolve_checkpoint)
from common.logging_utils import log
from common.model_utils import ensure_raw_backbone


def main():
    models = list_model_keys()
    datasets = list_dataset_keys()

    log("PREFETCH", f"backbones: {', '.join(models)}")
    for model_key in models:
        cfg = load_config(model_key, datasets[0])
        path = ensure_raw_backbone(cfg)
        log("PREFETCH", f"{model_key} backbone ready -> {path}")

    log("PREFETCH", "published fine-tuned checkpoints (where declared)")
    for model_key in models:
        for dataset_key in datasets:
            cfg = load_config(model_key, dataset_key)
            official = (cfg.get("nli_checkpoints") or {}).get(dataset_key)
            if not official:
                continue
            path = resolve_checkpoint(cfg)
            log("PREFETCH", f"published checkpoint ready -> {path}",
                model_key, dataset_key)

    log("PREFETCH", "done - every pipeline job will run fully offline "
        "against the local copies")


if __name__ == "__main__":
    main()
