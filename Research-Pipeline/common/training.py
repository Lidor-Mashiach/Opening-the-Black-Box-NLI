"""Step-1a: fine-tune one model on one dataset (HuggingFace Trainer).

RUN SEMANTICS (every pipeline run is an independent research sample):
* Combinations with an OFFICIAL published checkpoint for this dataset
  (declared under `nli_checkpoints` in configs/models/) never train - the
  official weights are used as-is by resolve_checkpoint().
* Everything else fine-tunes FRESH on every run, from the official
  pretrained backbone, with the run's seed (a new random seed per run,
  injected by run_pipeline via NLI_SEED).
* Backbone lives IN THE PROJECT at Models/raw/<MODEL>/ (downloaded there once
  from HuggingFace, reused forever after; kept out of git by .gitignore, not
  by living outside the repo). The FINE-TUNED model this run produces is saved
  to results/checkpoints/final/ - a separate location. Training reads the
  backbone and WRITES the checkpoint; it never writes the backbone.
* Precondition gate before any training: a TUNED config
  (configs/tuned/<COMBO>.yaml) is REQUIRED for every trainable combination -
  a full fine-tune on unoptimized defaults wastes GPU-days, so without one
  training prints a red error naming the Optuna sbatch to run, and exits.
  The backbone is then reused when already in the project, or downloaded
  into it otherwise (Optuna ran on another machine and only its light tuned
  config came via git).
* Optuna never produces weights (it saves only configs/tuned/*.yaml), so
  there is nothing of Optuna's for training to clobber either. Tuning and
  training are independent: tuning finds numbers, training uses them.
* Crash safety without mixing runs: the rolling epoch checkpoint carries a
  `run_seed.txt` marker. A resubmitted job with the SAME pinned NLI_SEED
  resumes mid-training; any other seed wipes the stale checkpoints and
  starts clean - two runs can never contaminate each other.
* Hyper-parameters: the tuned Optuna overlay (configs/tuned/<COMBO>.yaml)
  is applied automatically - and the log says loudly, in color, that this
  training is TUNED and by which file.
* After training, a share-ready copy of the final model lands in
  Models/finetuned/<MODEL>__<DATASET>/ next to the downloaded official
  checkpoints, with a model_card.json (seed, validation accuracy, the exact
  training block) - one folder holds every ready NLI model, ours or
  published, ready for the Hub.

Kept deliberately minimal and version-proof: no mid-training evaluation
arguments; validation accuracy is computed explicitly after training with the
same predict() used everywhere else in the pipeline.
"""
import json
from pathlib import Path

import shutil

import numpy as np
import torch
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from . import data_loading, model_utils
from .config_loader import load_config, step1_results_dir
from .logging_utils import log


# Ampere+ free speedup for the fp32 matmuls that remain under mixed precision.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def prepare_checkpoint_dir(ckpt_dir, seed, find_last=None):
    """Seed-guarded resume: continue ONLY a crash of this very run.

    Returns the checkpoint path to resume from, or None for a fresh start.
    The guard: `run_seed.txt` inside the checkpoints folder. Same seed +
    rolling checkpoint present -> resume mid-training (SLURM requeue with a
    pinned NLI_SEED). Anything else (previous completed run, a crash of a
    DIFFERENT run) -> wipe and train fresh, so runs never mix.
    """
    if find_last is None:
        find_last = lambda d: get_last_checkpoint(str(d))          # noqa: E731
    seed_file = ckpt_dir / "run_seed.txt"
    last = find_last(ckpt_dir) if ckpt_dir.exists() else None
    if last and seed_file.exists() and seed_file.read_text().strip() == str(seed):
        return last
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed_file.write_text(str(seed))
    return None


def fine_tune(model_key, dataset_key):
    cfg = load_config(model_key, dataset_key)
    results_dir = step1_results_dir(cfg)
    ckpt_dir = results_dir / "checkpoints"
    final_dir = ckpt_dir / "final"
    results_dir.mkdir(parents=True, exist_ok=True)

    official = (cfg.get("nli_checkpoints") or {}).get(dataset_key)
    if official:
        log("TRAIN", f"no training for this combination - the OFFICIAL "
            f"published checkpoint `{official}` is used as-is (declared in "
            f"configs/models/{model_key}.yaml; zero seed-variance by "
            f"construction)", model_key, dataset_key)
        return None

    # ---- precondition gate: a tuned config is REQUIRED, the backbone is
    # ---- reused when present and downloaded into the project otherwise ----
    from .config_loader import raw_backbone_dir
    backbone_present = (raw_backbone_dir(cfg) / "config.json").exists()
    tuned = cfg.get("_tuned_overlay")

    if not tuned:
        # Tuning was never done for this combination. A full fine-tune on
        # unoptimized defaults wastes GPU-days, so do NOT silently proceed.
        log("ERROR", f"cannot train {model_key} x {dataset_key}: no tuned "
            f"config (expected configs/tuned/{model_key}__{dataset_key}.yaml). "
            f"Run Optuna first:", model_key, dataset_key)
        log("ERROR", f"    sbatch tuning/sbatch/tune_{model_key}__{dataset_key}.sbatch"
            f"   (or: cd tuning && bash run_all_sbatch.sh)", model_key, dataset_key)
        raise SystemExit(1)

    if backbone_present:
        # Optuna most likely ran on THIS machine: the backbone was pulled into
        # the project then, so nothing is downloaded again now.
        log("TRAIN", f"backbone found in the project ({raw_backbone_dir(cfg)}) "
            f"- reusing it, no download", model_key, dataset_key)
    else:
        # Optuna ran on ANOTHER machine: its tuned config came via git, but the
        # heavy backbone did not. Fetch the backbone into the project now.
        log("TRAIN", f"tuned config present but backbone missing locally - "
            f"Optuna ran elsewhere; downloading the backbone into the project "
            f"and training with the tuned values", model_key, dataset_key)
    log("TRAIN", f"hyper-parameters: TUNED by Optuna ({tuned})",
        model_key, dataset_key)

    # ---- a training that already COMPLETED for this seed is reused ------
    # prepare_checkpoint_dir only recognises the rolling checkpoint-NNNN
    # folders, and this function deletes those once final/ is saved. So a
    # run that finished training and then failed LATER - in encoding, or in
    # Step-2 - used to have its whole training wiped on the next submission.
    # For an 8B decoder that is the better part of a day thrown away.
    #
    # Reuse is safe, not a shortcut:
    #   * run_seed.txt must name THIS seed, so a model trained under a
    #     different seed is never picked up
    #   * train_metrics.json must exist - it is written only AFTER final/ has
    #     been fully saved, so a final/ left half-written by a crash does not
    #     count as complete
    #   * the weights and config must actually be present
    # clean_combo_workspace never touches Step-1, so final/ is still here.
    seed_file = ckpt_dir / "run_seed.txt"
    weights = (list(final_dir.glob("*.safetensors"))
               + list(final_dir.glob("pytorch_model*.bin")))
    if (seed_file.exists()
            and seed_file.read_text().strip() == str(cfg["seed"])
            and (results_dir / "train_metrics.json").exists()
            and (final_dir / "config.json").exists()
            and weights):
        log("TRAIN", f"training for seed {cfg['seed']} already COMPLETED - "
            f"reusing {final_dir} instead of retraining", model_key, dataset_key)
        return None

    resume_from = prepare_checkpoint_dir(ckpt_dir, cfg["seed"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    if resume_from:
        log("TRAIN", f"fresh run seed {cfg['seed']} matched an interrupted "
            f"run - resuming mid-training from {resume_from}",
            model_key, dataset_key)
    else:
        log("TRAIN", f"fine-tuning starts FRESH (run seed {cfg['seed']})",
            model_key, dataset_key)
    train_ds = data_loading.load_nli(cfg, "train")
    model, tokenizer, device = model_utils.load_model_and_tokenizer(cfg)

    def tokenize(batch):
        # Padding is applied later by DataCollatorWithPadding, so only the
        # pair boundary matters here. A decoder tokenizer has no pair
        # template, so its separator comes from the model config.
        separator = (cfg.get("tokenizer") or {}).get("pair_separator")
        if separator:
            joined = [f"{p}{separator}{h}" for p, h
                      in zip(batch["premise"], batch["hypothesis"])]
            return tokenizer(joined, truncation=True,
                             max_length=cfg["training"]["max_seq_len"])
        return tokenizer(batch["premise"], batch["hypothesis"], truncation=True,
                         max_length=cfg["training"]["max_seq_len"])

    tokenized = train_ds.map(
        tokenize, batched=True,
        remove_columns=[c for c in train_ds.column_names if c != "label"],
    )

    # Mixed precision: honour the config's on/off decision (fp16: auto = on when
    # CUDA is present), but PREFER bf16 - it matches the paraphrase generator and
    # the Optuna search, is stable for the large models (no loss-scaling
    # over/underflow), and runs at the same speed on the rtx_3090s. Falls back to
    # fp16, then fp32.
    use_amp = cfg["training"]["fp16"]
    use_amp = torch.cuda.is_available() if use_amp == "auto" else bool(use_amp)
    precision = {}
    if use_amp:
        amp = cfg["training"].get("amp", "bf16")
        if amp == "fp32":
            precision = {}
        elif amp == "bf16" and torch.cuda.is_bf16_supported():
            precision = {"bf16": True}
        else:                            # DeBERTa (amp: fp16), or bf16 unsupported
            precision = {"fp16": True}

    args = TrainingArguments(
        optim=model_utils.optimizer_name(cfg),
        output_dir=str(ckpt_dir),
        num_train_epochs=cfg["training"]["epochs"],
        per_device_train_batch_size=cfg["training"]["batch_size"],
        gradient_accumulation_steps=int(
            cfg["training"].get("gradient_accumulation_steps", 1)),
        learning_rate=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
        warmup_ratio=float(cfg["training"].get("warmup_ratio", 0.0)),
        label_smoothing_factor=float(
            cfg["training"].get("label_smoothing_factor", 0.0)),
        adam_beta2=float(cfg["training"].get("adam_beta2", 0.999)),
        adam_epsilon=float(cfg["training"].get("adam_epsilon", 1.0e-8)),
        max_grad_norm=float(cfg["training"].get("max_grad_norm", 1.0)),
        seed=cfg["seed"],
        save_strategy="epoch",       # crash-resilience: keep one rolling checkpoint
        save_total_limit=1,
        logging_steps=100,
        dataloader_num_workers=4,    # feed the GPU without input-pipeline stalls
        dataloader_pin_memory=True,
        report_to=[],
        **precision,                 # bf16 (preferred) / fp16 / fp32
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized,
                      data_collator=DataCollatorWithPadding(tokenizer))

    trainer.train(resume_from_checkpoint=resume_from)

    # Self-describing label names -> prediction_remap() maps them to identity
    model.config.id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
    model.config.label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}

    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    # Post-training validation accuracy (shared predict, no Trainer eval args)
    val = data_loading.load_nli(cfg, "validation")
    model.eval()
    preds = model_utils.predict(model, tokenizer, device,
                                val["premise"], val["hypothesis"], cfg, desc="val")
    accuracy = float((preds == np.asarray(val["label"])).mean())

    metrics = {
        "model": model_key,
        "dataset": dataset_key,
        "train_examples": len(train_ds),
        "validation_accuracy": accuracy,
        "checkpoint": str(final_dir),
    }
    with open(results_dir / "train_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # rolling epoch checkpoints are no longer needed once `final` is saved
    for rolling in ckpt_dir.glob("checkpoint-*"):
        shutil.rmtree(rolling, ignore_errors=True)

    # export a share-ready copy next to the downloaded official checkpoints:
    # Models/finetuned/<COMBO>/ + model_card.json (latest run wins; every
    # run's immutable record lives in results/runs/)
    from .config_loader import finetuned_checkpoint_dir
    export_dir = finetuned_checkpoint_dir(cfg)
    if export_dir.exists():
        shutil.rmtree(export_dir)
    # Hard links, not a copy: the export and final/ are the SAME bytes on disk
    # until the seed closes and final/ is released, and the export then keeps
    # them. A copy held the model twice for the whole of Phase B - 15GB extra
    # per 8B combination. Nothing writes into final/ after this point, so
    # sharing the files is safe. A filesystem that refuses links falls back to
    # a plain copy, the previous behaviour.
    shutil.copytree(final_dir, export_dir, copy_function=_link_or_copy)
    card = {
        "model": model_key,
        "dataset": dataset_key,
        "backbone": cfg["hf_backbone"],
        "run_seed": int(cfg["seed"]),
        "validation_accuracy": accuracy,
        "training": {key: value for key, value in cfg["training"].items()},
        "tuned_overlay": str(cfg.get("_tuned_overlay") or ""),
    }
    with open(export_dir / "model_card.json", "w") as f:
        json.dump(card, f, indent=2)
    log("TRAIN", f"share-ready export -> {export_dir}", model_key, dataset_key)

    log("TRAIN", f"done - validation accuracy {accuracy:.4f}", model_key, dataset_key)
    return final_dir


def _link_or_copy(src, dst):
    """Hard-link src to dst; copy instead where the filesystem cannot link."""
    import os
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst
