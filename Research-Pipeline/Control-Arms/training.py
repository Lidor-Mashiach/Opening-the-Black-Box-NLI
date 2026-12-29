"""The training block of Phase B, for one epoch from the weights of Phase A.

train() is a copy of steps 2 to 4 of PhaseB/Step-2_Train-Arms/train_arm.py, word for
word. It is copied and not imported, because that script attaches only to a
seed that is still open, and it deletes and writes the folders of Phase B.
An arm that is trained here has to be trained exactly like one of Phase B, so
nothing in the block is improved or shortened. The one added line runs the
gates between loading the weights and training them.

To see every difference between the two files:

    python show_training_difference.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

import control_paths                                 # sets the import path
import held_out                                      # and this one sets the paths of the project

from common import data_loading, model_utils
from common.config_loader import step1_results_dir
from common.logging_utils import log


def train(ctx, cfg, mine, runtime, epochs, lr_scale, before_training):
    """Train one arm, and measure its accuracy on the validation and test splits.

    ctx       the seed of the arm, and the folder of the weights to continue from
    mine      the added rows: premise, paraphrase and label
    runtime   where the training copy is written, on the local disk
    """
    model_key, dataset_key = cfg["model_key"], cfg["dataset_key"]

    # ---- 2. the augmented training set ----------------------------------
    train = data_loading.load_nli(cfg, "train")
    train = data_loading.add_pair_ids(train, cfg, "train")
    original = pd.DataFrame({"premise": train["premise"],
                             "hypothesis": train["hypothesis"],
                             "label": train["label"]})
    added = pd.DataFrame({"premise": mine["premise"],
                          "hypothesis": mine["paraphrase"],
                          "label": mine["label"].astype(int)})
    augmented = pd.concat([original, added], ignore_index=True)
    augmented = augmented.sample(frac=1.0, random_state=ctx["seed"]).reset_index(drop=True)
    aug_csv = runtime / "augmented_train.csv"
    augmented.to_csv(aug_csv, index=False)
    log("PHASE-B", f"training set: {len(original):,} original + {len(added):,} "
        f"new = {len(augmented):,} rows -> {aug_csv}", model_key, dataset_key)

    # ---- 3. fine-tune FROM Phase A's checkpoint -------------------------
    ckpt_in = Path(ctx["phase_a"]["checkpoint"])
    origin = ("the published checkpoint - this combination never trained in "
              "Phase A" if ctx.get("checkpoint_is_published")
              else "Phase A's fine-tuned weights")
    log("PHASE-B", f"continuing from {origin}: {ckpt_in}", model_key, dataset_key)
    model, tokenizer, device = model_utils.load_model_and_tokenizer(
        cfg, checkpoint=str(ckpt_in))
    before_training(model, tokenizer, device)        # gates 1 and 1b, on the weights that were just loaded
    torch.manual_seed(ctx["seed"])
    np.random.seed(ctx["seed"])

    ds = Dataset.from_pandas(augmented)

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

    tokenized = ds.map(tokenize, batched=True,
                       remove_columns=[c for c in ds.column_names if c != "label"])

    use_amp = cfg["training"]["fp16"]
    use_amp = torch.cuda.is_available() if use_amp == "auto" else bool(use_amp)
    precision = {}
    if use_amp:
        amp = cfg["training"].get("amp", "bf16")
        if amp == "bf16" and torch.cuda.is_bf16_supported():
            precision = {"bf16": True}
        elif amp != "fp32":
            precision = {"fp16": True}

    ckpt_dir = step1_results_dir(cfg) / "checkpoints"
    final_dir = ckpt_dir / "final"
    args = TrainingArguments(
        optim=model_utils.optimizer_name(cfg),
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=cfg["training"]["batch_size"],
        gradient_accumulation_steps=int(cfg["training"].get("gradient_accumulation_steps", 1)),
        # continuing from converged weights, so the tuned rate is scaled down:
        # a full-strength restart would overwrite what Phase A learned rather
        # than adjust it
        learning_rate=float(cfg["training"]["learning_rate"]) * lr_scale,
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
        warmup_ratio=float(cfg["training"].get("warmup_ratio", 0.0)),
        label_smoothing_factor=float(cfg["training"].get("label_smoothing_factor", 0.0)),
        adam_beta2=float(cfg["training"].get("adam_beta2", 0.999)),
        adam_epsilon=float(cfg["training"].get("adam_epsilon", 1.0e-8)),
        max_grad_norm=float(cfg["training"].get("max_grad_norm", 1.0)),
        seed=ctx["seed"],
        save_strategy="no",
        logging_steps=200,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to=[],
        **precision,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized,
                      data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()

    model.config.id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
    model.config.label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    log("PHASE-B", f"fine-tuned weights -> {final_dir}", model_key, dataset_key)

    # ---- 4. held-out accuracy, same splits Phase A used -----------------
    model.eval()
    accuracy = {}
    for split in ("validation", "test"):
        part = data_loading.load_nli(cfg, split)
        preds = model_utils.predict(model, tokenizer, device, part["premise"],
                                    part["hypothesis"], cfg, desc=split)
        accuracy[f"{split}_accuracy"] = float((preds == np.asarray(part["label"])).mean())
        log("PHASE-B", f"{split} accuracy {accuracy[f'{split}_accuracy']:.4f}",
            model_key, dataset_key)

    # ---- the end of the copy ---------------------------------------------
    return {"model": model, "tokenizer": tokenizer, "device": device, "trainer": trainer,
            "weights": final_dir, "accuracy": accuracy, "train_rows_original": int(len(original)),
            "added_rows": int(len(added)), "train_rows_total": int(len(augmented))}
