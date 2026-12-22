"""Phase B Step-2: run ONE arm of ONE combination, end to end.

Each arm is a complete, independent experiment: it builds its own augmented
training set, fine-tunes Phase A's checkpoint on it, rebuilds the
representation bank, and re-measures on the SAME paraphrases Phase A tested.
Nothing is shared with another arm at run time, so the arms of every
combination can run in parallel with no coordination beyond the row budget,
which was fixed before any of them started.

WHAT IS HELD FIXED, AND WHY IT MATTERS MORE THAN WHAT CHANGES
    * The TEST SET is Phase A's `paraphrases_used.csv`, copied verbatim.
      Re-deriving it per arm would let the tested population drift with each
      arm's accuracy, and the arms would stop being comparable - a model that
      got more hypotheses right would be scored on a different, easier set.
    * The BANK HYPOTHESES are Phase A's, re-encoded through the new weights.
      Same reference points, seen through the fine-tuned model's eyes.
    * The SEED is the attached run's, offset per arm so only the random draw
      differs.
    So the single quantity that changes between arms is which hypotheses the
    augmentation treated. That is the claim under test.

AUGMENTATION
    New paraphrases enter training as (premise, paraphrase, gold label) rows
    appended to the original train split - the label is the hypothesis's, and
    the gates verified the paraphrase preserves it. Training continues from
    Phase A's weights rather than from the backbone: Phase B asks whether
    targeted data REPAIRS a specific model, not whether a fresh model trained
    on more data is better.

ISOLATION
    Phase A's Runtime-Data, checkpoints and results are read through absolute
    paths and never written. Everything this script produces lands under
    PhaseB/, in a directory carrying the arm name.

Run:  python train_arm.py --model BERT-base --dataset SNLI --arm targeted
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline"),
                str(REPO_ROOT / "Research-Pipeline" / "PhaseB" / "Pilot")]

def _phaseb_module(name):
    """Load a Phase B sibling module by ABSOLUTE path.

    sys.path juggling is how the previous two import failures happened: a
    directory that is present but not reachable, or reachable but not
    present, both surface as the same opaque ModuleNotFoundError. Loading by
    path cannot be shadowed, cannot depend on the working directory, and when
    a file really is missing it names the exact path instead.
    """
    import importlib.util
    path = REPO_ROOT / "Research-Pipeline" / "PhaseB" / "common" / f"{name}.py"
    if not path.exists():
        raise SystemExit(f"[phase-b] missing module file:\n          {path}\n"
                         f"          The Phase B package is incomplete - "
                         f"re-extract it over the repository root.")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = _phaseb_module("phaseb_context")
S = _phaseb_module("select_hypotheses")

# ---------------------------------------------------------------------------
# Paths must be redirected BEFORE any pipeline module resolves one, so the
# argument parsing and the activation happen before those imports.
# ---------------------------------------------------------------------------


def run(model_key, dataset_key, arm, epochs, lr_scale, keep_runtime=False):
    ctx = C.resolve(model_key, dataset_key, arm)
    removed, _ = C.wipe_arm_workspace(model_key, dataset_key, arm)
    C.activate(model_key, dataset_key, arm, ctx["seed"])

    import numpy as np
    import pandas as pd
    import torch
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments
    from datasets import Dataset

    from common import data_loading, encoding, model_utils, paraphrase_inference
    from common.config_loader import encoded_dir, load_config, step1_results_dir
    from common.logging_utils import banner, log

    cfg = load_config(model_key, dataset_key)
    combo = ctx["combo"]
    banner("PHASE-B", f"arm '{arm}' on Phase A run {ctx['run_id']}",
           model_key, dataset_key)
    log("PHASE-B", f"seed {ctx['seed']} (run {ctx['run_seed']} offset by arm)",
        model_key, dataset_key)
    log("CLEAN", f"workspace reset ({removed} leftover folder(s) removed) - a "
        f"rerun never inherits a partial attempt", model_key, dataset_key)

    runtime = encoded_dir(cfg)
    results = C.arm_results_dir(model_key, dataset_key, arm, "Step-0_Arm")
    results.mkdir(parents=True, exist_ok=True)

    # ---- 1. this arm's hypotheses, and their new paraphrases -------------
    # read Phase A's table by ABSOLUTE path: activate() has already pointed
    # the shared result root at Phase B, so resolving it through the helpers
    # would look for this arm's own output instead of the run being read
    cred = S.load_credibility_from(ctx["phase_a"]["credibility"])
    targeted = S.select_arm(cred, "targeted", ctx["run_seed"])
    ids = set(S.select_arm(cred, arm, ctx["seed"],
                           size=len(targeted) if arm == "random" else None))
    log("PHASE-B", f"arm selects {len(ids):,} hypotheses "
        f"(targeted arm size {len(targeted):,})", model_key, dataset_key)

    # The augmentation pool is a dataset-level static asset covering EVERY
    # hypothesis in the evaluation bank, so it is read-only here and identical
    # for every arm, every combination and every model. Only arm_budget.json
    # is produced by this phase.
    pool_csv = C.augmentation_bank_csv(dataset_key)
    budget_json = C.arm_budget_json(dataset_key, combo)
    if not pool_csv.exists():
        raise SystemExit(
            f"[phase-b] missing augmentation bank {pool_csv} - build it with "
            f"setup-files/Paraphrase-Generator/generate_augmentation.py, then "
            f"merge_augmentation_shards.py")
    if not budget_json.exists():
        raise SystemExit(f"[phase-b] missing {budget_json} - run "
                         f"Step-1_Arm-Budget/compute_arm_budget.py first")
    pool = pd.read_csv(pool_csv, keep_default_na=False)
    pool["pair_id"] = pool["pair_id"].astype(str)
    mine = pool[pool["pair_id"].isin(ids)].copy()

    payload = json.loads(budget_json.read_text())
    # A budget left over from an EARLIER seed of this combination would be
    # read without complaint and silently trim this seed's arm to the wrong
    # size. The budget file records the Phase A seed it was computed under,
    # so a mismatch is refused - rerun the budget job for this seed.
    if payload.get("run_seed") != ctx["run_seed"]:
        raise SystemExit(
            f"[phase-b] {combo}: the budget at {budget_json} was computed for "
            f"Phase A seed {payload.get('run_seed')}, but this arm continues "
            f"seed {ctx['run_seed']}.\n"
            f"          Rerun Step-1_Arm-Budget for this combination first.")
    entry = payload["budgets"][combo]
    budget = entry["rows_per_arm"][arm]
    sys.path.insert(0, str(REPO_ROOT / "Research-Pipeline" / "PhaseB"
                           / "Step-1_Arm-Budget"))
    from compute_arm_budget import trim_to_budget
    before = len(mine)
    mine = trim_to_budget(mine, budget)
    note = ("matched to the other arm of the claim" if arm in ("targeted", "random")
            else "the oracle keeps its own size - it is a ceiling reference")
    log("PHASE-B", f"augmentation rows: {before:,} available -> {len(mine):,} "
        f"after the budget ({note})", model_key, dataset_key)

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

    # ---- 5. the FIXED evaluation inputs, copied from Phase A ------------
    shutil.copy2(ctx["phase_a"]["train_correct"], runtime / "train_correct.csv")
    shutil.copy2(ctx["phase_a"]["paraphrases_used"], runtime / "paraphrases_used.csv")
    log("PHASE-B", "test set and bank hypotheses frozen at Phase A's selection "
        "- only the model differs between arms", model_key, dataset_key)

    # ---- 5b. what does the NEW model answer on the hypotheses? -----------
    # Phase A tested only hypotheses its model classified correctly, so there
    # the model's answer and the gold label were the same thing and the
    # pipeline records the label. After fine-tuning that stops being
    # guaranteed: an arm may now get a tested hypothesis wrong. Consistency
    # asks whether the model gives the SAME answer to a hypothesis and its
    # paraphrase, so it has to be the model's answer, not the label - or a
    # paraphrase agreeing with a newly-wrong hypothesis would be scored as a
    # flip. Measured here, while the fine-tuned model is still loaded.
    used = pd.read_csv(runtime / "paraphrases_used.csv", keep_default_na=False)
    used["pair_id"] = used["pair_id"].astype(str)
    heads = used.drop_duplicates("pair_id")
    hypo_pred = model_utils.predict(model, tokenizer, device,
                                    heads["premise"].astype(str).tolist(),
                                    heads["hypothesis"].astype(str).tolist(),
                                    cfg, desc="hypotheses")
    hypo_answer = dict(zip(heads["pair_id"], hypo_pred.tolist()))
    still_right = float((hypo_pred == heads["label"].to_numpy()).mean())
    log("PHASE-B", f"the fine-tuned model still answers {still_right:.4f} of the "
        f"tested hypotheses correctly (Phase A tested only correct ones, so "
        f"1.0000 would mean nothing moved)", model_key, dataset_key)

    # ---- 6. rebuild the bank, re-run inference and Step-3 ---------------
    del model, trainer
    torch.cuda.empty_cache()
    encoding.encode_hypothesis_bank(model_key, dataset_key)
    paraphrase_inference.run_paraphrase_inference(model_key, dataset_key)

    # ---- 6b. correct the prediction table -------------------------------
    # The shared Step-2 writes the gold label into `hypothesis_pred`, which is
    # right for Phase A's correct-only population and wrong here. Replace it
    # with what this arm's model actually answered, and recompute the two
    # derived flags from it. The ROWS are untouched - the tested population
    # stays exactly Phase A's.
    from common.config_loader import step_results_dir as _srd
    pred_csv = _srd("Step-2_Paraphrase-Inference", cfg) / "paraphrase_predictions.csv"
    preds = pd.read_csv(pred_csv)
    preds["pair_id"] = preds["pair_id"].astype(str)
    preds["hypothesis_pred"] = preds["pair_id"].map(hypo_answer).astype(int)
    h, q = preds["hypothesis_pred"].to_numpy(), preds["paraphrase_pred"].to_numpy()
    preds["consistent"] = (h == q).astype(int)
    preds["strict_flip"] = (((h == 0) & (q == 2)) | ((h == 2) & (q == 0))).astype(int)
    preds.to_csv(pred_csv, index=False)
    log("PHASE-B", f"consistency recomputed against the model's own hypothesis "
        f"answers: {preds['consistent'].mean():.4f} consistent over "
        f"{len(preds):,} rows - the same rows Phase A measured",
        model_key, dataset_key)

    # Step-3's scripts write here. In a Phase A run select_k creates it, and
    # it runs first - so the directory has to exist before anything else does.
    step3_out = _srd("Step-3_DkNN-and-Layer-Distance", cfg)
    step3_out.mkdir(parents=True, exist_ok=True)

    import subprocess
    step3 = REPO_ROOT / "Research-Pipeline" / "PhaseA" / "Step-3_DkNN-and-Layer-Distance"
    with open(ctx["phase_a"]["k_selection"]) as f:
        k = json.load(f)["chosen_k"]

    # K is selected here for the RECORD, not for use. Credibility depends on
    # it, so letting each arm pick its own would make the arms differ by K as
    # well as by the intervention, and a credibility change could no longer be
    # read as an effect of the augmentation. Credibility is therefore computed
    # at Phase A's K.
    #
    # Running the selection anyway costs a CPU slice of tables that already
    # exist, and answers a real question: did fine-tuning move the
    # representation geometry enough to prefer a different neighbourhood size?
    # Nothing in the comparison depends on the answer - the four metrics the
    # claim rests on come from the prediction table and never touch K - so it
    # is reported and not acted on.
    arm_k = None
    if subprocess.run([sys.executable, "-u", str(step3 / "select_k.py"),
                       "--model", model_key, "--dataset", dataset_key]).returncode == 0:
        try:
            arm_k = json.loads((step3_out / "k_selection.json").read_text())["chosen_k"]
        except Exception:
            arm_k = None
    log("PHASE-B", f"K: Phase A chose {k}, this arm would choose {arm_k} - "
        f"credibility is computed at {k} so the arms stay comparable",
        model_key, dataset_key)

    for script, extra in (("compute_credibility.py", ["--k", str(k)]),
                          ("compute_layer_distances.py", [])):
        cmd = [sys.executable, "-u", str(step3 / script), "--model", model_key,
               "--dataset", dataset_key] + extra
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit(f"[phase-b] {script} failed for {combo} / {arm}")

    summary = {"combo": combo, "arm": arm, "phase_a_run": ctx["run_id"],
               "run_seed": ctx["run_seed"], "arm_seed": ctx["seed"],
               "chosen_k": k, "arm_would_choose_k": arm_k,
               "epochs": epochs, "lr_scale": lr_scale,
               "hypotheses_selected": len(ids),
               "augmentation_rows": int(len(mine)),
               "augmentation_budget": budget,
               "budget_is_matched": arm in ("targeted", "random"),
               "checkpoint_is_published": bool(ctx.get("checkpoint_is_published")),
               "hypotheses_still_correct": still_right,
               "consistent_share": float(preds["consistent"].mean()),
               "tested_rows": int(len(preds)),
               "train_rows_original": int(len(original)),
               "train_rows_total": int(len(augmented)), **accuracy}
    # atomic: another arm finishing at the same moment reads this file to
    # decide whether it can seal, and must never see it half-written
    from common import atomic_io
    atomic_io.write_json(results / "arm_summary.json", summary)
    log("PHASE-B", f"arm summary -> {results / 'arm_summary.json'}",
        model_key, dataset_key)

    # ---- 7. release this arm's working data -----------------------------
    # Only now, and only on success: arm_summary.json is on disk, so this arm
    # is finished and everything under its runtime folder is dead weight.
    #
    # WHAT GOES: the augmented training copy, the filtered dataset copy, the
    # per-arm paraphrase copy, and the layer-wise encodings. The encodings
    # dominate the footprint - the representation bank is [n, L, dim] in fp16
    # and reaches tens of gigabytes on a large model - and their only two
    # consumers, compute_credibility.py and compute_layer_distances.py,
    # already ran above.
    #
    # WHAT STAYS: every results file. compare_arms reads results, never
    # runtime. The fine-tuned weights go too - see below.
    #
    # Deleting on FAILURE would destroy exactly what a post-mortem needs, so
    # this is unreachable unless the arm completed. A rerun does not depend on
    # it either: wipe_arm_workspace clears the folder on the way in.
    if keep_runtime:
        log("PHASE-B", f"runtime data kept at {runtime} (--keep-runtime)",
            model_key, dataset_key)
    else:
        freed = sum(f.stat().st_size for f in runtime.rglob("*") if f.is_file())
        shutil.rmtree(runtime, ignore_errors=True)
        log("CLEAN", f"released {freed / 1024**3:.2f} GB of working data for "
            f"{combo} / {arm} - weights and results kept, pass --keep-runtime "
            f"to retain it", model_key, dataset_key)
        # ...and this arm's own fine-tuned weights. They were kept so an arm
        # could be re-measured without retraining - but every number the
        # study uses is now sealed into the Phase B record at seal time, and a
        # rerun retrains from Phase A's checkpoint anyway (wipe_arm_workspace
        # clears the folder on the way in). On an 8B decoder they are ~15GB
        # per arm, 45GB per combination, and they sat on the home quota until
        # the next seed's Phase A. The seal reads prediction tables, never
        # weights, so releasing them here cannot affect it.
        weights = step1_results_dir(cfg) / "checkpoints"
        if weights.exists():
            w = sum(f.stat().st_size for f in weights.rglob("*") if f.is_file())
            shutil.rmtree(weights, ignore_errors=True)
            log("CLEAN", f"{w / 1024**3:.2f} GB of this arm's fine-tuned weights released",
                model_key, dataset_key)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--arm", required=True, choices=list(C.ARMS))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr-scale", type=float, default=0.2,
                        help="fraction of the tuned rate to continue at")
    parser.add_argument("--keep-runtime", action="store_true",
                        help="do NOT delete this arm's working data (augmented "
                             "training copy and layer encodings) after a "
                             "successful run - weights and results are kept "
                             "either way")
    args = parser.parse_args()
    run(args.model, args.dataset, args.arm, args.epochs, args.lr_scale,
        args.keep_runtime)