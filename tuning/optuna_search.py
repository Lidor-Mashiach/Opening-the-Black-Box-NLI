"""Optuna hyper-parameter search for one (model, dataset) combination.

OBJECTIVE (maximize)
    Validation accuracy of the fine-tuned NLI classifier - the exact quantity
    Step-1 cares about, measured with the same shared predict() used across
    the pipeline. Train/validation are seeded subsamples
    (tuning.train_subsample / tuning.val_subsample) so a full study fits a
    single week-long GPU job.

SEARCH SPACE (configs/base.yaml -> tuning.search_space, one entry per feature)
    learning_rate                float, log-uniform, per model class:
                                 1e-5 .. 6e-5 base / 3e-6 .. 2e-5 large
    warmup_ratio                 float, uniform 0.02 .. 0.20
    epochs                       int             2 .. 4
    weight_decay                 categorical [0.01, 0.1]
    label_smoothing_factor       categorical [0.0, 0.05, 0.1]
    gradient_accumulation_steps  categorical [1, 2] base / [1, 2, 4] large

    The PER-DEVICE batch size is fixed per model (VRAM-bound at seq 128); the
    EFFECTIVE batch is searched through gradient_accumulation_steps, which
    costs no extra VRAM. adam_beta2 / adam_epsilon / max_grad_norm are fixed
    per model as well. Every fixed value is recorded in the overlay alongside
    the searched ones, so the winning setup is self-contained: what the
    pipeline trains is exactly what this study scored.

STUDY IDENTITY
    A study is named <COMBO>__<space id>, where the space id fingerprints the
    resolved search space. A run therefore resumes a study only when it
    searches the same space; edit a range or an option list and the next run
    opens a new study inside the same sqlite file. Earlier studies stay on
    disk, and the best configurations found in them are re-enqueued as the new
    study's first trials (tuning.warm_start_trials), so a new space starts on
    proven ground instead of a cold random phase.

RESUME / CRASH SAFETY
    The study lives in sqlite (tuning/results/<COMBO>/optuna.db,
    load_if_exists=True). If the sbatch job crashes or is pre-empted, simply
    resubmit - finished trials are kept and the study continues from the next
    trial, never exceeding tuning.n_trials in total.

OUTPUT
    tuning/results/<COMBO>/optuna.db          the resumable study
    tuning/results/<COMBO>/best_params.yaml   best trial, human-readable
    tuning/results/<COMBO>/trials.csv         full trial history
    configs/tuned/<COMBO>.yaml                training overlay picked up
                                              automatically by load_config();
                                              To retrain with these values:
                                              delete the combination's
                                              results/checkpoints/ and rerun
                                              the pipeline.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

import numpy as np
import optuna
import torch
import yaml
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainerCallback,
                          TrainingArguments)

from common import data_loading, model_utils
from common.gpu import resolve_device
from common.logging_utils import log
from common.config_loader import CONFIGS_DIR, combo_name, load_config

RESULTS_ROOT = REPO_ROOT / "tuning" / "results"

# Ampere+ free speedup for the fp32 matmuls that remain under mixed precision.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _precision_flags(cfg):
    """Mixed-precision TrainingArguments flags from the config.

    training.fp16 = auto/on/off decides WHETHER to use mixed precision;
    training.amp = bf16 (default) / fp16 / fp32 decides the dtype.
    DeBERTa-large sets amp: fp32 - its attention masking does
    masked_fill(mask, finfo(dtype).min), which overflows under autocast in
    both bf16 and fp16, so full precision is the only stable choice there.
    """
    tr = cfg.get("training", {}) or {}
    on = tr.get("fp16", "auto")
    on = torch.cuda.is_available() if on == "auto" else bool(on)
    if not on:
        return {}
    amp = tr.get("amp", "bf16")
    if amp == "fp32":
        return {}
    if amp == "bf16" and torch.cuda.is_bf16_supported():
        return {"bf16": True}
    return {"fp16": True}   # explicit fp16, or bf16 asked for but unsupported


def _logits_to_preds(logits, labels):
    """Trainer preprocess_logits_for_metrics: reduce logits to class indices
    BEFORE they accumulate. Handles models (BART and other seq2seq heads) whose
    output is a TUPLE (logits, encoder_state, ...) - taking [0] avoids the
    'inhomogeneous array' crash - and keeps eval memory tiny (only int preds
    accumulate, not full logits), which also removes the eval-time OOM."""
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    return logits.argmax(dim=-1)


def _accuracy_metrics(eval_pred):
    """compute_metrics: plain accuracy. preds are already argmaxed by
    _logits_to_preds above."""
    preds, labels = eval_pred
    preds = np.asarray(preds)
    return {"accuracy": float((preds == np.asarray(labels)).mean())}


class _OptunaPruneCallback(TrainerCallback):
    """Report validation accuracy to Optuna each epoch and prune weak trials.

    Optuna's principle is untouched - the search still MAXIMISES validation
    accuracy and still writes any new best to the overlay - it just abandons a
    trial once its per-epoch accuracy is clearly below the running median,
    saving the rest of that trial's epochs. Also exposes the latest accuracy so
    the objective can return the final-epoch value without a second eval pass.

    The returned value is the accuracy after the LAST epoch, not the best epoch
    seen: the pipeline trains for exactly `epochs` and keeps the final model, so
    this is what the recorded score has to describe.
    """

    def __init__(self, trial):
        self.trial = trial
        self.last_accuracy = None
        self._step = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        acc = (metrics or {}).get("eval_accuracy")
        if acc is None:
            return
        self.last_accuracy = float(acc)
        self._step += 1
        self.trial.report(self.last_accuracy, step=self._step)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


class _CompleteTarget:
    """Stop once `target` trials have actually COMPLETED.

    Optuna's own n_trials counts ATTEMPTS - a trial the median pruner ends
    after one epoch consumes a slot exactly like one that ran to the end. On
    this project the pruner is aggressive by design, so a study could report
    "100 finished trials" while only 9 of them ever produced a value. TPE
    learns from completed trials alone, so that study had 9 data points, not
    100, and the log said otherwise.

    The budget is therefore counted in COMPLETED trials. Pruned trials are
    still valuable - they are how a bad region gets abandoned cheaply - they
    simply do not consume the budget that buys the search its evidence.

    `attempt_cap` is the backstop: a search space where nearly everything
    prunes could otherwise run forever, so attempts are bounded at a multiple
    of the target and the study stops with a clear message if it gets there.
    """

    def __init__(self, target, already_complete, attempt_cap):
        self.target = target
        self.complete = already_complete
        self.attempts = 0
        self.attempt_cap = attempt_cap

    def __call__(self, study, trial):
        self.attempts += 1
        if trial.state == optuna.trial.TrialState.COMPLETE:
            self.complete += 1
        if self.complete >= self.target:
            print(f"[tuning] {self.complete} COMPLETED trials reached "
                  f"(target {self.target}) - study finished")
            study.stop()
        elif self.attempts >= self.attempt_cap:
            print(f"[tuning] attempt cap of {self.attempt_cap} reached with "
                  f"only {self.complete}/{self.target} completed - almost "
                  f"everything is being pruned, which usually means the search "
                  f"space is mostly bad for this model. Stopping.")
            study.stop()


class _StudyPatience:
    """Stop the whole study after `patience` finished trials with no new best.

    This works at study level, where the median pruner works inside a single
    trial: the pruner shortens a trial that is behind its peers, this ends a
    study that has converged. The starting best is the accuracy already
    recorded in the overlay, so a study that cannot beat what is on disk gives
    the GPU back instead of exhausting its trial budget.

    The counter lives for one invocation: a resubmitted job starts it again
    from zero, which grants the resumed study a fresh patience budget.
    """

    def __init__(self, patience, best=None):
        self.patience = patience
        self.best = best
        self.stale = 0

    def __call__(self, study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
            return                       # pruned/failed: not evidence of staleness
        if self.best is None or trial.value > self.best:
            self.best, self.stale = trial.value, 0
            return
        self.stale += 1
        if self.patience and self.stale >= self.patience:
            print(f"[tuning] no improvement in {self.patience} trials - "
                  f"stopping the study early")
            study.stop()


def report_boundary_hits(study, space, model_key, dataset_key, tol=0.05):
    """Warn when the best trial sits ON a search-space edge.

    WHY THIS MATTERS. A best value pinned to the lowest or highest point a
    range allows is not an answer - it is the range refusing to go further.
    The published study hit this and only noticed afterwards: RoBERTa-large on
    SNLI selected K=50 in all five runs when 50 was the maximum offered, so its
    real optimum may lie beyond and nobody knows. The same trap applies to
    every continuous hyperparameter here.

    A float is called boundary-pinned when it lands within `tol` of an edge on
    the scale it was searched on - log distance for a log-uniform range, plain
    distance otherwise - because a learning rate of 3.1e-6 in a range starting
    at 3.0e-6 is against the wall even though the arithmetic difference looks
    tiny. A categorical is pinned when it picks the first or last option.

    This only REPORTS. Widening a range mid-study would invalidate the trials
    already collected under the old one, so the decision stays with the
    researcher and the evidence is put in the log where it cannot be missed.
    """
    import math
    try:
        best = study.best_trial
    except ValueError:
        return []                                   # no completed trial yet

    hits = []
    for name, value in best.params.items():
        spec = (space.get(name) or {})
        if isinstance(spec, dict) and set(spec) & {"low", "high"}:
            spec = spec
        elif isinstance(spec, dict):
            spec = spec.get(_model_class(model_key), spec)
        if isinstance(spec, dict) and "low" in spec:
            lo, hi = float(spec["low"]), float(spec["high"])
            if spec.get("log"):
                if value <= 0 or lo <= 0:
                    continue
                span = math.log(hi) - math.log(lo)
                d_lo = (math.log(value) - math.log(lo)) / span if span else 0
                d_hi = (math.log(hi) - math.log(value)) / span if span else 0
            else:
                span = hi - lo
                d_lo = (value - lo) / span if span else 0
                d_hi = (hi - value) / span if span else 0
            if d_lo <= tol:
                hits.append((name, value, "LOW", lo, hi))
            elif d_hi <= tol:
                hits.append((name, value, "HIGH", lo, hi))
        elif isinstance(spec, (list, tuple)) and len(spec) > 1:
            if value == spec[0]:
                hits.append((name, value, "LOW", spec[0], spec[-1]))
            elif value == spec[-1]:
                hits.append((name, value, "HIGH", spec[0], spec[-1]))

    if hits:
        print()
        print("=" * 74)
        print(f"[tuning] BOUNDARY WARNING - {model_key} x {dataset_key}")
        print("=" * 74)
        print(f"  The best trial (accuracy {best.value:.4f}) sits on the edge of")
        print(f"  the search space for {len(hits)} hyperparameter(s). The optimum")
        print(f"  may lie OUTSIDE the range that was searched:")
        for name, value, side, lo, hi in hits:
            print(f"    {name:28} = {value!r}")
            print(f"    {'':28}   at the {side} edge of [{lo}, {hi}]")
        print()
        print("  To act on this, widen the range in configs/base.yaml under")
        print("  tuning.search_space and re-run. That opens a NEW study, because")
        print("  the space fingerprint changes - the existing trials are kept and")
        print("  the best of them are re-enqueued as warm-start points.")
        print("=" * 74)
        print()
    else:
        print(f"[tuning] no hyperparameter of the best trial is on a search-space "
              f"edge - the ranges contain the optimum")
    return hits


def _subsample(ds, n, seed):
    if n is None or len(ds) <= n:
        return ds
    return ds.shuffle(seed=seed).select(range(n))


def _model_class(model_key):
    """'base_models' or 'large_models' - which per-class branch of the search
    space (learning_rate, gradient_accumulation_steps) applies to this MODEL.

    CRITICAL: decided from the model's OWN default batch (base+model configs
    only), never from the fully merged cfg - a tuned overlay carries a
    batch_size of its own, and reading THAT would let a written overlay flip
    the search to the other model class on a re-tuning run.
    """
    cfg = load_config(model_key)
    # A decoder is identified by its pooling, not by its batch size. Batch size
    # is a memory decision and can change; `pooling: eos` is the architectural
    # fact - it is the only position that has attended to both premise and
    # hypothesis under a causal mask - and it is exactly the set of models that
    # needs its own learning-rate range.
    if cfg.get("pooling") == "eos":
        return "decoder_models"
    return ("base_models"
            if cfg["training"]["batch_size"] >= 32
            else "large_models")


def _static_training(model_key):
    """Training values that are FIXED, never searched - read from the base+model
    configs only, for exactly the same reason as _model_class above."""
    tr = load_config(model_key)["training"]
    return {
        "batch_size": int(tr["batch_size"]),
        "adam_beta2": float(tr.get("adam_beta2", 0.999)),
        "adam_epsilon": float(tr.get("adam_epsilon", 1.0e-8)),
        "max_grad_norm": float(tr.get("max_grad_norm", 1.0)),
    }


def _space(cfg, model_class):
    """Today's search space, resolved for this model class:
        float -> (low, high, log)     int -> (low, high)     cat -> [options]

    The sampler, the warm-start seeding and the study fingerprint all read this
    one definition, so they can never disagree about what is searchable.
    """
    s = cfg["tuning"]["search_space"]
    lr = s["learning_rate"][model_class]
    return {
        "learning_rate": ("float", (float(lr["low"]), float(lr["high"]),
                                    bool(lr.get("log", False)))),
        "warmup_ratio": ("float", (float(s["warmup_ratio"]["low"]),
                                   float(s["warmup_ratio"]["high"]), False)),
        "epochs": ("int", (int(s["epochs"]["low"]), int(s["epochs"]["high"]))),
        "weight_decay": ("cat", [float(x) for x in s["weight_decay"]]),
        "label_smoothing_factor": ("cat",
                                   [float(x) for x in s["label_smoothing_factor"]]),
        "gradient_accumulation_steps": (
            "cat", [int(x) for x in s["gradient_accumulation_steps"][model_class]]),
    }


def _space_id(space):
    """Short stable fingerprint of the resolved search space.

    It becomes part of the Optuna study name, so a study is only ever resumed
    by a run that searches the SAME space. Edit a range or an option list and
    the next run opens a new study inside the same sqlite file: the sampler
    never meets a stored trial whose distribution disagrees with the one being
    suggested, and the trial budget applies to the new space alone.
    """
    payload = json.dumps(space, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]


def _suggest_params(trial, space):
    """Draw one configuration from the resolved search space."""
    out = {}
    for name, (kind, spec) in space.items():
        if kind == "float":
            low, high, log = spec
            out[name] = trial.suggest_float(name, low, high, log=log)
        elif kind == "int":
            out[name] = trial.suggest_int(name, spec[0], spec[1])
        else:
            out[name] = trial.suggest_categorical(name, spec)
    return out


def _seed_params(params, space):
    """The part of a known configuration that fits the current search space.

    Partial is deliberate: a configuration recorded under a different set of
    features still warm-starts today's study - Optuna fixes the keys passed
    here and samples the rest, so TPE explores AROUND a proven point instead of
    from zero. Values that fall outside a current range, and features that are
    no longer searched, are dropped rather than raising.
    """
    seed = {}
    for name, (kind, spec) in space.items():
        if not params or name not in params:
            continue
        value = params[name]
        try:
            if kind == "float" and spec[0] <= float(value) <= spec[1]:
                seed[name] = float(value)
            elif kind == "int" and spec[0] <= int(value) <= spec[1]:
                seed[name] = int(value)
            elif kind == "cat" and value in spec:
                seed[name] = value
        except (TypeError, ValueError):
            continue
    return seed


def _prior_best_points(storage, combo, space, exclude, limit):
    """Warm-start points harvested from earlier studies of this combination.

    Every study of a combination shares one sqlite file, named
    <COMBO>__<space id>. A study opening on a new space starts with an empty
    TPE model, so the configurations already proven for this combination are
    re-enqueued as its first trials and the search resumes on known-good
    ground. Each point passes through _seed_params, so only what fits today's
    space is carried over. The harvest is best-effort: a storage that cannot be
    read simply yields nothing and the study starts from the overlay alone.
    """
    if limit <= 0:
        return []
    scored = []
    try:
        summaries = optuna.get_all_study_summaries(storage)
    except Exception:
        return []
    for summary in summaries:
        name = summary.study_name
        if name == exclude:
            continue
        if name != combo and not name.startswith(f"{combo}__"):
            continue
        try:
            trials = optuna.load_study(study_name=name, storage=storage).trials
        except Exception:
            continue
        for trial in trials:
            if (trial.state == optuna.trial.TrialState.COMPLETE
                    and trial.value is not None):
                scored.append((float(trial.value), trial.params))
    scored.sort(key=lambda item: item[0], reverse=True)
    points = []
    for _, params in scored:
        point = _seed_params(params, space)
        if point and point not in points:
            points.append(point)
        if len(points) >= limit:
            break
    return points


def _existing_tuned(tuned_path):
    """(best accuracy, best params) already recorded in configs/tuned/<COMBO>.yaml.

    Prefers the explicit tuned_meta.validation_accuracy field; falls back to
    parsing the header comment ('# validation accuracy 0.9204'). Returns
    (None, None) when the file does not exist; (None, params) when it exists
    but no accuracy is readable.
    """
    if not tuned_path.exists():
        return None, None
    text = tuned_path.read_text()
    data = yaml.safe_load(text) or {}
    params = data.get("training") or None
    acc = (data.get("tuned_meta") or {}).get("validation_accuracy")
    if acc is None:
        import re
        match = re.search(r"validation accuracy\s+([0-9]*\.?[0-9]+)", text)
        acc = float(match.group(1)) if match else None
    return (float(acc) if acc is not None else None), params


def run_study(model_key, dataset_key, n_trials=None):
    cfg = load_config(model_key, dataset_key)
    combo = combo_name(cfg)
    results_dir = RESULTS_ROOT / combo
    results_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(f"Optuna study {combo}")

    # data prepared ONCE, reused by every trial
    train = _subsample(data_loading.load_nli(cfg, "train"),
                       cfg["tuning"]["train_subsample"], cfg["seed"])
    val = _subsample(data_loading.load_nli(cfg, "validation"),
                     cfg["tuning"]["val_subsample"], cfg["seed"] + 1)
    print(f"[tuning] train subsample: {len(train)}, validation subsample: {len(val)}")

    backbone = str(model_utils.ensure_raw_backbone(cfg))   # into Models/raw/<MODEL>/
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    # This was the ONE model-loading path in the project that did not go
    # through the tokenizer policy, and decoders fail immediately without it:
    # Mistral ships no pad token, and EOS pooling needs right padding.
    model_utils.apply_tokenizer_policy(tokenizer, cfg)

    def tokenize(batch):
        # Padding happens later in DataCollatorWithPadding, so only the pair
        # boundary matters here. A decoder tokenizer has no pair template, so
        # its separator comes from the model config.
        separator = (cfg.get("tokenizer") or {}).get("pair_separator")
        if separator:
            joined = [f"{p}{separator}{h}" for p, h
                      in zip(batch["premise"], batch["hypothesis"])]
            return tokenizer(joined, truncation=True,
                             max_length=cfg["training"]["max_seq_len"])
        return tokenizer(batch["premise"], batch["hypothesis"], truncation=True,
                         max_length=cfg["training"]["max_seq_len"])

    def _keep_label(ds):
        return [c for c in ds.column_names if c != "label"]

    tokenized_train = train.map(tokenize, batched=True,
                                remove_columns=_keep_label(train))
    tokenized_val = val.map(tokenize, batched=True,
                            remove_columns=_keep_label(val))
    collator = DataCollatorWithPadding(tokenizer)

    tuned_dir = CONFIGS_DIR / "tuned"
    tuned_path = tuned_dir / f"{combo}.yaml"

    model_class = _model_class(model_key)
    static = _static_training(model_key)
    space = _space(cfg, model_class)
    storage = f"sqlite:///{results_dir / 'optuna.db'}"
    study_name = f"{combo}__{_space_id(space)}"

    # ---- startup check: what does configs/tuned/ already hold? ----------
    # A study may open on a space it has never searched before, or its sqlite
    # study may be resumed; the progress already banked in the tuned yaml must
    # never be lost either way:
    #   * the recorded best accuracy becomes the write floor - the overlay is
    #     only overwritten by a STRICT improvement;
    #   * the recorded best params are enqueued as the fresh study's first
    #     trial, so the search resumes FROM the known optimum, not from zero.
    # The floor is meaningful because the objective never moves: same seeded
    # train/validation subsamples, same seed, same metric.
    prev_accuracy, prev_params = _existing_tuned(tuned_path)
    if prev_params is not None:
        if prev_accuracy is not None:
            log("SELECT-K", f"existing tuned config found "
                f"({tuned_path.relative_to(REPO_ROOT)}) with validation "
                f"accuracy {prev_accuracy:.4f} - it will only be overwritten "
                f"by a strict improvement", model_key, dataset_key)
        else:
            log("WARN", f"existing tuned config found but its accuracy is "
                f"unreadable - treating it as the baseline to beat is not "
                f"possible; new bests will overwrite it", model_key, dataset_key)
    best_written = prev_accuracy      # the floor every write must beat

    def write_tuned_overlay(params, accuracy, n_done):
        """Persist the best hyper-parameters to the exact file train reads.
        Called the moment a new best appears, so a preempted job (golden
        ticket) always leaves the best-so-far already in place - no
        checkpoints needed. The block written is the COMPLETE effective
        training setup, searched and fixed values alike, so what the pipeline
        trains is exactly what scored here. GUARD: never downgrade an existing
        tuned config - a new study's early 'best' must not clobber a better
        past result."""
        nonlocal best_written
        if best_written is not None and accuracy <= best_written:
            log("SELECT-K", f"best of THIS study ({accuracy:.4f}) does not beat "
                f"the tuned config already on disk ({best_written:.4f}) - "
                f"keeping the existing overlay", model_key, dataset_key)
            return
        accum = int(params["gradient_accumulation_steps"])
        tuned_dir.mkdir(parents=True, exist_ok=True)
        overlay = {"training": {
            "learning_rate": float(params["learning_rate"]),
            "batch_size": static["batch_size"],
            "gradient_accumulation_steps": accum,
            "epochs": int(params["epochs"]),
            "weight_decay": float(params["weight_decay"]),
            "warmup_ratio": float(params["warmup_ratio"]),
            "label_smoothing_factor": float(params["label_smoothing_factor"]),
            "adam_beta2": static["adam_beta2"],
            "adam_epsilon": static["adam_epsilon"],
            "max_grad_norm": static["max_grad_norm"],
        }, "tuned_meta": {
            "validation_accuracy": float(accuracy),
            "finished_trials": int(n_done),
            "effective_batch_size": static["batch_size"] * accum,
            "study": study_name,
        }}
        tmp = tuned_path.with_suffix(".yaml.tmp")
        with open(tmp, "w") as f:
            f.write(f"# Written by tuning/run_tuning.py (Optuna) - best so far "
                    f"after {n_done} trial(s),\n# validation accuracy "
                    f"{accuracy:.4f}. Read automatically by load_config().\n"
                    f"# Updated live on every improvement, so an interrupted "
                    f"study always leaves the best here.\n"
                    f"# tuned_meta records the score this overlay achieved - a "
                    f"rerun study only overwrites on a strict improvement.\n")
            yaml.safe_dump(overlay, f, sort_keys=False)
        tmp.replace(tuned_path)     # atomic
        best_written = float(accuracy)

    def on_new_best(study, trial):
        if study.best_trial.number == trial.number:
            n_done = len([x for x in study.trials if x.state.is_finished()])
            write_tuned_overlay(trial.params, trial.value, n_done)
            log("SELECT-K", f"new best of this study: validation accuracy "
                f"{trial.value:.4f}", model_key, dataset_key)

    # Evaluation is forward-only (no gradients / optimizer state), so it packs a
    # far larger batch than training. On a 24GB rtx_3090 even eval batch 512
    # peaks ~13-14GB ON TOP of the resident training state - big margin. 16x the
    # train batch (=> 256 for the large models, 512 for BERT-base) makes the
    # per-epoch validation pass that runs EVERY trial much faster, and is
    # capped so it never risks OOM. This does NOT touch the tuned search space -
    # eval batch is pure throughput, not a hyper-parameter.
    eval_batch = min(16 * max(static["batch_size"], 8), 512)

    def objective(trial):
        params = _suggest_params(trial, space)
        effective = static["batch_size"] * params["gradient_accumulation_steps"]
        print(f"[tuning] trial {trial.number}: {params} "
              f"(effective batch {effective})")
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                backbone, num_labels=model_utils.NUM_LABELS,
                **model_utils.dtype_kwargs(cfg),
                **model_utils.attention_kwargs(cfg)).to(device)
        except (ValueError, ImportError):
            model = AutoModelForSequenceClassification.from_pretrained(
                backbone, num_labels=model_utils.NUM_LABELS,
                **model_utils.dtype_kwargs(cfg)).to(device)
        if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
            model.config.pad_token_id = tokenizer.pad_token_id
        args = TrainingArguments(
            optim=model_utils.optimizer_name(cfg),
            output_dir=str(results_dir / "trial_tmp"),
            num_train_epochs=params["epochs"],
            per_device_train_batch_size=static["batch_size"],
            gradient_accumulation_steps=params["gradient_accumulation_steps"],
            per_device_eval_batch_size=eval_batch,
            learning_rate=params["learning_rate"],
            weight_decay=params["weight_decay"],
            warmup_ratio=params["warmup_ratio"],
            label_smoothing_factor=params["label_smoothing_factor"],
            adam_beta2=static["adam_beta2"],
            adam_epsilon=static["adam_epsilon"],
            max_grad_norm=static["max_grad_norm"],
            seed=cfg["seed"],
            save_strategy="no",
            eval_strategy="epoch",              # per-epoch accuracy -> enables pruning
            logging_steps=200,
            dataloader_num_workers=4,           # feed the GPU without input-pipeline stalls
            dataloader_pin_memory=True,
            report_to=[],
            **_precision_flags(cfg),            # bf16 (default) / fp32 (DeBERTa) / fp16
        )
        prune_cb = _OptunaPruneCallback(trial)
        trainer = Trainer(model=model, args=args, train_dataset=tokenized_train,
                          eval_dataset=tokenized_val, data_collator=collator,
                          compute_metrics=_accuracy_metrics,
                          preprocess_logits_for_metrics=_logits_to_preds,
                          callbacks=[prune_cb])
        try:
            trainer.train()
            accuracy = (prune_cb.last_accuracy if prune_cb.last_accuracy is not None
                        else float(trainer.evaluate().get("eval_accuracy", 0.0)))
            print(f"[tuning] trial {trial.number}: validation accuracy = {accuracy:.4f}")
            return accuracy
        finally:
            del model, trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    study = optuna.create_study(
        study_name=study_name, direction="maximize",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=int(cfg["tuning"]["pruner"]["n_startup_trials"]),
            n_warmup_steps=int(cfg["tuning"]["pruner"]["n_warmup_steps"])))
    target = n_trials if n_trials is not None else cfg["tuning"]["n_trials"]
    # The budget is COMPLETED trials. Pruned and failed trials are reported
    # separately because they are not evidence TPE can learn from - a study
    # with 100 attempts and 9 completions has 9 data points, and counting the
    # attempts would end it while it was still nearly blind.
    by_state = {}
    for x in study.trials:
        by_state[x.state.name] = by_state.get(x.state.name, 0) + 1
    finished = by_state.get("COMPLETE", 0)
    remaining = max(0, target - finished)
    print(f"[tuning] study '{study_name}': {finished} COMPLETED of target "
          f"{target}, {remaining} still needed")
    print(f"[tuning] all trial states so far: {by_state}")
    if by_state.get("PRUNED", 0) > finished:
        print(f"[tuning] note: {by_state['PRUNED']} trials were pruned against "
              f"{finished} completed - the pruner is doing most of the work, "
              f"which is expected but means the search learns slowly")

    # A study that has never run yet starts from everything already proven for
    # this combination: the tuned overlay's own parameters first, then the best
    # configurations recorded in earlier studies of the same combination. TPE
    # explores AROUND those points rather than rediscovering them.
    if finished == 0 and remaining:
        seeds = []
        from_overlay = _seed_params(prev_params, space)
        if from_overlay:
            seeds.append(from_overlay)
        for point in _prior_best_points(
                storage, combo, space, study_name,
                int(cfg["tuning"].get("warm_start_trials", 0) or 0)):
            if point not in seeds:
                seeds.append(point)
        for point in seeds[:remaining]:
            study.enqueue_trial(point)
        if seeds:
            log("SELECT-K", f"new study seeded with {len(seeds)} known-good "
                f"configuration(s) enqueued as its first trial(s): {seeds}",
                model_key, dataset_key)
        else:
            log("WARN", f"nothing already recorded for this combination fits "
                f"the current search space - the study starts unseeded",
                model_key, dataset_key)

    if remaining:
        patience = _StudyPatience(cfg["tuning"].get("patience"), prev_accuracy)
        cap_mult = int(cfg["tuning"].get("attempt_cap_multiplier", 5) or 5)
        stopper = _CompleteTarget(target, finished, remaining * cap_mult)
        # n_trials is the attempt backstop; _CompleteTarget is what actually
        # ends the study, on COMPLETED trials
        study.optimize(objective, n_trials=remaining * cap_mult,
                       callbacks=[on_new_best, patience, stopper])

    best = study.best_trial
    print(f"[tuning] BEST: accuracy {best.value:.4f} with {best.params}")
    boundary = report_boundary_hits(study, space, model_key, dataset_key)

    with open(results_dir / "best_params.yaml", "w") as f:
        yaml.safe_dump({"model": model_key, "dataset": dataset_key,
                        "study": study_name,
                        "best_validation_accuracy": float(best.value),
                        "best_params": best.params,
                        # a non-empty list means the optimum may lie outside
                        # the range that was searched - see the log for detail
                        "boundary_hits": [
                            {"param": n, "value": v, "edge": s,
                             "range": [lo, hi]}
                            for n, v, s, lo, hi in boundary]}, f, sort_keys=False)
    study.trials_dataframe().to_csv(results_dir / "trials.csv", index=False)

    # the overlay is already on disk (written live by on_new_best); make sure
    # it reflects the final best even if the very first trial was the best.
    n_done = len([x for x in study.trials if x.state.is_finished()])
    write_tuned_overlay(best.params, best.value, n_done)
    log("SELECT-K", f"tuning complete - best overlay at "
        f"{tuned_path.relative_to(REPO_ROOT)} (validation accuracy "
        f"{best.value:.4f})", model_key, dataset_key)
    return best