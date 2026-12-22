# 🔩 Configuration

This folder holds the settings the pipeline runs with. Scripts read the YAML
files through `load_config()` in
[`Research-Pipeline/common/config_loader.py`](../Research-Pipeline/common/config_loader.py),
and the seed registry, `seeds.json`, through
[`seed_registry.py`](../Research-Pipeline/common/seed_registry.py).

The files hold no weights. A model file names the backbone to download
(`hf_backbone`) and sets how that model is trained and encoded. A dataset file
names the corpus, its folder and its splits.

---

## 🧩 How the Files Merge

### 🔗 Merge Order

`load_config(model_key, dataset_key)` reads four layers in this order. A later
layer overrides an earlier one, and nested keys merge key by key:

```
base.yaml  ->  models/<MODEL>.yaml  ->  datasets/<DATASET>.yaml  ->  tuned/<MODEL>__<DATASET>.yaml
```

### 🪛 The Tuned Overlay

Optuna writes the last layer ([`tuning/`](../tuning/README.md)), one file for
each combination that trains locally. Seventeen overlays hold every training
hyperparameter of their combination, the searched values together with the
ones fixed per model, plus a `tuned_meta` entry with the validation accuracy
and the study that produced it.

The two RoBERTa-large overlays, SNLI and ANLI, come from an earlier study of
each combination. They hold the five values that study searched: learning
rate, batch size, epochs, weight decay and warmup ratio. The research notes
cover this in
[The Search Rule](../RESEARCH_NOTES.md#-the-search-rule).

Training keys an overlay does not hold, such as `optimizer` and `amp`, keep
their base or model-file values. Training refuses to start for a combination
that has no overlay.

### 🌱 The Run Seed

The `seed` in `base.yaml` is a default. `run_pipeline.py` takes the run seed
from `seeds.json` and passes it to every step through the `NLI_SEED`
environment variable, which overrides it.

---

## 📁 Files

| File | Holds |
|------|-------|
| `base.yaml` | Default seed, label convention, DkNN settings (K = 75, validation share, query buffer and GPU tile sizes), bank sampling cap, training defaults, encoding settings, Optuna search space and study controls |
| `seeds.json` | The five research seeds, in order. Each run takes the first seed its combination has no record for. Append only: reordering would make finished seeds look pending, and editing a seed would orphan its records |
| `models/<MODEL>.yaml` | One file per model, see [Models](#-models) |
| `datasets/SNLI.yaml` | `hf_id`, folder and split mapping. Rows without a gold label are dropped at load time |
| `datasets/MNLI.yaml` | `hf_id`, folder and split mapping. The official test labels are private, so matched dev serves as validation and mismatched dev as test. Rows without a gold label are dropped at load time |
| `datasets/ANLI.yaml` | `hf_id`, folder and split mapping. Rounds r1 to r3 are concatenated into one dataset, with a `round` column kept |
| `tuned/<MODEL>__<DATASET>.yaml` | The Optuna overlay, one for each of the 19 combinations that train locally. Written by `tuning/run_tuning.py` |

> The paraphrase and augmentation bank settings live in
> [`paraphrase_config.yaml`](../setup-files/Paraphrase-Generator/paraphrase_config.yaml).
> The banks are built once, before the pipeline runs, and the pipeline only
> reads them.

---

## 🧬 Models

### 📋 Model Files

| Model | `hf_backbone` | Pooling | Model-specific settings |
|-------|---------------|---------|-------------------------|
| **BERT-base** | `bert-base-uncased` | `cls` | Base defaults only |
| **RoBERTa-large** | `roberta-large` | `cls` | Batch 16, learning rate 1e-5, `adam_beta2: 0.98`, published MNLI checkpoint |
| **DeBERTa-large** | `microsoft/deberta-large` (v1) | `cls` | Batch 16, learning rate 1e-5, `amp: fp32`, published MNLI checkpoint |
| **DeBERTa-xlarge** | `microsoft/deberta-xlarge` (v1) | `cls` | Batch 8 with accumulation 2, learning rate 5e-6, `amp: fp32` |
| **ModernBERT-large** | `answerdotai/ModernBERT-large` | `cls` | Batch 16, learning rate 1e-5, `amp: bf16` |
| **Qwen3-8B-Base** | `Qwen/Qwen3-8B-Base` | `eos` | Batch 4 with accumulation 4, learning rate 1e-5, `amp: bf16`, Adafactor, SDPA attention, sequence length 256, `tokenizer` block, encoding batch 64 |
| **Mistral-7B-v0.3** | `mistralai/Mistral-7B-v0.3` | `eos` | Same as Qwen3-8B-Base, with `pad_token: unk` in place of `eos` |

### 📌 Notes on the Model Files

- **Starting values.** Batch size and learning rate in a model file are
  starting values. The tuned overlay overrides them for every combination that
  trains locally.
- **fp32 for DeBERTa v1.** Its attention masking overflows under autocast in
  both bf16 and fp16, so both DeBERTa models train in fp32.
- **Decoder pooling.** Under a causal mask the last token is the only position
  that has attended to both premise and hypothesis, so the decoders pool it.
  Their `tokenizer` block sets a pair separator, a pad token and right
  padding. Last-token pooling finds that position through the attention mask,
  which works only under right padding.
- **The `slurm` block.** Four model files record the cluster resources their
  jobs requested. No script in this repository reads it.

---

## 📦 Published Checkpoints

A model file can declare `nli_checkpoints: {<DATASET>: <hub id>}`, a published
checkpoint fine-tuned on that dataset. That combination then skips training.

### 🔖 Which Combinations Use One

A published checkpoint is used only when it meets three criteria:

1. It is trained close to the state of the art for that corpus.
2. It was fine-tuned on that single corpus, with no other NLI data mixed in.
3. No public report questions its reliability.

Two combinations use one. Both checkpoints are official releases of the
organization that pretrained the backbone:

| Combination | Checkpoint | Publisher (official HF org) | Reported MNLI dev accuracy | Source |
|-------------|------------|-----------------------------|----------------------------|--------|
| RoBERTa-large x MNLI | `FacebookAI/roberta-large-mnli` | FacebookAI (Meta) | 90.2 | https://huggingface.co/FacebookAI/roberta-large-mnli |
| DeBERTa-large x MNLI | `microsoft/deberta-large-mnli` | Microsoft | 91.3 / 91.1 (matched / mismatched) | https://huggingface.co/microsoft/deberta-large-mnli |

The other 19 combinations train locally in Step-1. The research notes cover
the selection in
[Published Checkpoints and In-Project Training](../RESEARCH_NOTES.md#-published-checkpoints-and-in-project-training).

### 🔄 How a Declared Checkpoint Is Loaded

- `resolve_checkpoint()` prefers a local Step-1 checkpoint and falls back to
  the declared one.
- The weights are downloaded once into
  `Models/finetuned/<MODEL>__<DATASET>/` and loaded from there on every later
  run, so Phase A never contacts Hugging Face again.
  `setup-files/prefetch_models.py` can fetch them ahead of time.
- Predictions are remapped to the dataset label convention through the
  checkpoint's `id2label`.
- Step-1 still runs the checkpoint over the train split to build the
  combination's correct-only subset, the same filter every combination goes
  through.
- These combinations have no Optuna study and no tuned overlay, since a
  fine-tuned checkpoint has no training hyperparameters left to search.

---

## ➕ Adding a Model or Dataset

### 🧬 A New Model

Add `models/<MODEL>.yaml`. The runners list `models/*.yaml` through
`list_model_keys()`, so the new file is found automatically. Each of its
combinations then needs:

1. A Step-1 folder,
   `Research-Pipeline/PhaseA/Step-1_Train-Filter-Encode/<MODEL>__<DATASET>/`,
   copied from an existing one with the model and dataset names replaced in
   its scripts. `run_step1.py` stops when the folder is missing.
2. An Optuna study, unless the model file declares a published checkpoint for
   that dataset.

### 📚 A New Dataset

Add `datasets/<DATASET>.yaml`, which `list_dataset_keys()` finds the same way.
Four scripts also name the three datasets and their folders in code, and need
the new one added:

| Script | Where |
|--------|-------|
| `setup-files/Paraphrase-Generator/generate_paraphrases.py` | `DATASETS` |
| `setup-files/Paraphrase-Generator/verify_bank_uniqueness.py` | `DATASET_DIRS` |
| `Research-Pipeline/PhaseB/common/phaseb_context.py` | `dataset_dirs` |
| `Research-Pipeline/PhaseB/Step-1_Arm-Budget/compute_arm_budget.py` | `--dataset` choices |

Then download the dataset and build its paraphrase and augmentation banks as
[`setup-files/`](../setup-files/README.md) describes. `run_pipeline.py`
refuses to start while the raw splits or the paraphrase bank are missing.
Each new combination then needs a Step-1 folder and an Optuna study, as for a
new model.

### 🔍 Reading a Merged Config

From inside `Research-Pipeline/`:

```python
from common.config_loader import load_config
cfg = load_config("Qwen3-8B-Base", "MNLI")
cfg["dknn"]["k_values"]           # [75]                     (base)
cfg["pooling"]                    # 'eos'                    (model file)
cfg["encoding"]["batch_size"]     # 64                       (model file, base says 256)
cfg["splits"]["test"]             # 'validation_mismatched'  (dataset file)
cfg["training"]["epochs"]         # 2                        (tuned overlay, base says 3)
cfg["training"]["optimizer"]      # 'adafactor'              (model file, kept under the overlay)
```
