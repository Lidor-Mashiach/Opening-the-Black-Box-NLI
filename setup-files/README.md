# 🔌 setup-files: Preparing a Machine

The one-time setup of a machine: the Python environment, the raw datasets and
the models. [`main-setup.py`](../main-setup.py), in the repository root, runs
the three steps in order, and each script also runs on its own. The research
itself is described in [`README.md`](../README.md) and
[`RESEARCH_NOTES.md`](../RESEARCH_NOTES.md).

---

## 🪜 The Order at a Glance

| # | What | Command | When |
|---|------|---------|------|
| 1 | The environment, the raw datasets and the models | `python main-setup.py` | once per machine |
| 2 | The paraphrase banks | download from Hugging Face (see below) | once per machine |
| 3 | Optuna tuning | optional, the tuned values are already in `configs/tuned/` | only to tune again |
| 4 | Phase A, per combination and seed | `python Research-Pipeline/run_pipeline.py --models <MODEL> --datasets <DATASET>` | until every seed is recorded |
| 5 | Phase B, per qualifying seed | the steps in [Running a Seed](../Research-Pipeline/PhaseB/README.md#-running-a-seed) | after each Phase A seed |
| 6 | The tables across seeds | `python Research-Pipeline/PhaseA/Step-4_Consistency-and-Diagnosis/aggregate_seeds.py` | once every record exists |

Create and activate a dedicated conda environment first. `main-setup.py`
refuses to run with none active or with `base`:

```bash
conda create -n nlu_env python=3.13
conda activate nlu_env
python main-setup.py                         # all three steps
python main-setup.py --skip environment      # all but one
python main-setup.py --only datasets models  # only these
python main-setup.py --list                  # the steps
```

The study ran with Python 3.13 and the package versions listed in
[Compute and Software](../RESEARCH_NOTES.md#-compute-and-software).
[`requirements.txt`](requirements.txt) gives the minimum versions.

---

## 📂 What Lives Here

```
setup-files/
+-- setup_env.py             the environment: torch build, dependencies, checks
+-- requirements.txt         the dependencies setup_env.py installs
+-- download_datasets.py     SNLI, MNLI and ANLI into Datasets/<dataset>/raw/
+-- prefetch_models.py       the backbones and the published checkpoints into Models/
+-- Paraphrase-Generator/    builds the evaluation and augmentation banks
```

---

## 🐍 setup_env.py: The Environment

Run inside an existing conda or venv environment. It deletes nothing, and it is
safe to run again.

1. Detects the OS, the Python version, any NVIDIA GPU and the CUDA version its
   driver supports.
2. Checks the installed torch. With a GPU and a missing or CPU-only torch, it
   finds the CUDA wheel indexes that download.pytorch.org currently serves,
   keeps those the driver supports, and tries them newest first with
   `pip --dry-run`. Only when one has a wheel for this Python and OS does it
   replace torch, so a failed attempt never leaves the environment without one.
   `--cpu-only` skips the GPU handling, and installs the plain build only if
   torch is missing.
3. Installs the rest of `requirements.txt`.
4. Checks that every core library actually imports. On Windows, when Smart App
   Control blocks a DLL, it tries `Unblock-File` and prints which setting to
   change.
5. Prints the `[DEVICE]` verdict and runs the metric sanity check,
   [`eval_metrics/sanity_check.py`](../eval_metrics/sanity_check.py).

Do not install `requirements.txt` with pip by hand: pip treats an installed
CPU-only torch as satisfied and keeps it.

---

## 📥 download_datasets.py: The Raw Datasets

| Dataset | Hugging Face id | Published by |
|---------|-----------------|--------------|
| SNLI | `stanfordnlp/snli` | the Stanford NLP Group |
| MNLI | `nyu-mll/multi_nli` | the NYU Machine Learning for Language lab |
| ANLI | `facebook/anli` | Facebook AI Research |

It loads each split with the pipeline's own loader, drops pairs without a gold
label, concatenates ANLI's rounds, adds `pair_id`, and writes `train.parquet`,
`validation.parquet` and `test.parquet` to `Datasets/<dataset>/raw/`. A dataset
whose three files are already there is skipped. `--datasets SNLI,ANLI` limits
it. `run_pipeline.py` runs it by itself for any dataset with a missing split.
More in [`Datasets/`](../Datasets/README.md).

---

## 🧠 prefetch_models.py: The Models

Optional. It downloads every backbone into `Models/raw/<MODEL>/` and the two
published checkpoints into `Models/finetuned/<MODEL>__<DATASET>/`, skipping
anything already there. Without it, every job downloads what it needs on first
use, the same way:

| Model | Backbone | Published checkpoint |
|-------|----------|----------------------|
| BERT-base | `bert-base-uncased` | |
| RoBERTa-large | `roberta-large` | MNLI: `FacebookAI/roberta-large-mnli` |
| DeBERTa-large | `microsoft/deberta-large` | MNLI: `microsoft/deberta-large-mnli` |
| DeBERTa-xlarge | `microsoft/deberta-xlarge` | |
| ModernBERT-large | `answerdotai/ModernBERT-large` | |
| Mistral-7B-v0.3 | `mistralai/Mistral-7B-v0.3` | |
| Qwen3-8B-Base | `Qwen/Qwen3-8B-Base` | |

The backbones are pretrained language models with no NLI head. Step-1 adds a
three-way head and fine-tunes each one on each dataset, except the two cells
with a published checkpoint, which are used as they are. Downloads never touch
the Hugging Face home cache. More in [`Models/`](../Models/README.md) and
[`configs/`](../configs/README.md).

---

## 🔁 The Paraphrase Banks

The evaluation and augmentation banks are released on Hugging Face, so there is
no need to build them: the download links are in
[`RESEARCH_NOTES.md`](../RESEARCH_NOTES.md#-contributions), table "Released
artifacts". Each dataset's two files go in `Datasets/<dataset>/paraphrases/`,
as `paraphrase_bank.csv` and `augmentation_bank.csv`. `run_pipeline.py` checks
for the evaluation bank before Step-1 or Step-2 and exits if it is missing.

To build them instead, see
[`Paraphrase-Generator/`](Paraphrase-Generator/README.md). The generator is
`humarin/chatgpt_paraphraser_on_T5_base`, and the verifier
`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`. The bank jobs took
211.5 GPU-hours in the study
([Compute and Software](../RESEARCH_NOTES.md#-compute-and-software)).

---

## 🎯 Tuning

The tuned values of all 19 in-project cells are in `configs/tuned/`, in git, so
a new machine trains every cell without running Optuna. Training refuses a cell
without one, rather than train on untuned defaults. The two cells with a
published checkpoint need none. Optuna saves configuration files only, never
weights. To tune a cell again:

```bash
python tuning/run_tuning.py --model BERT-base --dataset SNLI
```

More in [`tuning/`](../tuning/README.md).

---

## 🚦 The Safety Net

| Situation | What happens |
|-----------|--------------|
| No conda environment, or `base` | `main-setup.py` stops before running anything |
| A raw split is missing | `run_pipeline.py` downloads it |
| The evaluation bank is missing | `run_pipeline.py` exits before training |
| A cell has no tuned values | training logs an `[ERROR]` naming the file it expected, and stops |
| A cell has tuned values | a `[TRAIN]` line names the file used |
| Leftovers from an earlier run | each run resets its combination's working data first |
| No GPU | an `[ERROR]` line says whether torch is a CPU-only build or the job has no GPU. `NLI_REQUIRE_GPU=1` makes it fatal |
| A seed already recorded | `run_pipeline.py` skips it and takes the next one |
