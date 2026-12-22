# 📚 Datasets

The three NLI corpora of the study and their paraphrase banks. The pipeline
only reads this folder. Only these setup tools write to it:

| Writer | Writes |
|--------|--------|
| `setup-files/download_datasets.py` | `<dataset>/raw/` |
| [`setup-files/Paraphrase-Generator/`](../setup-files/Paraphrase-Generator/README.md) | `<dataset>/paraphrases/`, both banks and their stats files |

The three corpora are never merged. Every combination trains and is measured
on one of them.

---

## 🗂️ Structure

| Folder | Difficulty | What it is |
|--------|------------|------------|
| [`SNLI-Stanford_NLI/`](SNLI-Stanford_NLI/README.md) | Easiest | Image-caption premises, crowd-written hypotheses |
| [`MNLI-MultiGenre_NLI/`](MNLI-MultiGenre_NLI/README.md) | Medium | Ten genres of written and spoken English |
| [`ANLI-Adversarial_NLI/`](ANLI-Adversarial_NLI/README.md) | Hardest | Built adversarially over three rounds |

Each dataset folder holds two subfolders:

| Subfolder | Holds | Where it comes from |
|-----------|-------|--------------------|
| `raw/` | The corpus as the pipeline loads it, one parquet file per split | Not in git. `download_datasets.py` fetches it |
| `paraphrases/` | The evaluation bank and the augmentation bank, with a stats file each | The stats files are in git. The banks are released separately |

---

## ⬇️ Downloading the Raw Splits

From the repository root:

```bash
python setup-files/download_datasets.py                  # all three corpora
python setup-files/download_datasets.py --datasets SNLI  # a subset
```

The downloader uses the pipeline's own loader. It drops pairs without a gold
label, concatenates ANLI's rounds, gives every row a stable `pair_id`, and
writes `train.parquet`, `validation.parquet` and `test.parquet`. A dataset
whose `raw/` already holds all three is skipped. Before Step-1 or Step-2,
`run_pipeline.py` runs the download itself for any dataset with a missing
split.

---

## 📏 Split Sizes

The number of labeled pairs the pipeline loads:

| Split | SNLI | MNLI | ANLI |
|-------|-----:|-----:|-----:|
| Train | 549,367 | 392,702 | 162,865 |
| Validation | 9,842 | 9,815 | 3,200 |
| Test | 9,824 | 9,832 | 3,200 |

What each split is used for, and what it never touches, is in
[The Role of Each Data Split](../RESEARCH_NOTES.md#-the-role-of-each-data-split).

---

## 🔁 The Paraphrase Banks

Each dataset has two banks, built once from its train hypotheses before either
phase runs. Across the three datasets:

| Bank | File | Used for | Built over | Rows |
|------|------|----------|------------|-----:|
| Evaluation | `paraphrase_bank.csv` | Measurement in both phases, never training | All 1,104,934 train hypotheses | 5,268,551 |
| Augmentation | `augmentation_bank.csv` | Training in Phase B, never measurement | The 1,085,056 hypotheses the evaluation bank holds | 5,232,386 |

To get them, download the released banks into each `<dataset>/paraphrases/`
folder, or build them with the Paraphrase-Generator:

- Released banks:
  the [collection of all six banks](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-paraphrase-banks-6b299427fdb068b6a11788d3), and each bank's link in
  [Released artifacts](../RESEARCH_NOTES.md#-contributions)
- Generator:
  [`setup-files/Paraphrase-Generator/`](../setup-files/Paraphrase-Generator/README.md)

`run_pipeline.py` stops when a selected dataset has no `paraphrase_bank.csv`.

The per-dataset numbers are in each `paraphrases/README.md`. How the banks were
built and verified is in
[The Paraphrase Banks](../RESEARCH_NOTES.md#-the-paraphrase-banks).

---

## 🧭 Where Run Data Lives

Phase A writes its working data, such as each model's correct-only train copy
and its copy of the paraphrase bank, to
[`Runtime-Data/`](../Runtime-Data/README.md). Phase B writes its own to
`Research-Pipeline/PhaseB/Runtime-Data/`. Nothing in `Datasets/` changes when
the pipeline runs.
