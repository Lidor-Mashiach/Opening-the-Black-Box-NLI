# 📚 MNLI: Multi-Genre Natural Language Inference

Sentence pairs over ten genres of written and spoken English. Training and
the matched development set share five genres, and the mismatched
development set covers the other five.

---

## 🔖 Overview

| | |
|---|---|
| **Hugging Face id** | `nyu-mll/multi_nli` |
| **Config** | [`configs/datasets/MNLI.yaml`](../../configs/datasets/MNLI.yaml) |
| **Difficulty in this study** | Medium |
| **License** | Its own mix of permissive licenses |
| **Source paper** | Williams, Nangia and Bowman (2018), NAACL-HLT |

---

## 📏 Splits

| Split | Source split | Pairs loaded |
|-------|--------------|-------------:|
| Train | `train` | 392,702 |
| Validation | `validation_matched` | 9,815 |
| Test | `validation_mismatched` | 9,832 |

MNLI publishes no labeled test set. Following common practice, the matched
development set serves as validation and the mismatched development set,
whose genres do not appear in training, as the held-out test
(`configs/datasets/MNLI.yaml`).

---

## 📁 Subfolders

| Subfolder | Holds | Produced by |
|-----------|-------|-------------|
| `raw/` | `train.parquet`, `validation.parquet` and `test.parquet`, with columns `premise`, `hypothesis`, `label`, `pair_id` | `setup-files/download_datasets.py` |
| `paraphrases/` | The evaluation and augmentation banks and their stats files, see [`paraphrases/README.md`](paraphrases/README.md) | [`setup-files/Paraphrase-Generator/`](../../setup-files/Paraphrase-Generator/README.md) |

The pipeline only reads this folder. Phase A writes its working data to
[`Runtime-Data/`](../../Runtime-Data/README.md), and Phase B to
`Research-Pipeline/PhaseB/Runtime-Data/`.
