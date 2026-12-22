# 📚 SNLI: Stanford Natural Language Inference

Premises are Flickr30k image captions, and crowdworkers wrote the hypotheses.

---

## 🔖 Overview

| | |
|---|---|
| **Hugging Face id** | `stanfordnlp/snli` |
| **Config** | [`configs/datasets/SNLI.yaml`](../../configs/datasets/SNLI.yaml) |
| **Difficulty in this study** | Easiest |
| **License** | CC BY-SA 4.0 |
| **Source paper** | Bowman, Angeli, Potts and Manning (2015), EMNLP |

---

## 📏 Splits

| Split | Source split | Pairs loaded |
|-------|--------------|-------------:|
| Train | `train` | 549,367 |
| Validation | `validation` | 9,842 |
| Test | `test` | 9,824 |

Pairs without a gold label, marked -1, are dropped at load time. That is why
the counts sit below the distributed 550,152 / 10,000 / 10,000.

---

## 📁 Subfolders

| Subfolder | Holds | Produced by |
|-----------|-------|-------------|
| `raw/` | `train.parquet`, `validation.parquet` and `test.parquet`, with columns `premise`, `hypothesis`, `label`, `pair_id` | `setup-files/download_datasets.py` |
| `paraphrases/` | The evaluation and augmentation banks and their stats files, see [`paraphrases/README.md`](paraphrases/README.md) | [`setup-files/Paraphrase-Generator/`](../../setup-files/Paraphrase-Generator/README.md) |

The pipeline only reads this folder. Phase A writes its working data to
[`Runtime-Data/`](../../Runtime-Data/README.md), and Phase B to
`Research-Pipeline/PhaseB/Runtime-Data/`.
