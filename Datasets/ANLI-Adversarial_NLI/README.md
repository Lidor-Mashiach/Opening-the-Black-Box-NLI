# 📚 ANLI: Adversarial Natural Language Inference

Built adversarially over three rounds, r1 to r3, by annotators writing
hypotheses that fool a model in the loop. The rounds are concatenated into
one dataset, and a `round` column keeps per-round breakdowns possible.

---

## 🔖 Overview

| | |
|---|---|
| **Hugging Face id** | `facebook/anli` |
| **Config** | [`configs/datasets/ANLI.yaml`](../../configs/datasets/ANLI.yaml) |
| **Difficulty in this study** | Hardest |
| **License** | CC BY-NC 4.0, so the ANLI banks are for non-commercial use |
| **Source paper** | Nie, Williams, Dinan, Bansal, Weston and Kiela (2020), ACL |

---

## 📏 Splits

| Split | Source split | Pairs loaded |
|-------|--------------|-------------:|
| Train | `train_r1` + `train_r2` + `train_r3` | 162,865 |
| Validation | `dev_r1` + `dev_r2` + `dev_r3` | 3,200 |
| Test | `test_r1` + `test_r2` + `test_r3` | 3,200 |

The rounds hold 1,000, 1,000 and 1,200 pairs, in development and in test
alike.

---

## 📁 Subfolders

| Subfolder | Holds | Produced by |
|-----------|-------|-------------|
| `raw/` | `train.parquet`, `validation.parquet` and `test.parquet`, with columns `premise`, `hypothesis`, `label`, `round`, `pair_id` | `setup-files/download_datasets.py` |
| `paraphrases/` | The evaluation and augmentation banks and their stats files, see [`paraphrases/README.md`](paraphrases/README.md) | [`setup-files/Paraphrase-Generator/`](../../setup-files/Paraphrase-Generator/README.md) |

The pipeline only reads this folder. Phase A writes its working data to
[`Runtime-Data/`](../../Runtime-Data/README.md), and Phase B to
`Research-Pipeline/PhaseB/Runtime-Data/`.
