# 🧩 Step-1 Folder: RoBERTa-large x MNLI

This folder runs Phase A Step-1 for RoBERTa-large on MNLI. Its five scripts are
thin wrappers. Each names RoBERTa-large and MNLI and calls the shared code in
[`Research-Pipeline/common/`](../../../common/README.md). The settings come
from [`configs/`](../../../../configs/README.md), merged in this order:
`base.yaml`, `models/RoBERTa-large.yaml` and `datasets/MNLI.yaml`. There is no
tuned overlay, because this cell does not train.

The step as a whole is described in [Step-1](../README.md).

---

## 🪜 Run Order

[`run.py`](run.py) runs the stages in this order and stops at the first one
that fails:

| # | Script | What it does | Writes |
|---|--------|--------------|--------|
| 0 | `run.py` | Resets the workspace. Deletes `Runtime-Data/RoBERTa-large/MNLI/`, this combination's Step-2, Step-3 and Step-4 results, and the outputs of its three Phase B arms. This folder's `results/` is kept | an empty `Runtime-Data/RoBERTa-large/MNLI/` |
| 1 | [`train.py`](train.py) | Finds the published checkpoint declared for MNLI under `nli_checkpoints` in `configs/models/RoBERTa-large.yaml`, and trains nothing | nothing |
| 2 | [`build_filtered_dataset.py`](build_filtered_dataset.py) | Predicts every training pair and keeps only those the model classifies correctly | `train_correct.csv` and `filter_stats.json` in `Runtime-Data/RoBERTa-large/MNLI/`, and a copy of `filter_stats.json` in `results/` |
| 3 | [`encode_hypotheses.py`](encode_hypotheses.py) | Stores the pooled representation of every kept hypothesis at every layer, in float16. This is the bank DkNN searches | `hypotheses_reps.npy`, `hypotheses_labels.npy`, `hypotheses_pair_ids.npy` and `hypotheses_meta.json` in `Runtime-Data/RoBERTa-large/MNLI/`, or in `$NLI_BANK_ROOT/RoBERTa-large/MNLI/` when that variable is set |
| 4 | [`evaluate.py`](evaluate.py) | Measures accuracy on the validation and test splits. For MNLI, validation is `validation_matched` and test is `validation_mismatched` | `results/baseline_eval.json` |

Stages 2 to 4 load
[`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli)
from `Models/finetuned/RoBERTa-large__MNLI/`.

No stage writes to `Datasets/`.

---

## 🔖 Published Checkpoint

This cell uses
[`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli)
as-is. Why it qualifies is in
[Published Checkpoints and In-Project Training](../../../../RESEARCH_NOTES.md#-published-checkpoints-and-in-project-training).
It is downloaded once into `Models/finetuned/RoBERTa-large__MNLI/`, and no seal
ever deletes it. Its predictions are mapped to the dataset's label order
through the checkpoint's own label names.

Every seed loads the same weights, so every Phase A number of this cell is
identical across the five seeds, up to floating-point noise. Its Phase B
numbers do vary, because each arm trains with its own seed
([Notes on Reading the Numbers](../../../../RESEARCH_NOTES.md#-notes-on-reading-the-numbers)).

---

## 🚀 Running It

Phase A runs this folder as its first step:

```bash
python Research-Pipeline/run_pipeline.py --models RoBERTa-large --datasets MNLI            # Steps 1 to 4, then the seal
python Research-Pipeline/run_pipeline.py --models RoBERTa-large --datasets MNLI --steps 1  # Step-1 only
```

Both take the combination's next seed from `configs/seeds.json` and pass it to
every stage as `NLI_SEED`. A run of only some steps claims no seed and deletes
nothing at the end. Run directly, `python run.py` uses `NLI_SEED` if it is set,
and otherwise the seed in `configs/base.yaml`, which is not one of the study's
seeds.

---

## 🧹 After the Seed Is Sealed

When Phase A seals the seed, it deletes `Runtime-Data/RoBERTa-large/MNLI/`. If
Phase B is indicated for the seed, the two files Phase B reads,
`train_correct.csv` and `paraphrases_used.csv`, stay until the combination's
next Phase A run resets the workspace. The JSON files in `results/` and the
published checkpoint are kept. The full table is in
[Disk Policy](../../../../RESEARCH_NOTES.md#-disk-policy-what-is-deleted-and-when).
