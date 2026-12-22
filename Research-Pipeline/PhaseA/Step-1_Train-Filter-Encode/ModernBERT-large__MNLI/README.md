# 🧩 Step-1 Folder: ModernBERT-large x MNLI

This folder runs Phase A Step-1 for ModernBERT-large on MNLI. Its five scripts
are thin wrappers. Each names ModernBERT-large and MNLI and calls the shared
code in [`Research-Pipeline/common/`](../../../common/README.md). The settings
come from [`configs/`](../../../../configs/README.md), merged in this order:
`base.yaml`, `models/ModernBERT-large.yaml`, `datasets/MNLI.yaml` and
`tuned/ModernBERT-large__MNLI.yaml`.

The step as a whole is described in [Step-1](../README.md).

---

## 🪜 Run Order

[`run.py`](run.py) runs the stages in this order and stops at the first one
that fails:

| # | Script | What it does | Writes |
|---|--------|--------------|--------|
| 0 | `run.py` | Resets the workspace. Deletes `Runtime-Data/ModernBERT-large/MNLI/`, this combination's Step-2, Step-3 and Step-4 results, and the outputs of its three Phase B arms. This folder's `results/` is kept | an empty `Runtime-Data/ModernBERT-large/MNLI/` |
| 1 | [`train.py`](train.py) | Fine-tunes the backbone in `Models/raw/ModernBERT-large/` (downloaded there if missing) with the run's seed and the tuned values. Without `configs/tuned/ModernBERT-large__MNLI.yaml` it stops with an error | `results/checkpoints/final/`, `results/train_metrics.json`, and the export in `Models/finetuned/ModernBERT-large__MNLI/` |
| 2 | [`build_filtered_dataset.py`](build_filtered_dataset.py) | Predicts every training pair and keeps only those the model classifies correctly | `train_correct.csv` and `filter_stats.json` in `Runtime-Data/ModernBERT-large/MNLI/`, and a copy of `filter_stats.json` in `results/` |
| 3 | [`encode_hypotheses.py`](encode_hypotheses.py) | Stores the pooled representation of every kept hypothesis at every layer, in float16. This is the bank DkNN searches | `hypotheses_reps.npy`, `hypotheses_labels.npy`, `hypotheses_pair_ids.npy` and `hypotheses_meta.json` in `Runtime-Data/ModernBERT-large/MNLI/`, or in `$NLI_BANK_ROOT/ModernBERT-large/MNLI/` when that variable is set |
| 4 | [`evaluate.py`](evaluate.py) | Measures accuracy on the validation and test splits, and adds both to the export's `model_card.json`. For MNLI, validation is `validation_matched` and test is `validation_mismatched` | `results/baseline_eval.json` |

No stage writes to `Datasets/`.

---

## 🔁 Reuse and Resume

Training keeps one rolling checkpoint, saved at the end of every epoch and
tagged with the run's seed:

- a training already completed for this seed is reused, not repeated
- an interrupted training with the same seed resumes from its last epoch
  checkpoint
- in any other case the old checkpoints are deleted and training starts fresh

---

## 🚀 Running It

Phase A runs this folder as its first step:

```bash
python Research-Pipeline/run_pipeline.py --models ModernBERT-large --datasets MNLI            # Steps 1 to 4, then the seal
python Research-Pipeline/run_pipeline.py --models ModernBERT-large --datasets MNLI --steps 1  # Step-1 only
```

Both take the combination's next seed from `configs/seeds.json` and pass it to
every stage as `NLI_SEED`. A run of only some steps claims no seed and deletes
nothing at the end. Run directly, `python run.py` uses `NLI_SEED` if it is set,
and otherwise the seed in `configs/base.yaml`, which is not one of the study's
seeds.

---

## 🧹 After the Seed Is Sealed

When Phase A seals the seed, it deletes `Runtime-Data/ModernBERT-large/MNLI/`
and `results/checkpoints/final/`. If Phase B is indicated for the seed, the
weights stay until Phase B seals it, and the two files Phase B reads,
`train_correct.csv` and `paraphrases_used.csv`, stay until the combination's
next Phase A run resets the workspace. The JSON files in `results/` and the
export in `Models/finetuned/ModernBERT-large__MNLI/` are kept. The full table
is in
[Disk Policy](../../../../RESEARCH_NOTES.md#-disk-policy-what-is-deleted-and-when).
