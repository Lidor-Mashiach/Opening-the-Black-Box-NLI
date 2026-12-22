# 🔨 Step-1: Train, Filter, Encode

Step-1 is the first step of Phase A. For one model and one dataset it
fine-tunes the model, or loads its published checkpoint, keeps only the
training pairs the model classifies correctly, and encodes every kept
hypothesis at every layer into the representation bank that DkNN searches in
Step-2. The method is in
[Phase A: Method](../../../RESEARCH_NOTES.md#-phase-a-method).

---

## 📂 Combination Folders

One folder per model and dataset, 7 x 3 = 21 in all, each with its own README.
The two cells marked published use a published checkpoint and never train. The
other 19 train in-project.

| Model | SNLI | MNLI | ANLI |
|-------|------|------|------|
| BERT-base | [`BERT-base__SNLI`](BERT-base__SNLI/README.md) | [`BERT-base__MNLI`](BERT-base__MNLI/README.md) | [`BERT-base__ANLI`](BERT-base__ANLI/README.md) |
| DeBERTa-large | [`DeBERTa-large__SNLI`](DeBERTa-large__SNLI/README.md) | [`DeBERTa-large__MNLI`](DeBERTa-large__MNLI/README.md) (published) | [`DeBERTa-large__ANLI`](DeBERTa-large__ANLI/README.md) |
| DeBERTa-xlarge | [`DeBERTa-xlarge__SNLI`](DeBERTa-xlarge__SNLI/README.md) | [`DeBERTa-xlarge__MNLI`](DeBERTa-xlarge__MNLI/README.md) | [`DeBERTa-xlarge__ANLI`](DeBERTa-xlarge__ANLI/README.md) |
| Mistral-7B-v0.3 | [`Mistral-7B-v0.3__SNLI`](Mistral-7B-v0.3__SNLI/README.md) | [`Mistral-7B-v0.3__MNLI`](Mistral-7B-v0.3__MNLI/README.md) | [`Mistral-7B-v0.3__ANLI`](Mistral-7B-v0.3__ANLI/README.md) |
| ModernBERT-large | [`ModernBERT-large__SNLI`](ModernBERT-large__SNLI/README.md) | [`ModernBERT-large__MNLI`](ModernBERT-large__MNLI/README.md) | [`ModernBERT-large__ANLI`](ModernBERT-large__ANLI/README.md) |
| Qwen3-8B-Base | [`Qwen3-8B-Base__SNLI`](Qwen3-8B-Base__SNLI/README.md) | [`Qwen3-8B-Base__MNLI`](Qwen3-8B-Base__MNLI/README.md) | [`Qwen3-8B-Base__ANLI`](Qwen3-8B-Base__ANLI/README.md) |
| RoBERTa-large | [`RoBERTa-large__SNLI`](RoBERTa-large__SNLI/README.md) | [`RoBERTa-large__MNLI`](RoBERTa-large__MNLI/README.md) (published) | [`RoBERTa-large__ANLI`](RoBERTa-large__ANLI/README.md) |

Every folder holds the same five scripts. Each one names its model and dataset
and calls the shared code in [`common/`](../../common/README.md):

| Script | Stage | Calls | Writes |
|--------|-------|-------|--------|
| `run.py` | Resets the workspace, then runs the four stages below in order, stopping at the first that fails | [`workspace.py`](../../common/workspace.py) | an empty `Runtime-Data/<MODEL>/<DATASET>/` |
| `train.py` | 1a: fine-tune | [`training.py`](../../common/training.py) | `results/checkpoints/final/`, `results/train_metrics.json`, and the export in `Models/finetuned/<MODEL>__<DATASET>/` |
| `build_filtered_dataset.py` | 1b: keep the training pairs the model classifies correctly | [`filtering.py`](../../common/filtering.py) | `train_correct.csv` and `filter_stats.json` in `Runtime-Data/<MODEL>/<DATASET>/`, and a copy of `filter_stats.json` in `results/` |
| `encode_hypotheses.py` | 1c: the pooled representation of every kept hypothesis at every layer, in float16 | [`encoding.py`](../../common/encoding.py) | `hypotheses_reps.npy`, `hypotheses_labels.npy`, `hypotheses_pair_ids.npy` and `hypotheses_meta.json` in `Runtime-Data/<MODEL>/<DATASET>/`, or in `$NLI_BANK_ROOT/<MODEL>/<DATASET>/` when that variable is set |
| `evaluate.py` | 1d: accuracy on the validation and test splits. For MNLI, validation is `validation_matched` and test is `validation_mismatched` | [`evaluation.py`](../../common/evaluation.py) | `results/baseline_eval.json` |

`results/` is inside each folder. Its JSON files are in git and hold the run of
the fifth seed, `2134331396`. The checkpoints are kept out of git. No stage
writes to `Datasets/`.

---

## ✅ Why Only Correctly Classified Pairs

Only the training pairs the model classifies correctly continue, so the later
steps measure what rewording does, not ordinary mistakes. Each model therefore
defines its own population. Step-2 intersects the evaluation paraphrase bank
with it and writes the per-model copy to
`Runtime-Data/<MODEL>/<DATASET>/paraphrases_used.csv`. The reasoning is in
[Phase A: Method](../../../RESEARCH_NOTES.md#-phase-a-method).

---

## 🧹 Workspace Reset

Every `run.py` starts by deleting `Runtime-Data/<MODEL>/<DATASET>/`, the
combination's Step-2, Step-3 and Step-4 results, and the outputs of its three
Phase B arms (targeted, random and oracle). Runs never mix leftovers. The
folder's own `results/` is kept, so a training already completed for the seed
can be reused.

---

## 📈 Training

- **A tuned overlay is required.** Without `configs/tuned/<MODEL>__<DATASET>.yaml`,
  `train.py` stops with an error. All 19 in-project cells have one in git.
- **The backbone** is read from `Models/raw/<MODEL>/`, and downloaded there if
  missing.
- **The seed** is the run's seed, passed in as `NLI_SEED`.
- **Reuse and resume.** Training keeps one rolling checkpoint, saved at the end
  of every epoch and tagged with the run's seed. A training already completed
  for this seed is reused, not repeated. An interrupted training with the same
  seed resumes from its last epoch checkpoint. In any other case the old
  checkpoints are deleted and training starts fresh.
- **The export.** The finished model is also exported to
  `Models/finetuned/<MODEL>__<DATASET>/` with a `model_card.json`, which
  `evaluate.py` completes with the validation and test accuracy
  ([`Models/`](../../../Models/README.md)).

---

## 🔖 Published Checkpoints

Two cells use a published checkpoint, declared under `nli_checkpoints` in their
model file in `configs/models/`:

| Cell | Checkpoint |
|------|------------|
| RoBERTa-large x MNLI | [`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli) |
| DeBERTa-large x MNLI | [`microsoft/deberta-large-mnli`](https://huggingface.co/microsoft/deberta-large-mnli) |

For these two, `train.py` trains nothing and needs no tuned overlay. Stages 1b
to 1d load the checkpoint from `Models/finetuned/<MODEL>__<DATASET>/`, and its
predictions are mapped to the dataset's label order through the checkpoint's
own label names. Every Phase A number of these cells is identical across the
five seeds, up to floating-point noise. Why these two are used is in
[Published Checkpoints and In-Project Training](../../../RESEARCH_NOTES.md#-published-checkpoints-and-in-project-training).

---

## 🚀 Running It

`run_step1.py` runs the folders of the given models and datasets in order, all
21 when none is given, and stops at the first that fails:

```bash
python Research-Pipeline/PhaseA/Step-1_Train-Filter-Encode/run_step1.py --models BERT-base --datasets SNLI,MNLI
```

In the study, Phase A calls it for one combination at a time through
`run_pipeline.py`, which takes the combination's next seed from
`configs/seeds.json`:

```bash
python Research-Pipeline/run_pipeline.py --models BERT-base --datasets SNLI --steps 1
```

Run directly, `run_step1.py` and each folder's `run.py` use `NLI_SEED` if it is
set, and otherwise the seed in `configs/base.yaml`, which is not one of the
study's seeds.

---

## 💾 What Stays on Disk

When Phase A seals a seed, it deletes `Runtime-Data/<MODEL>/<DATASET>/` and
`results/checkpoints/final/`. If Phase B is indicated for the seed, the weights
stay until Phase B seals it, and `train_correct.csv` and `paraphrases_used.csv`
stay until the combination's next Phase A run resets the workspace. The JSON
files in `results/`, the exports in `Models/finetuned/` and the published
checkpoints are kept. The full table is in
[Disk Policy](../../../RESEARCH_NOTES.md#-disk-policy-what-is-deleted-and-when).
