# 🧠 Models

This folder holds model weights, and git tracks none of them. The pretrained
backbones and the two published checkpoints are downloaded here once, and
every Phase A model trained in-project is exported here. The downloads never
touch the Hugging Face home cache.

---

## 📂 Layout

```
Models/
+-- raw/
|   +-- <MODEL>/                 the pretrained backbone, downloaded from Hugging Face
+-- finetuned/
    +-- <MODEL>__<DATASET>/      a published checkpoint, or the latest export of an in-project model
```

Both folders keep a `.gitkeep`, so a fresh clone has the layout.
`.gitignore` keeps everything else in them local.

---

## 📥 Pretrained Backbones: `raw/<MODEL>/`

`ensure_raw_backbone()` in
[`model_utils.py`](../Research-Pipeline/common/model_utils.py) downloads a
backbone the first time Optuna or training needs it. The `models` step of
`main-setup.py`,
[`setup-files/prefetch_models.py`](../setup-files/prefetch_models.py), can
fetch all seven backbones and the two published checkpoints up front instead.
Either way:

- the Hugging Face id is `hf_backbone` in the model's file under
  [`configs/models/`](../configs/README.md)
- the tokenizer and the model are saved together, the model as a three-way
  sequence classifier whose head is not yet trained
- the download runs through a private cache inside a temporary folder. The
  cache is deleted once the files are saved, and the folder is then renamed
  into place in one step. Parallel jobs that need the same backbone can race
  the first download, and the first to finish wins
- a backbone whose `config.json` is already present is never downloaded
  again, and every later load reads the local copy

DeBERTa-large and DeBERTa-xlarge are saved in fp32, as their model files
require. The other five keep the precision they ship in. Training reads a
backbone and never writes it.

---

## 🎯 Fine-Tuned Models: `finetuned/<MODEL>__<DATASET>/`

Two kinds of model live here.

### 🔖 Published Checkpoints

Two cells use a published checkpoint instead of training, declared under
`nli_checkpoints` in their model file:

| Cell | Checkpoint |
|------|------------|
| RoBERTa-large x MNLI | [`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli) |
| DeBERTa-large x MNLI | [`microsoft/deberta-large-mnli`](https://huggingface.co/microsoft/deberta-large-mnli) |

`ensure_finetuned_checkpoint()` downloads each one once, the same way as a
backbone, and every seed then loads it from here. No seal ever deletes them.
Why these two are used is in
[Published Checkpoints and In-Project Training](../RESEARCH_NOTES.md#-published-checkpoints-and-in-project-training).

### 📦 Exports of In-Project Models

At the end of every training,
[`training.py`](../Research-Pipeline/common/training.py) exports the fine-tuned
model of the cell here, together with a `model_card.json` that holds the model
and dataset, the backbone, the run seed, the validation accuracy, the full
training block and the tuned overlay it used. Step-1's `evaluate.py` then adds
`baseline_eval` to it: the validation and test accuracy, their example counts
and the split each was read from. This applies to the 19 cells trained
in-project.

- **The latest seed wins.** Each export replaces the previous one, so after
  the study every export holds the model of the fifth seed, `2134331396`.
  These exports are the fine-tuned models the study releases.
- **The export survives the seal.** It is a hard link to the training output
  (a copy where the filesystem cannot link), so until the seed closes the two
  share the same bytes on disk. When a seal deletes the training output, the
  export keeps the files.
- **Phase B arms do not export.** An arm's weights are deleted when the arm
  completes.

The numbers of every seed are in its record under
[`Research-Pipeline/PhaseA/results/records/`](../Research-Pipeline/PhaseA/results/records).

---

## 🔗 Where Each Part Lives

| Path | Holds |
|------|-------|
| `configs/models/<MODEL>.yaml` | Which backbone to download (`hf_backbone`), its pooling, the published checkpoints it uses if any (`nli_checkpoints`), and the settings that differ from `base.yaml` |
| `configs/tuned/<MODEL>__<DATASET>.yaml` | The Optuna-tuned training values of each in-project cell, 19 files, committed to git |
| `Models/raw/<MODEL>/` | The downloaded backbone |
| `Models/finetuned/<MODEL>__<DATASET>/` | The published checkpoints and the exports of in-project models |

The configuration files are described in [`configs/`](../configs/README.md).

---

## 🚦 Before Training

`training.py` checks two things before it fine-tunes a cell:

1. **A tuned overlay must exist** in `configs/tuned/`. Without one, training
   logs an error and exits rather than train on untuned defaults.
2. **The backbone** is reused if it is already in `raw/`, and downloaded there
   otherwise.

Optuna saves no weights. Because the overlays are committed, a machine that
pulls the repository can train every cell without rerunning Optuna,
downloading each backbone on first need.
