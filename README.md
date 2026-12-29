# 🔦 Opening the Black Box: Localizing Semantic Inconsistency in NLI Models with Deep k-Nearest Neighbors

NLI models score high on standard benchmarks yet flip their predictions under
meaning-preserving rewordings of the same input, a phenomenon referred to here
as semantic inconsistency. The studies of it reviewed for this project measure
its size at the model's output. None looks inside the model's layers to find
where it arises. This study adapts **Deep k-Nearest Neighbors** (Papernot and
McDaniel, 2018) to semantic inconsistency in Natural Language Inference to do
exactly that.

The whole study, from the problem to the results and their limits, is in
[`RESEARCH_NOTES.md`](RESEARCH_NOTES.md). Each folder's README covers its own
code.

---

## 🎯 Findings at a Glance

Seven models, five encoders and two decoders, were run on SNLI, MultiNLI and
ANLI with five seeds each, 105 runs in all.

- **Inconsistency does not start in the representations.** In no combination do
  a hypothesis and its flipping paraphrase separate in the lower third of the
  network. They separate in the upper third in 13 of the 15 encoder
  combinations and in the middle third in all six decoder combinations.
- **Credibility predicts it.** In every run, the paraphrases of hypotheses with
  low Credibility flip 1.81 to 4.23 times as often as the rest.
- **Credibility guides the repair.** At an equal number of added rows,
  augmenting the hypotheses Credibility flags beats augmenting random ones in
  all 20 eligible combinations (sign test p = 1.9e-06) and all 99 seeds, by
  0.51 to 2.07 points of the relaxed fooling rate (4.6% to 13.0% relative to
  random), with test accuracy within -0.008 to +0.017 of the baseline.
- **Released resources.** The evaluation and augmentation paraphrase banks,
  5,268,551 and 5,232,386 verified paraphrases, and the fine-tuned models.

The full answers:
[Answers to the Research Questions](RESEARCH_NOTES.md#-answers-to-the-research-questions).

---

## ❓ Research Questions

**Main question.** Does the semantic inconsistency of NLI models arise already
in their internal representations, not only in the final output?

| # | Secondary question | Answered by |
|---|--------------------|-------------|
| Q1 | Is low Credibility associated with semantic inconsistency? | Phase A, Deep k-NN Credibility |
| Q2 | In which layer region is the problem most pronounced, and what does that imply? | Phase A, Layer Distance |
| Q3 | Can Credibility serve as a signal for targeted model improvement? | Phase B |

The seven models also answer four controlled questions, on depth, pretraining
generation, architecture and model family:
[What Each Axis Answers](RESEARCH_NOTES.md#-what-each-axis-answers).

---

## 🔀 The Design

<img src="Research-Pipeline/figures/pipeline.png" alt="Overview of the study" width="560">

**Layer Distance** locates the depth at which a hypothesis and its paraphrase
separate. **Credibility** measures how strongly training neighbors support each
prediction. The lines through the layers are schematic.

- **Phase A, the diagnosis.** Every model-dataset combination is fine-tuned, or
  loaded from a published checkpoint, and examined through both lenses.
  Credibility yields a verdict (`generalization`, `representation` or
  `classifier`, or `no_problem` when no paraphrase flips).
- **Phase B, the constructive test.** For every seed whose verdict is
  `generalization`, it asks whether augmenting training with paraphrases of the
  hypotheses Credibility flagged (`targeted`) beats augmenting with the same
  amount of data chosen at random (`random`). A third arm, `oracle`, augments the
  hypotheses whose paraphrases already flipped, as a reference.

Both phases share the same 21 combinations, the same five seeds, the same
fine-tuned starting weights per seed, the same evaluation paraphrases and the
same metric code. The method: [Part V](RESEARCH_NOTES.md#-part-v-method).

---

## 🧬 Models and Datasets

| Model | Architecture | Layers | Pooling | Backbone |
|-------|--------------|-------:|---------|----------|
| BERT-base | encoder | 12 | `cls` | [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased) |
| RoBERTa-large | encoder | 24 | `cls` | [`FacebookAI/roberta-large`](https://huggingface.co/FacebookAI/roberta-large) |
| DeBERTa-large (v1) | encoder | 24 | `cls` | [`microsoft/deberta-large`](https://huggingface.co/microsoft/deberta-large) |
| DeBERTa-xlarge (v1) | encoder | 48 | `cls` | [`microsoft/deberta-xlarge`](https://huggingface.co/microsoft/deberta-xlarge) |
| ModernBERT-large | encoder | 28 | `cls` | [`answerdotai/ModernBERT-large`](https://huggingface.co/answerdotai/ModernBERT-large) |
| Qwen3-8B-Base | decoder | 36 | `eos` | [`Qwen/Qwen3-8B-Base`](https://huggingface.co/Qwen/Qwen3-8B-Base) |
| Mistral-7B-v0.3 | decoder | 32 | `eos` | [`mistralai/Mistral-7B-v0.3`](https://huggingface.co/mistralai/Mistral-7B-v0.3) |

| Dataset | Hugging Face id | Difficulty | What it is |
|---------|-----------------|------------|------------|
| SNLI | `stanfordnlp/snli` | Easiest | Image-caption pairs, hypotheses crowd-written |
| MNLI | `nyu-mll/multi_nli` | Medium | Ten genres of written and spoken English |
| ANLI | `facebook/anli` | Hardest | Built adversarially, rounds R1 to R3 concatenated |

Seven models on three corpora give 21 combinations, each run with the five
seeds of `configs/seeds.json`. The corpora are never merged. Two cells,
RoBERTa-large and DeBERTa-large on MNLI, use the checkpoint published by the
organization that pretrained the backbone,
[`FacebookAI/roberta-large-mnli`](https://huggingface.co/FacebookAI/roberta-large-mnli)
and
[`microsoft/deberta-large-mnli`](https://huggingface.co/microsoft/deberta-large-mnli).
The other 19 are fine-tuned in-project with hyperparameters tuned by Optuna.
Sizes, precision, licenses and the criteria for a published checkpoint:
[Part III](RESEARCH_NOTES.md#-part-iii-models).

---

## 📐 Metrics

| Metric | Level | Source | Code |
|--------|-------|--------|------|
| Relaxed Fooling Rate (RFR) | output | Arakelyan, Liu and Augenstein (2024) | [`relaxed_fooling_rate.py`](eval_metrics/relaxed_fooling_rate.py) |
| Strict Fooling Rate (SFR) | output | Arakelyan, Liu and Augenstein (2024) | [`strict_fooling_rate.py`](eval_metrics/strict_fooling_rate.py) |
| Paraphrastic Consistency (PC) | output | Srikanth, Carpuat and Rudinger (2024) | [`paraphrastic_consistency.py`](eval_metrics/paraphrastic_consistency.py) |
| Pattern Accuracy (PA) | output | MERGE, Zgreabăn, Deoskar and Abzianidze (2026) | [`pattern_accuracy.py`](eval_metrics/pattern_accuracy.py) |
| Layer Distance | internal | built for this study | [`layer_distance.py`](eval_metrics/layer_distance.py) |
| DkNN Credibility | internal | Papernot and McDaniel (2018), adapted | [`dknn_credibility.py`](eval_metrics/dknn_credibility.py) |

RFR is the headline metric of both phases. The definitions, and the one
adaptation Credibility makes to its source:
[Evaluation Metrics](RESEARCH_NOTES.md#-evaluation-metrics).

---

## 📂 Repository Structure

| Path | What it holds |
|------|---------------|
| [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md) | The study end to end: questions, data, models, method, results and limits |
| [`main-setup.py`](main-setup.py) | The one-time setup of a machine |
| [`configs/`](configs/README.md) | Every setting: the base, model, dataset and tuned YAML files, and the seed registry |
| [`setup-files/`](setup-files/README.md) | The environment, dataset and model setup that `main-setup.py` runs |
| [`setup-files/Paraphrase-Generator/`](setup-files/Paraphrase-Generator/README.md) | The builder of the evaluation and augmentation paraphrase banks |
| [`Datasets/`](Datasets/README.md) | The three NLI corpora and their paraphrase banks |
| [`Models/`](Models/README.md) | The downloaded and exported model weights, none of them in git |
| [`Runtime-Data/`](Runtime-Data/README.md) | The working data of a run, none of it in git |
| [`eval_metrics/`](eval_metrics/README.md) | One file per metric, shared by both phases |
| [`Research-Pipeline/`](Research-Pipeline/README.md) | Phase A, Phase B and their shared logic, with the per-seed records and the tables across seeds |
| [`Research-Pipeline/Flip-Analysis/`](Research-Pipeline/Flip-Analysis/README.md) | What the flips of Phase A look like, by label and by kind of rewording 
| [`Research-Pipeline/Held-Out-Evaluation/`](Research-Pipeline/Held-Out-Evaluation/README.md) | The metrics of Phase A on the test splits, which no model was trained on |
| [`Research-Pipeline/Signal-Comparison/`](Research-Pipeline/Signal-Comparison/README.md) | Credibility next to the confidence of the model, on training and on test hypotheses |
| [`Research-Pipeline/Control-Arms/`](Research-Pipeline/Control-Arms/README.md) | More training arms on the last seed: without new data, with repeated data, and with a selection by low Credibility |
| [`tuning/`](tuning/README.md) | The Optuna search and its studies |

---

## 🚀 How to Run

Create and activate a dedicated conda environment first. `main-setup.py`
refuses to run with none active or with `base`:

```bash
conda create -n nlu_env python=3.13
conda activate nlu_env
python main-setup.py
```

| # | What | How |
|---|------|-----|
| 1 | The environment, the raw datasets and the models | `python main-setup.py` |
| 2 | The paraphrase banks | download from the [banks collection](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-paraphrase-banks-6b299427fdb068b6a11788d3), each bank's link in [Released artifacts](RESEARCH_NOTES.md#-contributions) |
| 3 | Optuna tuning | not needed, the tuned values are in `configs/tuned/` |
| 4 | Phase A, one combination and one seed per call, until every seed is recorded | `python Research-Pipeline/run_pipeline.py --models <MODEL> --datasets <DATASET>` |
| 5 | Phase B, after each Phase A seed | the steps in [Running a Seed](Research-Pipeline/PhaseB/README.md#-running-a-seed) |
| 6 | The tables across seeds, once every record exists | `python Research-Pipeline/PhaseA/Step-4_Consistency-and-Diagnosis/aggregate_seeds.py` |

Each dataset's two banks go in `Datasets/<dataset>/paraphrases/`, as
`paraphrase_bank.csv` and `augmentation_bank.csv`. A combination's next Phase A
seed starts only after the previous seed's Phase B is done, since the Phase A
reset would clear what Phase B still reads. Every step is detailed in
[`setup-files/`](setup-files/README.md) and
[`Research-Pipeline/`](Research-Pipeline/README.md), and the full order in
[Order of Operations](RESEARCH_NOTES.md#-order-of-operations).

---

## 🎁 Released Artifacts

The fine-tuned models of the 19 in-project cells, and the evaluation and
augmentation paraphrase banks of the three corpora, are released on
[Hugging Face](https://huggingface.co/Lidor-Mashiach), in two collections:

- [The fine-tuned models](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-nli-models-6b2994274c9941072a5c4273)
- [The paraphrase banks](https://huggingface.co/collections/Lidor-Mashiach/opening-the-black-box-paraphrase-banks-6b299427fdb068b6a11788d3)

The link to each model and bank, what each holds and the release terms are in
[Contributions](RESEARCH_NOTES.md#-contributions).

---

## 📚 Citing This Work

If this work helps yours, please cite it, star this repository, like the models
and banks you use on Hugging Face, and follow
[Lidor-Mashiach](https://huggingface.co/Lidor-Mashiach). These are requests and
not license terms.

| | |
|---|---|
| Paper | *Opening the Black Box: Localizing Semantic Inconsistency in NLI Models with Deep k-Nearest Neighbors* |
| Conference or journal | to be updated later |
| Link to the publication | to be updated later |

```bibtex
@misc{mashiach2026opening,
  title  = {Opening the Black Box: Localizing Semantic Inconsistency in {NLI} Models with Deep k-Nearest Neighbors},
  author = {Mashiach, Lidor and Richter, Romy},
  year   = {2026},
  url    = {https://github.com/Lidor-Mashiach/Opening-the-Black-Box-NLI}
}
```

The entry will be updated when the paper is published.

---

## 👥 Authors

| Name | Affiliation |
|------|-------------|
| Lidor Mashiach | Department of Software and Information Systems Engineering, Ben-Gurion University of the Negev |
| Romy Richter | Department of Software and Information Systems Engineering, Ben-Gurion University of the Negev |

---

## 📜 License

The code is released under the MIT License, see [`LICENSE`](LICENSE). The
paraphrase banks and the fine-tuned models keep the licenses of the corpora and
base models they come from, and the banks and models built on ANLI are for
non-commercial use: [Contributions](RESEARCH_NOTES.md#-contributions).