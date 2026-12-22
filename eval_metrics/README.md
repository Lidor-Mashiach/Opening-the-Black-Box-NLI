# 📐 eval_metrics: The Evaluation Metrics

One file per metric. The four output metrics follow the formulas of their
source papers, and Layer Distance was built for this study. Phase A and
Phase B import every metric from here, so both phases score with the same
code.

> The folder is `eval_metrics`, with an underscore, because a Python package
> name cannot contain a hyphen.

---

## 📋 The Metrics

| File | Metric | Source | Unit | What it measures |
|------|--------|--------|------|------------------|
| `relaxed_fooling_rate.py` | **RFR** | [Arakelyan, Liu and Augenstein (2024)](https://aclanthology.org/2024.eacl-long.27/), Eq. 3 | hypothesis | Share of hypotheses with at least one paraphrase that changes the prediction |
| `strict_fooling_rate.py` | **SFR** | [Arakelyan, Liu and Augenstein (2024)](https://aclanthology.org/2024.eacl-long.27/), Eq. 4 | hypothesis | The same, counting only a reversal between entailment and contradiction, or any change for a neutral original |
| `paraphrastic_consistency.py` | **PC** | [Srikanth, Carpuat and Rudinger (2024)](https://aclanthology.org/2024.tacl-1.63/), Eq. 2 | hypothesis bucket | Probability that two paraphrases of one hypothesis are both correct or both incorrect |
| `pattern_accuracy.py` | **PA** | SpaceNLI, [Abzianidze, Zwarts and Winter (2023)](https://aclanthology.org/2023.naloma-1.2/), as used in MERGE, [Zgreabăn, Deoskar and Abzianidze (2026)](https://aclanthology.org/2026.blackboxnlp-1.53/) | hypothesis | Share of hypotheses whose paraphrase accuracy meets a threshold |
| `layer_distance.py` | **Layer Distance** | Built for this study | layer | Per-layer cosine distance between a hypothesis and its paraphrase, a data-derived threshold, and the region of the crossing layer |
| `dknn_credibility.py` | **Credibility** | [Papernot and McDaniel (2018)](https://arxiv.org/abs/1803.04765), adapted | query | Share of a query's neighbors, across all layers, whose label matches the model's prediction |

---

## 📜 Rules Built Into the Code

### 🎯 Hypothesis Level, Not Row Level

RFR and SFR ask whether at least one of a hypothesis's paraphrases broke it,
as the anchor paper defines them. A hypothesis with five paraphrases and one
flip counts once, the same as one with five flips.

The `*_per_row` companions answer a different question: how often a single
reworded input flips the answer. The pipeline records them beside the
literature metrics as diagnostics, and they are not the values the study
reports.

### 🔖 What Each Metric Compares Against

- RFR and SFR compare a paraphrase's prediction with the hypothesis
  prediction stored in the prediction table, which the anchor paper calls the
  original prediction. SFR also reads the gold label, for its neutral rule.
- PC and PA compare a paraphrase's prediction with the gold label.
- In Phase A the table stores the gold label as the hypothesis prediction.
  Only hypotheses the model classifies correctly are tested, so that is also
  the model's own answer, and the two references coincide.
- In Phase B each arm predicts the tested hypotheses again with its own
  weights and stores that answer instead, so RFR and SFR are measured against
  the arm's own answer.

### ➗ The Neutral Rule for SFR

A neutral original has no direct opposite, so the anchor paper counts any
label change for it, and on neutral originals SFR equals RFR. Counting only
reversals for them would leave them out of SFR and understate it. SFR never
exceeds RFR, and `sanity_check.py` tests that.

### 📏 The PA Threshold

The MERGE preprint
([Zgreabăn, Deoskar and Abzianidze, 2025](https://arxiv.org/abs/2510.24295))
sets a quality threshold (QT) of 90 percent of variants correct. The published
version (2026) reports the metric across thresholds rather than at one. This
study keeps at most five paraphrases per hypothesis, and for any bucket of
fewer than ten, clearing 90 percent requires clearing 100 percent. PA at 1.0,
the value the study reports, is therefore that QT.
`pattern_accuracy_family` computes PA over a sweep of thresholds, and the
pipeline also records PA at 0.5 and 0.75.

### 📊 Thresholds Come From the Data

- **Layer Distance:** per layer, the mean plus one standard deviation of the
  consistent pairs' distances.
- **Credibility:** a drop is anomalous above the mean plus one standard
  deviation of all drops of that combination.

No fixed constant is used.

### 🔢 Credibility and K

- **Drop convention.** `drop = Credibility(hypothesis) - Credibility(paraphrase)`.
  A positive drop means the paraphrase's credibility fell.
- **K.** The candidates come from `dknn.k_values` in
  [`configs/base.yaml`](../configs/base.yaml), which holds the single value
  75, so `select_best_k` returns 75. Step-2 fetches each query's neighbors
  once, at the largest K, and Credibility at any K up to it is a slice of that
  table.
- **Self-exclusion.** Hypotheses are bank members, so a hypothesis's own row
  is left out of its neighbors. Otherwise it would be its own nearest
  neighbor, at distance 0.

### 💻 Where the Neighbor Search Runs

The pipeline's neighbor search runs in
[`Research-Pipeline/common/dknn_engine.py`](../Research-Pipeline/common/dknn_engine.py),
on the GPU when one is present and on an identical NumPy path otherwise. It
returns the labels of each query's nearest bank neighbors, and every
Credibility quantity is computed from those labels with the functions here.
The `DkNN` class in `dknn_credibility.py` is a NumPy reference implementation
of the same search, which `sanity_check.py` tests.

---

## 🧭 Credibility: One Documented Adaptation

Papernot and McDaniel define credibility as a conformal p-value: the
nonconformity of a prediction is compared against the nonconformity
distribution of a held-out calibration set, and credibility is the empirical
p-value of that comparison.

This implementation keeps the DkNN mechanism, layer-wise nearest-neighbor
voting over a labeled bank, and defines Credibility as the normalized support
fraction, `supporters / (K x layers)`, with no calibration set.

The study never asks whether a single credibility value is high or low in
absolute terms. Every threshold it uses comes from the distribution of the
quantity being analyzed, so a calibration step would rescale a number that is
only ever read against its own distribution. The sentence to use:

> We adopt the layer-wise neighbor-voting mechanism of DkNN and define
> Credibility as the normalized support fraction rather than the conformal
> p-value, since our thresholds are derived from the drop distribution itself
> rather than from a calibration set.

The full discussion is in
[Evaluation Metrics](../RESEARCH_NOTES.md#-evaluation-metrics).

---

## ✅ Sanity Check

From the repository root:

```bash
python eval_metrics/sanity_check.py
```

Synthetic NumPy tests for every metric, with no GPU and no downloads. Each
check prints `[OK ]`. The first failing check prints `[FAIL]` and stops the
run, and a clean run ends with `All eval_metrics sanity checks passed.`
`setup-files/setup_env.py` also runs it during setup.
