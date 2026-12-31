# 🧭 Signal-Comparison

Credibility needs a bank of the whole training set and a nearest neighbor search
at every layer. The confidence of the model costs nothing. This folder compares
them on the same hypotheses, and answers four questions:

1. Does Credibility find the hypotheses that flip better than the confidence of
   the model does?
2. Does it add something to the confidence, when both are used?
3. Is it enough to read the last layer, or do the earlier ones matter?
4. Does Credibility work on hypotheses that the model never saw?

It trains nothing. Everything here is on seed 2134331396, the fifth and last of
each combination, because only the weights of the last seed were kept.

The results are in
[Credibility Next to Confidence](../../RESEARCH_NOTES.md#-credibility-next-to-confidence).

---

## 📂 Structure

| Path | Role |
|------|------|
| [`measure_signals.py`](measure_signals.py) | Starts the measurement of one combination: prepares its folders |
| [`signal_run.py`](signal_run.py) | The measurement: the gates, the bank, the neighbors and the signals |
| [`neighbor_counts.py`](neighbor_counts.py) | From the labels of the neighbors to exact counts, and the label probe |
| [`example_neighbors.py`](example_neighbors.py) | The five nearest training examples of a few hypotheses and paraphrases |
| [`compare_signals.py`](compare_signals.py) | The difference between two AUROC values with its interval, and the logistic regression |
| [`summarize.py`](summarize.py) | Builds the exports and the tables from the finished runs |
| [`smoke_test.py`](smoke_test.py) | Runs the whole flow on 50 hypotheses |
| [`signals_export.py`](signals_export.py) | Writes and reads the exports, and describes what is in them |
| [`signal_paths.py`](signal_paths.py) | Paths that the scripts share |
| `Signal-Comparison-Export-<CORPUS>.zip` | The values of every hypothesis behind the tables |
| `results/` | The tables, and what the gates of each run measured |

The gates, the class probabilities and the definitions of AUROC and of the flip
ratio come from [`Held-Out-Evaluation`](../Held-Out-Evaluation/README.md).

---

## 📐 What Is Measured

**Two groups of hypotheses.**

| Group | Hypotheses | Their flips |
|-------|------------|-------------|
| train | The population of Phase A. They are in the bank, so each one is left out of its own neighbors | [`Flip-Analysis`](../Flip-Analysis/README.md)`/Predictions-Export.zip` |
| test | The population of the held-out evaluation. They are not in the bank | `Held-Out-Export-<CORPUS>.zip` |

The bank is the one of Phase A: every training hypothesis that the model
classifies correctly, at every layer. The neighbors come from the same functions,
with K = 75.

**Seven signals.** The agreement at a layer is the share of the 75 neighbors that
have the label which the model predicted for the hypothesis.

| Signal | Definition |
|--------|------------|
| `confidence` | The largest class probability |
| `margin` | The largest minus the second |
| `credibility` | Mean agreement over all layers. This is the Credibility of the study |
| `lower_third`, `middle_third`, `upper_third` | Mean agreement over the layers of one third of the network, as `layer_region()` divides it |
| `last_layer` | Agreement at the last layer |

**The comparison**, for each combination and group:

- **AUROC** for finding the hypotheses with at least one flipping paraphrase. A
  low signal is expected to mean a flip. A tie counts as half.
- **Flip ratio** of Phase A: the share of flipping paraphrases among the
  hypotheses with a low signal, divided by the same share among the others. Low
  is below the mean minus one standard deviation. It is also measured on the
  lowest 10% and the lowest 20%, so that all the signals are compared on groups
  of the same size. Ties at the edge of these two groups are broken in a random
  order that is the same for every signal.
- **The difference** between the AUROC of Credibility and of the confidence, with
  a 95% bootstrap interval over the hypotheses (1,000 resamples, the same ones for
  both signals).
- **Logistic regression** on the confidence alone, on Credibility alone and on
  both, in 5-fold cross-validation. Each signal enters as its rank among the
  hypotheses of the fitted folds, because the confidence is very skewed and a fit on
  the values themselves follows mostly its few low ones. The value is the mean AUROC
  over the five held-out folds.

**The label probe** needs no training. It is the most common label among the 75
neighbors at one layer, and in a tie the label of the nearest neighbor among the
tied ones. The share of hypotheses for which it is the gold label shows at which
layer the label can already be read. In the test group it is measured on all the
test hypotheses and not only on the population, because in the population the
prediction is always correct.

---

## 🚦 Gates

| Gate | What has to hold |
|------|------------------|
| 1 and 1b | The loaded model is the one that Phase A measured, as in the held-out evaluation |
| Bank | The number of training hypotheses that the model classifies correctly is within 0.1% of the recorded one |
| 3 | On the training hypotheses, the new Credibility is the recorded one: a mean absolute difference below 0.005, a correlation above 0.999, and a flip ratio within 0.05 |

A gate that fails stops the run, and no result is written. What every gate
measured is in `results/gates.csv`.

---

## 🚀 Running It

It needs the raw splits, the evaluation banks and the fine-tuned models in
`Models/finetuned/<MODEL>__<CORPUS>/`.

```bash
cd Research-Pipeline/Signal-Comparison
python smoke_test.py --model BERT-base                   # the whole flow on 50 hypotheses
python measure_signals.py --model BERT-base --dataset ANLI   # one run for each combination
python summarize.py                                      # the exports and the tables, at any time
```

The bank reaches about 150 GB for a decoder on SNLI. It is written to the folder
in `NLI_BANK_ROOT`, and it is deleted at the end of the run. Runs of different
combinations can work at the same time and in any order. The file `DONE` is
written last. A folder that has it is skipped, and a folder without it is started
again.

`summarize.py` computes the tables from the exports only, so after a clone it
rebuilds all of them without a model and without a GPU.

---

## 📊 The Results

| File in `results/` | One row for each | What it holds |
|--------------------|------------------|---------------|
| `signal_comparison.csv` | combination, group and signal | AUROC, the three flip ratios, and the size of the low group |
| `credibility_vs_confidence.csv` | combination and group | The difference in AUROC with its interval, and the AUROC of the three logistic regressions |
| `per_layer.csv` | combination, group and layer | Mean agreement with and without a flip, the AUROC of this layer alone, and the label probe |
| `example_neighbors.csv` | text, layer and neighbor | The five nearest training examples at the middle and the last layer, for the hypotheses and the paraphrases of `Flip-Analysis/results/examples.csv` |
| `gates.csv` | combination | What every gate measured, how many hypotheses were left out, and how many distinct values the confidence has |
| `<COMBO>_seed_2134331396/gates.json` | | The same, as the run wrote it |

In `example_neighbors.csv` a hypothesis is never its own neighbor. The own
hypothesis of a paraphrase can be one, as in Phase A, and it is marked.

The probabilities come from `predict()`, the function that decides the label. The
weights of the two decoders are in bf16, so their last layer is calculated once
more in float32, for the probabilities only.
