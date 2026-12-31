# 🔭 Held-Out-Evaluation

Phase A measures how a model reacts to a paraphrase on hypotheses from its own
training split, because the deep k-NN step needs a large labeled bank of
hypotheses that the model classifies correctly. This leaves three questions
open, and this folder answers them on the test splits, which no model was
trained on:

1. Is a model also inconsistent on hypotheses that it never saw, and how much?
2. In which third of the network is the crossing layer on unseen hypotheses?
3. Does the crossing layer say something about paraphrases, or does it only show
   the layer at which the label becomes visible?

It trains nothing. Everything here is on seed 2134331396, the fifth and last of
each combination, because only the weights of the last seed were kept.

The results are in
[Phase A on the Test Splits](../../RESEARCH_NOTES.md#-phase-a-on-the-test-splits).

---

## 📂 Structure

| Path | Role |
|------|------|
| [`check_files.py`](check_files.py) | Checks the weights, the banks and the splits before anything runs, and names what is missing |
| [`build_test_bank.py`](build_test_bank.py) | Builds the paraphrase bank of one test split |
| [`evaluate_held_out.py`](evaluate_held_out.py) | The gates and the measurement of one combination |
| [`control_pairs.py`](control_pairs.py) | Draws the random pairs of hypotheses for the control of Layer Distance |
| [`summarize.py`](summarize.py) | Builds the exports and the tables from the finished runs |
| [`smoke_test.py`](smoke_test.py) | Runs the whole flow on 50 hypotheses |
| [`measure.py`](measure.py) | Class probabilities, gates 1 and 1b, and the calls to the metrics |
| [`signal_metrics.py`](signal_metrics.py) | How well a number of a hypothesis, such as the confidence of the model, finds the ones that flip |
| [`held_out_export.py`](held_out_export.py) | Writes and reads the exports |
| [`held_out.py`](held_out.py) | Paths and checks that the scripts share |
| [`released_weights.json`](released_weights.json) | The revision and the sha256 of the 19 models that the study trained |
| `Held-Out-Export-<CORPUS>.zip` | The row values behind every table |
| `banks/<CORPUS>/` | The statistics of the test banks. The banks are inside the exports |
| `results/` | The tables, and the gates and the metrics of each run |

---

## 📐 What Is Measured

The measurement is the one of Phase A, through the same functions. Only the
split is different.

| Part | Phase A | Here |
|------|---------|------|
| Hypotheses | Training split | Test split: SNLI `test` (9,824), MNLI `validation_mismatched` (9,832), ANLI `test`, rounds 1 to 3 (3,200) |
| Paraphrases | `paraphrase_bank.csv` | A new bank, built by the same generator, verifier, settings, gates and seed |
| Population | Hypotheses that the model classifies correctly and that have at least one paraphrase | The same rule |
| Metrics | RFR, SFR, PC, PA, layer distance, crossing layer | The same functions of [`eval_metrics/`](../../eval_metrics/README.md) |

There is one seed for each combination, so its results are compared with the
training results of the same seed and not with the mean of the five. A 95%
bootstrap interval over the hypotheses (10,000 resamples) takes the place of the
standard deviation over seeds.

**The control for Layer Distance.** A paraphrase that flips gets another
predicted label than its hypothesis, and a fine-tuned model separates the labels
in some of its layers anyway. The control measures this separation alone, on
hypotheses that have nothing to do with each other. From the population it draws
10,000 random pairs with different predicted labels and 10,000 with the same one.
The two hypotheses of a pair always have different premises. The control crossing
layer is the first one where the mean distance of the pairs with different labels
is above the mean plus one standard deviation of the pairs with the same label.
This is the rule that is used for the paraphrases.

**The confidence of the model as a signal.** Credibility needs a bank of the
training set, while the confidence of the model costs nothing. For the
confidence (the largest class probability) and the margin (the largest minus the
second), the table reports how well a low value finds the hypotheses with a
flipping paraphrase: the AUROC, and the flip ratio of Phase A. The prediction is
always the one of the project's `predict()`. The weights of the two decoders are
in bf16, so their last layer is calculated once more in float32, for the
probabilities only.

---

## 🔍 Reading the Results

- **MNLI.** Its test split is the mismatched one, so its hypotheses are new and
  their genres are new as well. A difference on MNLI can come from either.
- **Coverage.** The gold label gate asks the verifier for the relation between
  the premise and the paraphrase. The verifier was trained on data that includes
  the MNLI and ANLI training splits, so on test hypotheses it can reject more of
  the paraphrases. The share of hypotheses that keep a paraphrase is therefore
  reported for both splits, with the rejections of each gate.
- **Hypotheses with no paraphrase.** They go through the process once more
  without the gold label gate, into a bank of their own. Their fooling rate is in
  separate columns and is never mixed with the main one. It shows whether the
  hypotheses that this gate removes behave differently.
- **Overlap.** `coverage.csv` counts the test pairs that also appear word for word
  in the training split. They are not removed.

---

## 🚦 Gates

| Gate | Where | What has to hold |
|------|-------|------------------|
| 1 | At the start of every run | Accuracy on the full test split is within 0.002 of the one in `baseline_eval.json` |
| 1b | Right after it | On 20,000 evaluation paraphrases, at least 99.5% of the predictions are the ones that Phase A recorded |
| 2 | Once, BERT-base x ANLI on the **training** bank | The script reproduces what Phase A recorded: rates within 0.002, counts within 0.1%, and the same crossing layer |

Gate 1 shows that the tokenizer and the label order are right. Two seeds of a
model have almost the same accuracy, so gate 1b compares the predictions one by
one, in the batches in which Phase A ran them. Gate 2 shows that a difference
between the splits comes from the split and not from the script. A gate that
fails stops the run, and no result is written.

---

## 🚀 Running It

It needs the raw splits, the evaluation banks, `Models/raw/` with the two
paraphrase models, and the fine-tuned models in
`Models/finetuned/<MODEL>__<CORPUS>/`. `NLI_SEED` must not be set.

```bash
cd Research-Pipeline/Held-Out-Evaluation
python check_files.py                                                      # everything is in place
python smoke_test.py --model BERT-base                                     # the whole flow on 50 hypotheses
python build_test_bank.py --dataset ANLI                                   # one bank for each corpus
python evaluate_held_out.py --model BERT-base --dataset ANLI --stage gate2
python evaluate_held_out.py --model BERT-base --dataset ANLI               # one run for each combination
python summarize.py                                                        # the exports and the tables, at any time
```

Runs of different combinations can work at the same time and in any order,
because each one writes only to its own folder. The file `DONE` is written last.
A folder that has it is skipped, and a folder without it is started again.

`summarize.py` computes the tables from the exports only, so after a clone it
rebuilds all of them without a model and without a GPU.

---

## 📊 The Results

| File in `results/` | One row for each | What it holds |
|--------------------|------------------|---------------|
| `held_out_summary.csv` | combination | Every metric on the test hypotheses, next to the training ones of the same seed, the control crossing layer, and the confidence and the margin as signals |
| `layer_profiles.csv` | combination, kind of pair and layer | The mean distances and the threshold, for the paraphrases and for the random pairs |
| `coverage.csv` | corpus | The hypotheses that keep a paraphrase, what each gate rejected, and the overlap with training |
| `coverage_by_model.csv` | combination | The same share among the hypotheses that the model classifies correctly |
| `<COMBO>_seed_2134331396/` | | `gates.json`, `metrics.json` and the layer profiles of one run |
| `gates/` | | Gate 2 and the check of the files |

In `held_out_summary.csv`, the columns of the confidence and the margin that end
in `_train` are empty. Their training values are measured in
[`Signal-Comparison`](../Signal-Comparison/README.md).

The content of the exports is described at the top of
[`held_out_export.py`](held_out_export.py). The rows of each run stay where it ran.
