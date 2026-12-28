# 🔄 Flip-Analysis

What the flips of Phase A look like: from which label to which label, after
which kind of rewording, and how many of the seven models the same paraphrase
flips. It runs after Phase A, trains nothing and uses no GPU. The findings are
in [What the Flips Look Like](../../RESEARCH_NOTES.md#-what-the-flips-look-like).

Everything here is on seed 2134331396, the fifth and last of each combination,
since a run keeps its row-level files only until the next seed starts. The one
exception is `threshold_phase_b_rule.csv`, which covers all 105 runs.

---

## 📂 Structure

| Path | Role |
|------|------|
| [`export_predictions.py`](export_predictions.py) | Collects the predictions, the anomalous drops and the Credibility of all 21 combinations into one file. It checks each combination against its seed record and writes nothing if one value does not match |
| [`Predictions-Export.zip`](Predictions-Export.zip) | That file. It holds IDs and numbers, without sentences |
| [`analyze_flips.py`](analyze_flips.py) | Builds the eight tables of `results/` from the export and the evaluation banks |
| [`check_thresholds.py`](check_thresholds.py) | Repeats the three uses of the one-standard-deviation threshold in Phase A with 0.5 to 2 standard deviations |
| [`count_truncation.py`](count_truncation.py) | Counts the training pairs that are longer than the maximum input length of each model |
| [`compare_banks.py`](compare_banks.py) | Measures how many words the augmentation paraphrases share with the evaluation paraphrases of the same hypothesis |
| [`results/`](results) | The tables |

---

## 🚀 Running It

```bash
python Research-Pipeline/Flip-Analysis/analyze_flips.py       # the eight tables, about a minute
python Research-Pipeline/Flip-Analysis/check_thresholds.py    # the three threshold tables, seconds
python Research-Pipeline/Flip-Analysis/count_truncation.py    # truncation.csv, several minutes
python Research-Pipeline/Flip-Analysis/compare_banks.py       # bank_similarity.csv, about two minutes
python Research-Pipeline/Flip-Analysis/export_predictions.py  # rebuilds the export, a few minutes
```

| Script | What it needs |
|--------|---------------|
| `analyze_flips.py` | The export, which is here, and the three evaluation banks in their place in [`Datasets/`](../../Datasets/README.md) |
| `check_thresholds.py` | The export, the layer profiles of Phase A Step-3 and the seed records, all in git |
| `count_truncation.py` | The evaluation banks, and the tokenizers of the seven models in `Models/raw/` |
| `compare_banks.py` | The three evaluation banks and the three augmentation banks |
| `export_predictions.py` | The evaluation banks, and `paraphrase_predictions.csv` and `credibility.csv` of a finished Phase A on seed 2134331396. Both have a row per paraphrase and are not in git, so the export makes the analysis possible without them |

---

## 📊 The Tables

| File in `results/` | One row for each | What it holds |
|--------------------|------------------|---------------|
| [`label_transitions.csv`](results/label_transitions.csv) | combination and pair of labels | How many paraphrases flip from the first label to the second |
| [`rewording_types.csv`](results/rewording_types.csv) | corpus and kind of rewording | The share of paraphrases of this kind, and how often they flip, as means over the seven models |
| [`rewording_types_by_model.csv`](results/rewording_types_by_model.csv) | combination and kind of rewording | The same for each model, with the counts |
| [`flips_shared_by_models.csv`](results/flips_shared_by_models.csv) | corpus and number of models | How many paraphrases flip exactly this many models, among those tested on all seven |
| [`rfr_by_paraphrase_count.csv`](results/rfr_by_paraphrase_count.csv) | combination and number of paraphrases | RFR of the hypotheses with exactly this many paraphrases |
| [`diagnosis_80_and_100.csv`](results/diagnosis_80_and_100.csv) | combination | The flip ratio and the correlation of the drop with flips, on the reported 80% of the hypotheses and on all of them |
| [`arm_overlap.csv`](results/arm_overlap.csv) | combination | The hypotheses that targeted and oracle select, and how many are in both |
| [`examples.csv`](results/examples.csv) | paraphrase | Six hypotheses, two from each corpus, each with one paraphrase from the evaluation bank that flips and one that does not, and the predictions of the seven models |
| [`threshold_flip_ratio.csv`](results/threshold_flip_ratio.csv) | combination and threshold | The flip ratio, and the share of hypotheses that count as low Credibility |
| [`threshold_crossing_layer.csv`](results/threshold_crossing_layer.csv) | combination and threshold | The crossing layer, and its third of the network |
| [`threshold_phase_b_rule.csv`](results/threshold_phase_b_rule.csv) | threshold | How many of the 105 runs enter Phase B |
| [`truncation.csv`](results/truncation.csv) | combination | The pairs that are longer than the maximum input length |
| [`bank_similarity.csv`](results/bank_similarity.csv) | corpus and bank | The similarity in words of each paraphrase to the evaluation paraphrases of its hypothesis |

---

## 🔤 The Kinds of Rewording

The kinds are found by fixed rules on the words of the two sentences, with no
language model. Case and punctuation are ignored. Content words are all words
outside a short list of function words. Words are compared as written, so
`sleeps` and `sleeping` are two words. A paraphrase can be of several kinds.

| Name in the tables | A paraphrase is of this kind when |
|--------------------|-----------------------------------|
| `few_words_kept` | it keeps at most a third of the content words of the hypothesis |
| `most_words_kept` | it keeps at least two thirds of them |
| `order_changed` | at least two content words are kept, and they come in another order |
| `negation_added` | it has a negation word and the hypothesis has none |
| `negation_removed` | the hypothesis has a negation word and it has none |
| `quantity_changed` | a quantity word such as `all`, `some` or `more` was added, removed or replaced |
| `longer` | it has more than 1.25 times as many words as the hypothesis |
| `shorter` | it has less than 0.8 times as many words as the hypothesis |

The word lists are at the top of [`analyze_flips.py`](analyze_flips.py). They
do not find negation that is part of another word, as in `unhappy` or `lacks`.

**The ratio.** `ratio_within_hypothesis` compares paraphrases of the same
hypothesis only: how often those of this kind flip, divided by how often the
others do. It is the Mantel-Haenszel risk ratio with each hypothesis as a
stratum, so hypotheses that are harder than others do not affect it. `ratio` is
the same comparison over all the paraphrases of a corpus together.
