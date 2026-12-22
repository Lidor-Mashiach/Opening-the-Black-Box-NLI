# 🧭 Step-3: DkNN Credibility and Layer Distance

The two internal lenses of Phase A, computed for one combination. Step-3 runs
on the CPU alone, from the tables Step-2 wrote: the labels of the `k_max`
nearest bank neighbors of every hypothesis and paraphrase at every layer, and
the per-layer distance between every paraphrase and its hypothesis. The method
is in [Phase A: Method](../../../RESEARCH_NOTES.md#-phase-a-method).

---

## 🪜 Script Order

| # | Script | What it does | Writes to `results/<MODEL>__<DATASET>/` |
|---|--------|--------------|--------|
| 1 | [`select_k.py`](select_k.py) | For every K in `dknn.k_values`, correlates the Credibility drop with inconsistency on the validation portion, and keeps the K with the strongest correlation. K is fixed at 75 in the study, so 75 is the only candidate and the script records its correlation | `k_selection.json` |
| 2 | [`compute_credibility.py`](compute_credibility.py) | At the K in `k_selection.json` (or `--k`): the Credibility of every hypothesis and paraphrase, the drop, the anomalous-drop threshold, the scenario, and the correlation of the drop with inconsistency on the held-out portion | `credibility.csv`, `credibility_summary.json` |
| 3 | [`compute_layer_distances.py`](compute_layer_distances.py) | The mean distance of consistent and inconsistent pairs at every layer, the threshold, the crossing layer and its region | `layer_distances.npz`, `layer_profile.csv`, `distance_summary.json` |

Why K is 75: [K Is Fixed at 75](../../../RESEARCH_NOTES.md#-k-is-fixed-at-75).

---

## 📐 The Rules Applied Here

- **Credibility** is the share of a query's K nearest bank neighbors, over all
  layers, whose label equals the model's prediction for that query. A
  hypothesis never counts itself, because its neighbor table was built without
  its own row.
- **The drop** is Credibility(hypothesis) minus Credibility(paraphrase). A drop
  is anomalous above the mean plus one standard deviation of all the
  combination's drops. The threshold is taken over every row, because it
  defines the rows an intervention would treat.
- **The two portions.** A fixed 20 percent of the hypotheses
  (`dknn.val_fraction: 0.2`), chosen by the CRC32 of their `pair_id`, form the
  validation portion. All paraphrases of a hypothesis fall on the same side,
  and the split is the same in every run and on every machine. The correlation,
  the drop means and shares, and the scenario are measured on the other 80
  percent, the held-out portion. Both portions come from training hypotheses,
  and neither is the dataset's validation or test split.
- **The scenario.** Let m and s be the mean and standard deviation of
  hypothesis Credibility over the held-out hypotheses, and p the mean
  Credibility of the anomalous paraphrases among them. `p < m - s` gives
  `generalization`, `p > m + s` gives `representation`, and anything between
  gives `within_normal_range`, which Step-4 turns into `classifier` when some
  paraphrase flips and `no_problem` when none does. The scenario over all rows
  is recorded as well.
- **Layer Distance** uses every row. Its threshold at each layer is the mean
  plus one standard deviation of the consistent pairs' distances. The crossing
  layer is the first layer, counted from 1, where the inconsistent pairs' mean
  distance exceeds it. Its region follows relative depth: up to L/3
  `representation`, up to 2L/3 `reasoning`, above that `classifier`. With no
  crossing, both are null.

---

## 📤 Outputs

| File | Content |
|------|---------|
| `k_selection.json` | The chosen K, the correlation of every candidate on the validation portion, and the row counts |
| `credibility.csv` | One row per paraphrase: `pair_id`, `para_idx`, `split`, `cred_hypothesis`, `cred_paraphrase`, `drop`, `anomalous_drop`, `inconsistent` |
| `credibility_summary.json` | K, the scenario on the anomalous held-out rows and over all rows, the threshold, the anomalous-row counts, the drop means and anomalous shares of consistent and inconsistent rows on the held-out portion, and the correlation of the drop with inconsistency there |
| `layer_distances.npz` | Every row's distance at every layer (float16), with `pair_ids`, `para_idx` and `inconsistent` |
| `layer_profile.csv` | One row per layer: the mean distance of consistent and inconsistent pairs, and the threshold |
| `distance_summary.json` | The number of layers, the crossing layer, the region, and the numbers of consistent and inconsistent rows |

`k_selection.json`, `credibility_summary.json`, `layer_profile.csv` and
`distance_summary.json` are in git and hold the run of the fifth seed,
`2134331396`. `credibility.csv` and `layer_distances.npz` hold a row per
paraphrase and are kept out of git.

---

## 🚀 Running It

`run_step3.py` runs the three scripts in order for the given models and
datasets, all 21 combinations when none is given, and stops at the first that
fails. A combination without Step-2's tables is skipped with a message. Each
script also runs alone:

```bash
python Research-Pipeline/PhaseA/Step-3_DkNN-and-Layer-Distance/run_step3.py --models BERT-base --datasets SNLI,MNLI
python Research-Pipeline/PhaseA/Step-3_DkNN-and-Layer-Distance/compute_credibility.py --model BERT-base --dataset SNLI --k 75
```

Steps 3 and 4 need no GPU, so while Step-2's tables exist they can be rerun
with `--steps 3,4` of `run_pipeline.py`. A full Phase A run deletes the tables
when it seals the seed, unless it is given `--keep-runtime`.
