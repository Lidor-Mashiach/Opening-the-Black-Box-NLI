# 🔍 Step-2: Paraphrase Inference

Every (premise, paraphrase) pair of the combination goes through the fine-tuned
model once. That one forward pass gives the prediction and the pooled
representation at every layer. The representations are used at once, in bounded
batches, for two things: the labels of the nearest neighbors in the
representation bank at every layer, and the cosine distance to the row's own
hypothesis at every layer. They are never written to disk.

The same job then finds the nearest bank neighbors of the hypotheses
themselves, each excluding its own row. So every table Step-3 needs exists when
this step ends, and Step-3 runs on the CPU alone. The method is in
[Phase A: Method](../../../RESEARCH_NOTES.md#-phase-a-method).

---

## 📥 Input

The evaluation bank, `Datasets/<dataset>/paraphrases/paraphrase_bank.csv`,
holds up to five verified paraphrases per hypothesis and is the same for every
model. This step intersects it with the model's `train_correct.csv` from
Step-1, so only paraphrases of hypotheses the model classifies correctly enter.
Every model is therefore tested on the same paraphrases for the hypotheses it
shares with another, and the prediction on each hypothesis equals its gold
label by construction. How the bank was built and verified:
[The Paraphrase Banks](../../../RESEARCH_NOTES.md#-the-paraphrase-banks).

Without the bank, this step logs a skip and returns without failing.
`run_pipeline.py` checks for the bank before it runs Step-1 or Step-2, and
exits if it is missing.

---

## 🧮 The Bank and the Tested Population

The two play different roles. The representation bank from Step-1 holds every
training hypothesis the model classifies correctly, also those with no verified
paraphrase. It is the model's reference of what it learned correctly, so it is
not thinned to the tested hypotheses. The tested population is smaller: only
hypotheses with at least one paraphrase in `paraphrases_used.csv`. They are the
rows of `hypo_neighbor_labels.npy`, and their paraphrases are the rows of the
paraphrase tables.

---

## 📤 Outputs

| File | Where | Content |
|------|-------|---------|
| `paraphrases_used.csv` | `Runtime-Data/<MODEL>/<DATASET>/` | The per-model copy of the evaluation bank: the rows that entered |
| `para_neighbor_labels.npy` | bank folder | int8 `[rows, layers, k_max]`: the labels of the `k_max` nearest bank neighbors of each paraphrase at each layer, nearest first |
| `para_layer_distances.npy` | bank folder | float16 `[rows, layers]`: the cosine distance between each paraphrase and its hypothesis at each layer |
| `para_pair_ids.npy`, `para_para_idx.npy`, `para_preds.npy`, `para_hypo_rows.npy` | bank folder | Per row: the source hypothesis, the paraphrase index, the model's prediction, and the bank row of the hypothesis |
| `hypo_neighbor_labels.npy`, `hypo_vote_rows.npy` | bank folder | The hypotheses' own neighbor tables, each excluding its own row, and the bank row of each |
| `paraphrase_predictions.csv` | `results/<MODEL>__<DATASET>/` | `pair_id`, `para_idx`, `hypothesis_pred`, `paraphrase_pred`, `consistent`, `strict_flip` |
| `inference_stats.json` | `results/<MODEL>__<DATASET>/` | The numbers of paraphrase rows and hypotheses, the consistent and strict-flip shares, `k_max`, and the k-NN backend used |

The bank folder is `Runtime-Data/<MODEL>/<DATASET>/`, or
`$NLI_BANK_ROOT/<MODEL>/<DATASET>/` when that variable is set.

- `hypothesis_pred` is the gold label, since only correctly classified
  hypotheses enter. `consistent` is 1 when the paraphrase gets the same
  label, and `strict_flip` is 1 when the prediction flips between
  entailment and contradiction.
- `k_max` is the largest K in `dknn.k_values` in `configs/base.yaml`, 75 in
  the study. Credibility at any K up to `k_max` is read from these tables
  on the CPU, so a reanalysis never repeats the GPU pass.
- `inference_stats.json` is in git and holds the run of the fifth seed,
  `2134331396`. `paraphrase_predictions.csv` is kept out of git.
- When the seed is sealed, `Runtime-Data/<MODEL>/<DATASET>/` is deleted,
  tables included. `paraphrases_used.csv` stays if Phase B is indicated for the
  seed, because Phase B tests on it
  ([Disk Policy](../../../RESEARCH_NOTES.md#-disk-policy-what-is-deleted-and-when)).

---

## ⚡ The k-NN Engine

[`common/dknn_engine.py`](../../common/dknn_engine.py) runs the neighbor
search. It reads the bank one layer at a time, compares each tile of queries
with the whole layer by cosine similarity, and keeps the labels of the nearest
neighbors. On a CUDA GPU it computes in float16. Without one it falls back to
the same search in NumPy, which is much slower, and the step logs a warning.

Two settings in `configs/base.yaml` bound memory: `dknn.superbatch_rows`
(65,536), the query rows held in RAM before one engine pass, and
`dknn.query_tile` (4,096), the query rows in one GPU tile.

---

## 🚀 Running It

`run_step2.py` runs the given models and datasets in order, all 21 combinations
when none is given, and stops at the first that fails.
`paraphrase_inference.py` runs one combination:

```bash
python Research-Pipeline/PhaseA/Step-2_Paraphrase-Inference/run_step2.py --models RoBERTa-large --datasets ANLI
python Research-Pipeline/PhaseA/Step-2_Paraphrase-Inference/paraphrase_inference.py --model RoBERTa-large --dataset ANLI
```

In the study, Phase A runs it through `run_pipeline.py` right after Step-1 of
the same run, whose `train_correct.csv`, bank and model it reads.
