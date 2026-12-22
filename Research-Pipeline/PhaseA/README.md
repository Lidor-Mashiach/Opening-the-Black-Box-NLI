# 🔬 Phase A: Diagnosis

Does semantic inconsistency show up inside the model, in its internal
representations, and not only in its final answer? Phase A answers this for one
model, one dataset and one seed at a time, in four steps, each in its own
folder. The method is in
[Phase A: Method](../../RESEARCH_NOTES.md#-phase-a-method), and the results in
[Phase A: The Diagnosis](../../RESEARCH_NOTES.md#-phase-a-the-diagnosis).

---

## 🪜 The Four Steps

| Step | Folder | What happens | Key outputs |
|------|--------|--------------|-------------|
| 1 | [`Step-1_Train-Filter-Encode/`](Step-1_Train-Filter-Encode/README.md) | Fine-tune the model, or load its published checkpoint, keep the training pairs it classifies correctly, encode every kept hypothesis at every layer, and measure baseline accuracy | `train_correct.csv`, the representation bank, `baseline_eval.json` |
| 2 | [`Step-2_Paraphrase-Inference/`](Step-2_Paraphrase-Inference/README.md) | One GPU pass over every evaluation paraphrase: the prediction, the nearest bank neighbors at every layer, and the distance to its hypothesis at every layer | `paraphrase_predictions.csv`, the neighbor and distance tables |
| 3 | [`Step-3_DkNN-and-Layer-Distance/`](Step-3_DkNN-and-Layer-Distance/README.md) | Credibility, the drop and the scenario at K = 75, and the per-layer distance profile with its crossing layer | `credibility_summary.json`, `layer_profile.csv`, `distance_summary.json` |
| 4 | [`Step-4_Consistency-and-Diagnosis/`](Step-4_Consistency-and-Diagnosis/README.md) | RFR, SFR, PC and PA, the verdict, the report row, the seed's record, and the tables across seeds | `diagnosis.json`, `final_report.csv`, `phase_a_summary.csv` |

---

## 🎯 The Headline Result

Step-3 writes the key number to `credibility_summary.json`: the correlation, on
the held-out portion, between the Credibility drop and actual inconsistency. A
positive correlation means low Credibility marks the hypotheses whose
paraphrases will flip, before any paraphrase is shown to the model. Across the
105 runs:

- the correlation is positive in every run, from 0.104 to 0.340
- paraphrases of low-Credibility hypotheses flip 1.81 to 4.23 times as often as
  the rest
- the verdict is `generalization` in 99 runs and `classifier` in 6, so Phase B
  runs on 99 of the 105 (combination, seed) pairs

---

## 🌱 Seeds and Records

Each (combination, seed) run ends with one record,
`results/records/<MODEL>__<DATASET>/seed_<SEED>.json`, written by
[`record_seed.py`](Step-4_Consistency-and-Diagnosis/README.md#-sealing-the-seed).
It holds every number the analysis needs, so the heavy data can be deleted once
it is written, and the seed registry reads it to pick the combination's next
seed from `configs/seeds.json`. All 105 records are in
[`results/records/`](results/records), and every table across seeds is built
from them alone. More in
[Seeds and Records](../../RESEARCH_NOTES.md#-seeds-and-records).

---

## 🚀 Running It

In the study, Phase A runs through `run_pipeline.py`, one combination per call.
It takes the combination's next seed from `configs/seeds.json`, runs the four
steps, and seals the seed:

```bash
python Research-Pipeline/run_pipeline.py --models BERT-base --datasets SNLI              # Steps 1 to 4, then the seal
python Research-Pipeline/run_pipeline.py --models BERT-base --datasets SNLI --steps 3,4  # the analysis only
```

A run of only some steps claims no seed. Steps 3 and 4 read Step-2's tables,
which the seal deletes unless the full run is given `--keep-runtime`.

[`run_phase_a.py`](run_phase_a.py) runs the given steps (all four by default)
for the given models and datasets, all 21 combinations when none is given, and
stops at the first step that fails. It does not seal a seed. It uses `NLI_SEED`
if it is set, otherwise the seed in `Runtime-Data/run_seed.json`, and otherwise
draws a random seed and writes it there. A seed drawn this way is not one of
the study's seeds.

```bash
python Research-Pipeline/PhaseA/run_phase_a.py --models BERT-base --datasets SNLI,MNLI --steps 3,4
```
