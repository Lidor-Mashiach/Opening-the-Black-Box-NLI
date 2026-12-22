# 🧺 Runtime-Data: The Working Data of a Run

The pipeline creates and manages this folder. It holds the working data of each
Phase A run, one folder per combination, and git keeps none of it except this
README. The sources stay in `Datasets/`, which no step writes to, and the
results go to each step's `results/` folder.

---

## 📂 What Lives Here

```
Runtime-Data/
+-- <MODEL>/
    +-- <DATASET>/
        +-- train_correct.csv          Step-1b: the training pairs this model classifies correctly
        +-- filter_stats.json          Step-1b: kept and total rows, training accuracy
        +-- hypotheses_reps.npy        Step-1c: the bank, float16 [layers, rows, dim], layer-major
        +-- hypotheses_labels.npy      Step-1c: the gold label of each bank row
        +-- hypotheses_pair_ids.npy    Step-1c: the pair_id of each bank row
        +-- hypotheses_meta.json       Step-1c: sizes, dtype, cap flag
        +-- paraphrases_used.csv       Step-2: the evaluation bank rows this model is tested on
        +-- para_neighbor_labels.npy   Step-2: int8 [rows, layers, k_max], nearest first
        +-- para_layer_distances.npy   Step-2: float16 [rows, layers], paraphrase to hypothesis
        +-- para_pair_ids.npy          Step-2: the source hypothesis of each row
        +-- para_para_idx.npy          Step-2: the paraphrase index of each row
        +-- para_preds.npy             Step-2: the model's prediction on each row
        +-- para_hypo_rows.npy         Step-2: the bank row of each row's hypothesis
        +-- hypo_neighbor_labels.npy   Step-2: the hypotheses' own neighbor tables, self-excluded
        +-- hypo_vote_rows.npy         Step-2: the bank row of each of those tables
```

The bank is by far the largest file. The paraphrases' own representations are
used inside Step-2's pass and never stored, so the neighbor tables and
distances are what Step-3 reads. When `NLI_BANK_ROOT` is set, the bank and the
Step-2 tables go to `$NLI_BANK_ROOT/<MODEL>/<DATASET>/` instead, and only the
two CSVs and `filter_stats.json` stay here. The files are described in
[Step-1](../Research-Pipeline/PhaseA/Step-1_Train-Filter-Encode/README.md) and
[Step-2](../Research-Pipeline/PhaseA/Step-2_Paraphrase-Inference/README.md).

---

## 🔄 Lifecycle

- **Reset at the start of every run.** A combination's Step-1 `run.py` deletes
  its folder here, together with its Step-2, Step-3 and Step-4 results and its
  Phase B arm outputs, so a run never mixes leftovers. The reset touches only
  that combination, so jobs of different combinations can run side by side.
- **Released when the seed is sealed.** Once Phase A has written the seed's
  record, the combination's folder is deleted. If Phase B is indicated for the
  seed, `train_correct.csv` and `paraphrases_used.csv` stay until the next
  Phase A run resets the folder: Phase B re-encodes its bank from the first and
  tests on the second. `--keep-runtime` keeps all of it
  ([Disk Policy](../RESEARCH_NOTES.md#-disk-policy-what-is-deleted-and-when)).
- **Read by later steps.** Step-4 and the Phase B significance tests read the
  gold labels from `paraphrases_used.csv` here, and the Phase B arms copy both
  CSVs from here.

---

## 📍 Elsewhere

- The Phase B arms keep their own working data in
  `Research-Pipeline/PhaseB/Runtime-Data/<arm>/<MODEL>/<DATASET>/`, deleted
  when the arm completes.
- `Runtime-Data/run_seed.json`, at the folder root, is written only by
  `PhaseA/run_phase_a.py` run without `NLI_SEED`, from the earlier
  one-seed-per-run design. `run_pipeline.py` always sets `NLI_SEED`, so a study
  run never creates it.
