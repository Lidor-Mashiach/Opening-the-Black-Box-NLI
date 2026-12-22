# 🩺 Step-4: Consistency and Diagnosis

The read-out of Phase A for one combination: the four output-consistency
metrics, the verdict from the two internal lenses of Step-3, and the
combination's row of the final report. After a full Phase A run, the seed's
record is sealed here, and the records of all seeds are aggregated here. The
method is in [Phase A: Method](../../../RESEARCH_NOTES.md#-phase-a-method).

---

## 🪜 Script Order

[`run_step4.py`](run_step4.py) runs these four scripts in order for the given
models and datasets, and stops at the first that fails:

| # | Script | What it does | Writes to `results/` |
|---|--------|--------------|--------|
| 1 | [`compute_consistency_metrics.py`](compute_consistency_metrics.py) | RFR, SFR, PC and PA, as defined in [`eval_metrics/`](../../../eval_metrics/README.md), scored against the gold labels in `paraphrases_used.csv`. It also keeps PA at thresholds 0.5 and 0.75 and the row-level RFR and SFR as diagnostics | `<MODEL>__<DATASET>/consistency_metrics.json`, and `consistency_metrics.csv` rebuilt from every combination's file |
| 2 | [`diagnose.py`](diagnose.py) | The verdict, its comparison with the layer-distance region, the low and high Credibility groups, and two figures. A combination without Step-3 results is skipped | `<MODEL>__<DATASET>/diagnosis.json`, `layer_distance_profile.png`, `credibility_groups.png` |
| 3 | [`plot_overview.py`](plot_overview.py) | One panel per combination it is given, rows by model and columns by dataset | `layer_distance_overview.png`, `credibility_overview.png` |
| 4 | [`final_report.py`](final_report.py) | One row per combination: the Step-1 accuracies, the four metrics, K, the correlation of the drop with inconsistency, the scenario, the crossing layer and region, the verdict and the Credibility groups | `<MODEL>__<DATASET>/report_row.json`, and `final_report.csv` rebuilt from every combination's row |

Each combination's own files are what later steps read. The two shared tables
are summaries for people, rebuilt from those files, so two jobs finishing
together cannot mix their rows.

---

## 🧾 The Verdict

`diagnose.py` turns the Step-3 scenario into the Credibility verdict:

| Step-3 scenario | Verdict |
|-----------------|---------|
| `generalization` | `generalization` |
| `representation` | `representation` |
| `within_normal_range`, and some paraphrase flips | `classifier` |
| `within_normal_range`, and no paraphrase flips | `no_problem` |

Only `generalization` sends the seed on to Phase B, because augmentation is a
data instrument and only that verdict says the failure is a data problem.
`diagnosis.json` also holds a recommendation for each verdict.

**The Credibility groups.** On the held-out portion, a hypothesis is in the low
group when its Credibility is below the mean minus one standard deviation of
the held-out hypotheses' Credibility. For each group, `diagnosis.json` records
the share of its paraphrase rows that flipped, the group sizes, and the
low-over-high ratio. `credibility_groups.png` draws the two shares.

---

## 🔀 When the Two Lenses Disagree

Layer Distance asks where the representations of a hypothesis and its
paraphrase separate. Credibility asks where the paraphrase lands relative to
the training data. They measure different things, so a disagreement is a
finding, not a failure: the inconsistency has more than one source.
`signals_agree` in `diagnosis.json` is true only when the verdict equals the
layer-distance region, which can happen only for `representation` and
`classifier`. Otherwise the file carries a note saying so. Only the Credibility
verdict gates Phase B.

---

## 🌱 Sealing the Seed

After a full Phase A run, `run_pipeline.py` calls
[`record_seed.py`](record_seed.py). It copies the combination's report row, its
diagnosis, its Step-3 summaries and its Step-1 files into one record,
`PhaseA/results/records/<MODEL>__<DATASET>/seed_<SEED>.json`
([records](../results/records)), and decides whether Phase B runs on the seed.
The record is written last and atomically, and the seed registry reads it as
the sign that the seed is done. A report row missing any of the four metrics,
or a missing diagnosis, is refused, and the seed stays unclaimed.

Only then does it release the combination's disk. `--keep-runtime` and
`--keep-weights` keep either half. What is deleted, and when:
[Disk Policy](../../../RESEARCH_NOTES.md#-disk-policy-what-is-deleted-and-when).
How seeds are chosen:
[Seeds and Records](../../../RESEARCH_NOTES.md#-seeds-and-records).

---

## 📊 Across Seeds

[`aggregate_seeds.py`](aggregate_seeds.py) builds every analysis table from the
records alone, so it needs no model and no runtime data, and can run at any
time:

| File | Content |
|------|---------|
| `results/phase_a_runs.csv` | One row per model, dataset and seed |
| `results/phase_a_summary.csv` | Per combination: the mean, the sample standard deviation and n of every number, and the set of verdicts, scenarios and regions seen across the seeds |

It also writes the Phase B tables to `PhaseB/results/`, described in the
[Phase B README](../../PhaseB/README.md). `--phase A` or `--phase B` limits it
to one phase. A run whose test accuracy is at most the majority-class share of
the dataset's test split plus one point is flagged `failed_run`. It stays in
`phase_a_runs.csv` and is left out of every summary and every Phase B table. No
run of the study is flagged.

---

## 📤 What Is in Git

- The files in each `<MODEL>__<DATASET>/` folder, `consistency_metrics.csv` and
  `final_report.csv` hold the run of the fifth seed, `2134331396`, of every
  combination.
- `phase_a_runs.csv` and `phase_a_summary.csv` cover all five seeds, 105 runs.

---

## 🚀 Running It

```bash
python Research-Pipeline/PhaseA/Step-4_Consistency-and-Diagnosis/run_step4.py --models BERT-base --datasets SNLI
python Research-Pipeline/PhaseA/Step-4_Consistency-and-Diagnosis/aggregate_seeds.py
```

`run_step4.py` covers all 21 combinations when none is given. Its first script
reads `paraphrases_used.csv` from `Runtime-Data/<MODEL>/<DATASET>/` for the
gold labels, so the metrics can be computed while that file exists: in the run
itself, or later if Phase B was indicated for the seed or the run was given
`--keep-runtime`.
