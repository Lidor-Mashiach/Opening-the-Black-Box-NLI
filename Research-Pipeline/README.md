# 🔧 Research-Pipeline

The code that runs the study: Phase A, the diagnosis, and Phase B, the
intervention, one combination and one seed at a time, on top of shared logic.
The metrics live once in [`eval_metrics/`](../eval_metrics/README.md) and the
configuration once in [`configs/`](../configs/README.md). The method and the
results are in [`RESEARCH_NOTES.md`](../RESEARCH_NOTES.md).

---

## 📂 Structure

| Path | Role |
|------|------|
| [`common/`](common/README.md) | The shared logic: configuration and paths, seeds and records, data, models, the k-NN engine, and the code behind each step |
| [`PhaseA/`](PhaseA/README.md) | The diagnosis, in four steps, from fine-tuning to the verdict and the seed's record |
| [`PhaseB/`](PhaseB/README.md) | The intervention: three arms on every seed whose verdict is `generalization`, compared with McNemar's test and a sign test |
| [`Flip-Analysis/`](Flip-Analysis/README.md) | An analysis of the flips of Phase A, by label and by kind of rewording, without a GPU 
| [`Held-Out-Evaluation/`](Held-Out-Evaluation/README.md) | The metrics of Phase A on the test splits, which no model was trained on |
| [`Signal-Comparison/`](Signal-Comparison/README.md) | Credibility next to the confidence of the model, on training and on test hypotheses |
| [`Control-Arms/`](Control-Arms/README.md) | More training arms on the last seed: without new data, with repeated data, and with a selection by low Credibility |
| [`run_pipeline.py`](run_pipeline.py) | Runs Phase A for one combination and seals the seed |

---

## 🚀 run_pipeline.py

One call runs one combination. Given more than one model or dataset, it exits.

```bash
python Research-Pipeline/run_pipeline.py --models BERT-base --datasets SNLI              # Phase A, then the seal
python Research-Pipeline/run_pipeline.py --models BERT-base --datasets SNLI --steps 3,4  # some steps only
```

1. **The seed.** It takes the combination's next seed from
   `configs/seeds.json`: the first one without a Phase A record. When every
   seed has one, there is nothing to do. `NLI_SEED` pins a seed, to reproduce a
   run or resume a requeued one, and a seed outside the registry is refused.
2. **The checks.** It reports the GPU. When Step-1 or Step-2 will run, it
   downloads any missing raw split with `download_datasets.py`, and exits if
   the evaluation paraphrase bank is missing, since the pipeline never builds
   it.
3. **The full run** (the default, `--steps 1,2,3,4`) runs Phase A's four steps
   through `PhaseA/run_phase_a.py`, then seals the seed with `record_seed.py`:
   the record, the Phase B decision and the disk release. `--keep-runtime` and
   `--keep-weights` keep either half of the disk.
4. **A partial run** (`--steps`) runs only those steps, claims no seed and
   deletes nothing.

`run_pipeline.py` does not run Phase B. Each Phase B seed runs after its Phase
A seed is sealed, as described in
[Running a Seed](PhaseB/README.md#-running-a-seed). The tables across seeds
come from
[`aggregate_seeds.py`](PhaseA/Step-4_Consistency-and-Diagnosis/README.md#-across-seeds).

---

## 🔁 Running and Extending the Study

Each combination runs its seeds one after another, in registry order. Each seed
is a chain: Phase A and its seal, then the Phase B gate. A seed that qualifies
goes on to the budget, the three arms and their seal, and an exempt one is
sealed at once. A combination's next seed starts only
after the previous chain is done, since its Phase A reset would clear what a
pending Phase B seed still reads. Once every record exists,
`aggregate_seeds.py` builds the tables. The full order is in
[Order of Operations](../RESEARCH_NOTES.md#-order-of-operations).

`run_pipeline.py` skips every seed that already has a record, so rerunning a
combination only completes its missing seeds. To add samples, append seeds to
`configs/seeds.json`. Nothing already recorded is invalidated.

---

## 📏 Design Rules

- The per-combination scripts of Step-1 only name their model and dataset and
  call [`common/`](common/README.md).
- Every metric is computed by one function in
  [`eval_metrics/`](../eval_metrics/README.md), for Phase A and for every Phase
  B arm alike.
- Every setting comes from [`configs/`](../configs/README.md).
- Phase B reuses Phase A's code with its own paths, and never writes to Phase
  A's files.
