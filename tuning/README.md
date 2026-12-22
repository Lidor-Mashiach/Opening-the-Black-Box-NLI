# 📈 tuning: The Optuna Search

The hyperparameter search for each in-project cell. It produces settings, not a
model: every trial fine-tunes on a seeded subsample only to score one set of
values, and the winner is written to `configs/tuned/<MODEL>__<DATASET>.yaml`.
Step-1 then trains on the full training split with those values. The search as
it ran, and what each cell selected:
[Part VII: Tuning as Run](../RESEARCH_NOTES.md#-part-vii-tuning-as-run).

All 19 in-project cells have their overlay in git, so the study can be rerun
without tuning. Training refuses a cell without one rather than train on
untuned defaults. The two cells with a published checkpoint never train in
Phase A, and need none.

---

## 🚀 Running It

```bash
python tuning/run_tuning.py --model BERT-base --dataset SNLI
python tuning/run_tuning.py --model BERT-base --dataset SNLI --n-trials 50
```

`--n-trials` overrides the budget. Unless both `--model` and `--dataset` are
given, it runs every model on every dataset in sequence, with `--models` and
`--datasets` (comma-separated) limiting the lists.

A study of a published-checkpoint cell (RoBERTa-large or DeBERTa-large on MNLI)
writes an overlay too, and Phase B, whose arms do train on those cells, would
then read its learning rate from it.

A study lives in a sqlite file, so a job that stops, at a time limit or
anywhere else, resumes from its finished trials when it is run again. The
study's cluster job files carry personal cluster details and are not in the
repository.

---

## 🧮 The Search

The settings live under `tuning:` in
[`configs/base.yaml`](../configs/base.yaml):

| Element | Setting |
|---|---|
| Objective | validation accuracy, maximized |
| Proxy | 50,000 seeded training rows per trial (`train_subsample`), scored on 5,000 seeded validation rows (`val_subsample`), all 3,200 on ANLI |
| Sampler | TPE, seeded |
| Pruner | the median pruner, active once 8 trials have completed (`n_startup_trials`). It can stop a trial after its first epoch: epochs are reported from step 1, so `n_warmup_steps: 1` holds nothing back. 3,464 of the 4,397 pruned trials across the 19 cells stopped there |
| Budget | 100 completed trials (`n_trials`). Pruned and failed trials do not count |
| Attempt cap | 5 times the remaining budget, per job (`attempt_cap_multiplier`) |
| Patience | a job stops after 40 completed trials with no new best (`patience`), counted from the accuracy already in the overlay. A resumed job starts the count again |
| Warm start | a new study first runs the overlay's configuration and up to 5 of the best from earlier studies of the cell (`warm_start_trials`) |

| Hyperparameter | Values | Scale |
|---|---|---|
| `learning_rate` | BERT-base 1e-5 to 6e-5, large encoders 3e-6 to 2e-5, decoders 1e-6 to 1.2e-5 | log-uniform |
| `warmup_ratio` | 0.02 to 0.20 | uniform |
| `epochs` | 2 to 4 | integer |
| `weight_decay` | 0.01, 0.1 | categorical |
| `label_smoothing_factor` | 0.0, 0.05, 0.1 | categorical |
| `gradient_accumulation_steps` | BERT-base 1 or 2, large encoders 1, 2 or 4, decoders 4, 8 or 16 | categorical |

A model takes the decoder ranges when its pooling is `eos`, the BERT-base
ranges when its own batch size is 32 or more, and the large-encoder ranges
otherwise. The per-device batch is fixed per model, 32 for BERT-base, 16 for
the large encoders, 8 for DeBERTa-xlarge and 4 for the decoders, so the
effective batch is searched through gradient accumulation.

---

## 🔒 Nothing Proven Is Lost

- **Study identity.** A study is named `<MODEL>__<DATASET>__<space id>`, the id
  a fingerprint of the resolved search space. Changing a range or an option
  list in `configs/base.yaml` opens a new study in the same sqlite file, and
  earlier studies stay there.
- **The overlay is never downgraded.** It records the accuracy it reached under
  `tuned_meta`, is rewritten live on every strict improvement, and is never
  overwritten by a worse result, so it always holds the best configuration
  measured for the cell.
- **Self-contained.** The overlay also records the training values that are
  fixed per model, so Step-1 trains with exactly the configuration the study
  scored.

---

## 📤 Outputs

| File | Content |
|------|---------|
| `configs/tuned/<MODEL>__<DATASET>.yaml` | The product: the winning `training:` block and `tuned_meta`. `load_config()` merges it last, so nothing is copied by hand |
| `tuning/results/<MODEL>__<DATASET>/optuna.db` | Every study of the cell, with every trial. Resuming reads it |
| `tuning/results/<MODEL>__<DATASET>/best_params.yaml` | The best trial of the job's study, and any search-range edges it touched |
| `tuning/results/<MODEL>__<DATASET>/trials.csv` | The trial history of the job's study |

All of them are in git. `best_params.yaml` and `trials.csv` are written at the
end of a job, so a job stopped from outside, at a time limit for example,
leaves neither. Five cells have neither in git (the three Qwen3-8B-Base cells
and Mistral-7B-v0.3 on MNLI and ANLI), and their `optuna.db` holds every trial.
