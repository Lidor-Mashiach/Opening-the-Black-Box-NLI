# 🧰 common: Shared Pipeline Logic

Every piece of logic the pipeline steps share lives here, once. The
per-combination scripts of Phase A Step-1 are thin wrappers around these
modules, the Step-2 and Step-3 scripts call them, and the Phase B arms reuse
them with their own paths.

---

## 🧭 Configuration and Paths

| Module | What it does | Used by |
|--------|--------------|---------|
| [`config_loader.py`](config_loader.py) | Merges `base.yaml`, `models/<MODEL>.yaml`, `datasets/<DATASET>.yaml` and `tuned/<MODEL>__<DATASET>.yaml`, later files winning, and applies `NLI_SEED` when it is set. Defines the pipeline's paths. `NLI_RUNTIME_ROOT`, `NLI_PHASE_DIR` and `NLI_BANK_ROOT` move the runtime, results and bank roots. `resolve_checkpoint()` returns the local Step-1 model, or else the published checkpoint the model file declares | every step |
| [`workspace.py`](workspace.py) | `clean_combo_workspace()`: deletes a combination's `Runtime-Data/<MODEL>/<DATASET>/`, its Step-2, Step-3 and Step-4 results, and the outputs of its three Phase B arms. Step-1's results, the tuned configurations and the Optuna studies are left alone | each combination's `run.py` |
| [`seed_registry.py`](seed_registry.py) | Reads `configs/seeds.json`, picks a combination's next seed from the records it already has, and writes and reads the Phase A and Phase B records, atomically, under `PhaseA/results/records/` and `PhaseB/results/records/` | `run_pipeline.py`, `record_seed.py`, `aggregate_seeds.py`, Phase B's gate and context |
| [`run_seed.py`](run_seed.py) | A shared one-seed-per-run file from before the seed registry, `Runtime-Data/run_seed.json`: `NLI_SEED` if it is set, otherwise the file, otherwise a new random seed. Under `run_pipeline.py`, `NLI_SEED` is always set, so the registry's seed is the one used | `run_phase_a.py` |

How seeds are chosen:
[Seeds and Records](../../RESEARCH_NOTES.md#-seeds-and-records).

---

## 📥 Data

| Module | What it does | Used by |
|--------|--------------|---------|
| [`data_loading.py`](data_loading.py) | Loads SNLI, MNLI and ANLI in one schema (`premise`, `hypothesis`, `label`), from the local parquet files when they exist and from the Hugging Face hub otherwise. Unlabeled rows are dropped, and ANLI's rounds are concatenated with a `round` column. `add_pair_ids()` gives every row its id | Step-1, Phase B arms, `download_datasets.py`, the paraphrase generator, Optuna, `aggregate_seeds.py` |
| [`sampling.py`](sampling.py) | Seeded, order-preserving subsets: the paraphrase pool (`paraphrases.pool_size`) and the bank cap (`sampling.max_bank_examples`), which always keeps the hypotheses that have paraphrases. Both are null in the study, so nothing is sampled | `encoding.py`, `generate_paraphrases.py` |

---

## 🧠 Models and Inference

| Module | What it does | Used by |
|--------|--------------|---------|
| [`model_utils.py`](model_utils.py) | Downloads backbones and published checkpoints into `Models/` (see [`Models/`](../../Models/README.md)), loads a model and tokenizer with the model's precision and tokenizer settings, encodes premise and hypothesis pairs, and runs batched `predict()` with labels mapped to the dataset's order. Pools each layer by `cls` (the first token) for the encoders or `eos` (the last non-padding token, its position verified) for the decoders | Steps 1 and 2, Phase B arms, Optuna, `prefetch_models.py` |
| [`rep_stream.py`](rep_stream.py) | One forward pass per batch yields both the predictions and the pooled representation of every layer, in float16. It runs under autocast in the model's mixed precision, and without autocast for the fp32 models | `encoding.py`, `paraphrase_inference.py` |
| [`dknn_engine.py`](dknn_engine.py) | The neighbor search: the bank read one layer at a time, each tile of queries compared with the whole layer by cosine similarity, and the labels of the nearest neighbors kept, nearest first, with a query's own bank row excluded when asked. Also the per-layer cosine distances and the bank's on-disk format. float16 on a CUDA GPU, NumPy otherwise | `encoding.py`, `paraphrase_inference.py` |
| [`gpu.py`](gpu.py) | `resolve_device()`: one `[DEVICE]` line naming the GPU, or, without one, whether torch is a CPU-only build or the job has no GPU. `NLI_REQUIRE_GPU=1` turns a missing GPU into an error | `model_utils.py`, `run_pipeline.py`, the paraphrase generators, Optuna |

---

## 🪜 The Steps

| Module | What it does | Used by |
|--------|--------------|---------|
| [`training.py`](training.py) | `fine_tune()`: requires the tuned overlay, reuses a training completed for the seed or resumes an interrupted one, trains with the Hugging Face Trainer, measures validation accuracy, and exports the model with its `model_card.json` to `Models/finetuned/<MODEL>__<DATASET>/`. Trains nothing for a published checkpoint | Step-1a |
| [`filtering.py`](filtering.py) | `build_filtered_dataset()`: keeps the training pairs the model classifies correctly, in `train_correct.csv` | Step-1b |
| [`encoding.py`](encoding.py) | `encode_hypothesis_bank()`: the pooled representation of every kept hypothesis at every layer, streamed into the bank. `load_bank()` opens it | Step-1c, Step-2, Phase B arms |
| [`evaluation.py`](evaluation.py) | `evaluate_baseline()`: accuracy on the validation and test splits, also added to the exported model card | Step-1d |
| [`paraphrase_inference.py`](paraphrase_inference.py) | `run_paraphrase_inference()`: intersects the evaluation bank with the model's correct set, writes `paraphrases_used.csv`, and runs the fused pass that gives every paraphrase's prediction, neighbor labels and layer distances, then the hypotheses' own neighbor tables | Step-2, Phase B arms |
| [`alignment.py`](alignment.py) | `load_aligned()`: loads Step-2's tables and predictions, checks that they line up row by row, and marks the validation portion by the CRC32 of `pair_id` | Step-3 |

What each step does with them is in its own README under
[`PhaseA/`](../PhaseA/README.md).

---

## 📝 Logging and Writing

| Module | What it does | Used by |
|--------|--------------|---------|
| [`logging_utils.py`](logging_utils.py) | `log()` and `banner()`: one line per event, `[TAG] MODEL x DATASET | message`, colored by tag. Colors are off when the output is not a terminal, unless `FORCE_COLOR=1` | nearly every script |
| [`atomic_io.py`](atomic_io.py) | Writes JSON, CSV, text and figures to a temporary file private to the process, then renames it into place, so a job reading at the same moment never sees a half-written file | `seed_registry.py`, the Step-4 scripts, the Phase B budget and arms |

---

## 📐 Conventions

- **Splits** are always `train`, `validation` and `test`. Their names on the
  Hugging Face hub are mapped in `configs/datasets/*.yaml`.
- **Labels** are 0 entailment, 1 neutral, 2 contradiction.
- **`pair_id`** is `<DATASET>-<split>-<index>`, the index zero-padded to seven
  digits, for example `SNLI-train-0000042`. Loading is deterministic, so the id
  is the same on every run and machine, and it is the join key of the whole
  pipeline.
- **The bank** on disk is `[n_layers, n_rows, dim]` in float16, one layer per
  contiguous read. The embedding layer is dropped, so index `i` is transformer
  layer `i + 1`.
- **Neighbor tables** are int8 `[rows, layers, k_max]`, nearest first.
