# 🔁 Paraphrase-Generator: Building the Banks

This folder builds the two paraphrase banks of each dataset, from its train
split only: the evaluation bank, `paraphrase_bank.csv`, which is tested on and
never trained on, and the augmentation bank, `augmentation_bank.csv`, which
Phase B trains on and nothing tests on. Both are released on Hugging Face
([Released artifacts](../../RESEARCH_NOTES.md#-contributions)), so this folder
is needed only to rebuild or extend them. The pipeline only reads the finished
banks, from `Datasets/<dataset>/paraphrases/`.

Why the banks are built this way, and their numbers:
[The Paraphrase Banks](../../RESEARCH_NOTES.md#-the-paraphrase-banks). The
columns: [`Datasets/`](../../Datasets/README.md).

---

## 📂 Files

| File | What it does |
|------|--------------|
| [`generate_paraphrases.py`](generate_paraphrases.py) | Builds the evaluation bank, for whole datasets or one shard at a time |
| [`merge_shards.py`](merge_shards.py) | Assembles the evaluation bank from its shards |
| [`generate_augmentation.py`](generate_augmentation.py) | Builds the augmentation bank, against the evaluation bank |
| [`merge_augmentation_shards.py`](merge_augmentation_shards.py) | Assembles the augmentation bank from its shards, and checks it against the whole evaluation bank |
| [`verify_bank_uniqueness.py`](verify_bank_uniqueness.py) | Checks both finished banks independently of the code that built them |
| [`paraphrase_config.yaml`](paraphrase_config.yaml) | The generation and verification settings |

---

## 🪜 How a Paraphrase Is Made

The same process builds both banks, over every hypothesis in scope:

| Stage | What happens |
|-------|--------------|
| Generate | `humarin/chatgpt_paraphraser_on_T5_base` proposes 12 candidates per hypothesis in each round, by nucleus sampling with top-p 0.95, in bf16 on a GPU |
| No repeats | A per-hypothesis memory of everything already tried, compared lowercased, with whitespace collapsed and trailing `.`, `?` and `!` removed, drops a repeat before any gate runs |
| Length gate | The candidate's word count must stay within 0.6 to 1.5 times the hypothesis's |
| Double verify | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` keeps a candidate only when it and the hypothesis entail each other, and the premise with the candidate still gets the gold label, each by the top-scoring label |
| Retry rounds | Hypotheses short of the target get fresh rounds, up to 6 in all. The first samples at temperature 1.0, and each retry at 1.20 plus 0.05 per further round, with a new seed. Two consecutive retry rounds that add nothing stop the loop |
| Quota | Up to 5 per hypothesis, kept partial. A hypothesis with none verified has no rows |

For the evaluation bank the duplicate memory starts with the hypothesis. For
the augmentation bank it starts with the hypothesis and every evaluation
paraphrase that hypothesis holds, so no sentence that is tested on can be
produced for training. The generator and the verifier are downloaded once,
through a private per-job cache, into `Models/raw/paraphrase-generator/` and
`Models/raw/paraphrase-verifier/`.

---

## 🔨 The Evaluation Bank

```bash
python setup-files/Paraphrase-Generator/generate_paraphrases.py                   # every dataset without a bank
python setup-files/Paraphrase-Generator/generate_paraphrases.py --datasets SNLI   # one dataset
python setup-files/Paraphrase-Generator/generate_paraphrases.py --limit 50        # a trial on 50 hypotheses
```

A dataset can also be split into disjoint shards that run as separate jobs.
Each writes `paraphrases/shards/paraphrase_bank.partIIIofNNN.csv`, and
`merge_shards.py` then assembles the bank: it removes duplicate rows, caps each
hypothesis at the quota, renumbers `para_idx`, sorts the rows, and writes the
bank and its stats file. `--keep-parts` keeps the shard files.

```bash
python setup-files/Paraphrase-Generator/generate_paraphrases.py --datasets SNLI --num-shards 3 --shard-index 0
# ... one job per shard index ...
python setup-files/Paraphrase-Generator/merge_shards.py --datasets SNLI
```

An existing bank is never overwritten without `--rebuild`, and even then the
previous one is kept as `paraphrase_bank.backup.csv` and the new one is written
to a temporary file first. The study's evaluation banks were each built by one
unsharded run.

**A new evaluation bank resets the derived data.** An unsharded build, and
`merge_shards.py`, delete that dataset's folders in `Runtime-Data/` and its
Phase A Step-2, Step-3 and Step-4 results, for every model, since a new bank
invalidates every measurement made on the old one. An unsharded build of more
than one dataset at once deletes all of `Runtime-Data/` and all of those
results. The seed records, `configs/` and `Models/` are not touched. Shard jobs
reset nothing.

---

## ➕ The Augmentation Bank

It is built over every hypothesis the evaluation bank holds, so the evaluation
bank must exist first. The study built it in five shards per dataset:

```bash
python setup-files/Paraphrase-Generator/generate_augmentation.py --datasets SNLI --num-shards 5 --shard-index 0
# ... shard indices 1 to 4 ...
python setup-files/Paraphrase-Generator/merge_augmentation_shards.py --datasets SNLI
```

Without the shard options it builds the whole dataset in one run, writing
`augmentation_bank.csv` directly. Shards write to
`paraphrases/augmentation_shards/`. `--target` sets the quota (5 by default),
`--rebuild` regenerates an existing output, and `--limit` makes a trial run.
Building it resets nothing, since Phase A never reads it.

No tested sentence can reach it, by three layers of checks. The seeded
duplicate memory rejects a repeat before any gate. Each shard checks every kept
row against the evaluation bank and writes nothing if one collides.
`merge_augmentation_shards.py` checks the assembled bank against the whole
evaluation bank, and writes no bank if a single row collides. All three study
banks passed with zero collisions.

---

## ✅ Checking the Finished Banks

`verify_bank_uniqueness.py` imports nothing from the pipeline. For every
hypothesis it collects the hypothesis, its evaluation paraphrases and its
augmentation paraphrases, and requires every member to differ from every other,
compared both exactly and after normalization. It also checks the hypothesis
text against `raw/train.parquet`. It exits 0 when everything is unique and 1
otherwise.

```bash
python setup-files/Paraphrase-Generator/verify_bank_uniqueness.py --dataset SNLI
```

On the study's banks it compared 11,585,993 members across 1,085,056
collections and found no duplicate
([How the Banks Were Verified](../../RESEARCH_NOTES.md#-how-the-banks-were-verified)).

---

## 🔧 Settings

`paraphrase_config.yaml` holds the generation and verification settings. The
pipeline's `configs/` knows nothing about them:

| Setting | Value | Meaning |
|---------|-------|---------|
| `pool_size` | `null` | Paraphrase every train hypothesis. An integer samples that many, for a smoke test |
| `candidates_per_hypothesis` | 12 | Candidates per hypothesis in each round |
| `max_generation_rounds` | 6 | Rounds in all, counting the first |
| `early_stop_patience` | 2 | Consecutive retry rounds with nothing new before the loop stops |
| `length_ratio` | 0.6 to 1.5 | The length gate |
| `generator_model`, `generator_prompt_prefix` | the T5 paraphraser, `"paraphrase: "` | The generator and its prompt |
| `generation_batch_size` | 208, with SNLI 128, MNLI 192, ANLI 160 under `per_dataset` | Hypotheses per generation batch. SNLI's was lowered from 208 for the augmentation build |
| `verifier_batch_size` | 768 | Pairs the verifier scores per pass |
| `verifier_model` | the DeBERTa-v3 verifier | The double gate |

Two globals at the top of `generate_paraphrases.py` complete them.
`PARAPHRASES_PER_HYPOTHESIS = 5` is the quota. `DATASETS` maps each dataset to
its folder, and adding a dataset takes a line there and a
`configs/datasets/<KEY>.yaml`. The script stops if the two disagree on the
folder. `generate_augmentation.py` has its own quota,
`AUGMENTATIONS_PER_HYPOTHESIS = 5`.

---

## 🧾 The Stats Files

Each bank is written with a stats file beside it, in git while the banks are
not. They are outputs, not settings.

- **`paraphrase_bank_stats.json`**: the pool size and how many hypotheses
  reached the quota, were kept partial or verified nothing, the histograms of
  paraphrases per hypothesis and of the round in which the quota was reached,
  the rejections per gate, the length statistics, and the models, bounds,
  target and policy used.
- **`augmentation_bank_stats.json`**: the same, plus the coverage of the
  evaluation bank, the repeats the duplicate memory blocked, the collisions
  with the evaluation bank and the result of the leak check, and the evaluation
  bank's length statistics for comparison.

A GPU is needed in practice: the study's bank jobs took 211.5 GPU-hours
([Compute and Software](../../RESEARCH_NOTES.md#-compute-and-software)). Both
generators print a `[DEVICE]` line naming the GPU they found.
