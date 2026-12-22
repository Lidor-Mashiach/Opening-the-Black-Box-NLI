# 🔨 Phase B: Can Credibility Guide a Repair?

Phase A showed that a Credibility drop predicts which hypotheses' paraphrases
will flip. Phase B asks the constructive question: if the signal points at
vulnerable hypotheses, does augmenting the training data for THOSE hypotheses
help more than augmenting with the same amount of data chosen at random? The
method is in [Phase B: Method](../../RESEARCH_NOTES.md#-phase-b-method), and
the results in
[Phase B: The Intervention](../../RESEARCH_NOTES.md#-phase-b-the-intervention).

---

## 🚦 The Gate

Phase B runs on a (combination, seed) only when that seed's Phase A verdict is
`generalization`, the one verdict that says the failure is a data problem,
which augmentation can address. The gate is read per seed, from the seed's
Phase A record, so a combination can qualify on one seed and not on another. In
the study it ran on 99 of the 105 seeds, across 20 combinations. The six exempt
seeds, all five of DeBERTa-xlarge x MNLI and one of ModernBERT-large x SNLI,
returned `classifier`.

An exempt seed still gets a Phase B record, with `needs_phase_b` false, so it
counts as closed rather than pending. The set of eligible combinations is
derived from Phase A's diagnoses by
[`common/eligibility.py`](common/eligibility.py), never typed by hand. More in
[Phase B Gating Is per Seed](../../RESEARCH_NOTES.md#-phase-b-gating-is-per-seed-not-per-combination).

---

## 🧪 The Three Arms

Each arm continues training the seed's Phase A model on added paraphrases of
the hypotheses it selects, and is measured on the same evaluation paraphrases as
Phase A, which reword training hypotheses:

| Arm | Hypotheses selected | How many | Question it answers |
|-----|---------------------|----------|---------------------|
| `targeted` | every hypothesis with at least one paraphrase that showed an anomalous Credibility drop | all of them | the claim |
| `random` | drawn at random from every tested hypothesis, consistent ones included | as many as `targeted` selected | separates "the signal is informative" from "more data helps" |
| `oracle` | every hypothesis with at least one paraphrase that actually flipped | all of them | a reference for selection by observed failure |

The claim is not that `targeted` beats the untouched baseline, since adding any
data might do that. It is that `targeted` beats `random`, the one comparison in
which the amount of added data is held constant.

**Selection is by Credibility alone for `targeted`**, never by whether a
paraphrase flipped. Choosing hypotheses that already failed and then reporting
that they fail less would be a tautology, so the targeted set holds both
hypotheses that went on to flip and hypotheses that did not.

**The oracle selects on the outcome itself.** It augments exactly the
hypotheses whose evaluation paraphrases flipped, the very events RFR then
counts. It is a reference for selection by observed failure, not the method
under test, and it is not a ceiling. `targeted` reads the same evaluation
paraphrases through their Credibility and does not use the flip label, although
a flip can itself change the drop.

Each selected hypothesis contributes its paraphrases from the augmentation
bank, `Datasets/<dataset>/paraphrases/augmentation_bank.csv`, each entering
training as the original premise, the paraphrase and the original gold label,
appended to the original training split. Selection lives in
[`common/select_hypotheses.py`](common/select_hypotheses.py).

---

## 📏 The Row Budget

The augmentation bank keeps whatever verified, so two arms could end up with
different numbers of rows simply because their sentences paraphrased more
easily.
[`Step-1_Arm-Budget/compute_arm_budget.py`](Step-1_Arm-Budget/compute_arm_budget.py)
therefore trims `targeted` and `random` to the smaller of their two row counts.
It removes the highest paraphrase index first across all hypotheses, so every
hypothesis loses its fifth paraphrase before any loses its fourth. `oracle`
keeps its own count, because forcing the claim down to a reference's size would
cut the claim to fit the reference.

The budget is written per combination to
`generated/<DATASET>/<MODEL>__<DATASET>/arm_budget.json`, with the Phase A seed
it was computed for. An arm refuses a budget computed for another seed.

---

## 🔒 What Is Held Fixed

The arms must differ in exactly one way, which hypotheses were augmented:

| Quantity | Value |
|----------|-------|
| Tested paraphrases | Phase A's `paraphrases_used.csv` for that seed, copied verbatim |
| Bank hypotheses | Phase A's, re-encoded through the arm's weights. The augmentation paraphrases never enter the bank |
| K | 75, as in Phase A. Each arm also records the K it would have chosen, and does not use it |
| Starting weights | the seed's Phase A weights, or the published checkpoint for the two MNLI cells that use one |
| Schedule | one epoch at 0.2 of the tuned learning rate (`--epochs 1.0`, `--lr-scale 0.2`) |
| Seed | `(Phase A seed + crc32(arm name)) mod (2^31 - 1)`, so only the random draw differs |

Each arm re-predicts every tested hypothesis with its own weights, and
consistency is measured against that answer rather than the gold label, since
fine-tuning can make a model get a previously correct hypothesis wrong. Each
arm also reports its accuracy on the dataset's validation and test splits, so a
consistency gain bought by damaging the model would be visible.

---

## 🧱 Isolation From Phase A

Phase A's working data, weights and results are the baseline, so they are read
through absolute paths and never written. Before any path is resolved, each arm
points `NLI_RUNTIME_ROOT` at `PhaseB/Runtime-Data/<arm>/` and `NLI_PHASE_DIR`
at `PhaseB/results/<arm>/`, and pins `NLI_SEED` to its arm seed. Each arm
clears its own folders when it starts, so a rerun never inherits a partial
attempt, and an arm refuses to run when the Phase A weights on disk were
trained under a different seed than the pending record.

No sentence Phase A tests on can reach a Phase B training set. The augmentation
bank is built with three layers of protection against the evaluation bank, and
a collision found by any check stops the build
([How the Banks Were Verified](../../RESEARCH_NOTES.md#-how-the-banks-were-verified)).

---

## 🚀 Running a Seed

Phase B runs per combination, on its pending seed: the first seed with a Phase
A record and no Phase B record. The augmentation bank must already exist. The
study ran these steps as SLURM jobs, which are not part of the repository:

1. **Decide.** `phase_b_gate.py --decide` exits 0 when Phase B runs on the
   pending seed, 10 when it is not indicated, and 20 when nothing is pending.
   On 10, `--seal` records the exemption and the seed is done.
2. **Budget.** `compute_arm_budget.py` fixes the row budget for the pending
   seed.
3. **Arms.** The three `train_arm.py` runs are independent and can run in
   parallel. Each one writes its `arm_summary.json`, then deletes its working
   data and its own fine-tuned weights.
4. **Seal.** `phase_b_gate.py --seal` after each arm exits 2 while another arm
   is still missing, and 0 once the last one has finished. That last call
   computes every metric of the baseline and of each arm and the per-seed
   significance tests, writes the seed's record, and deletes the seed's Phase A
   weights.

```bash
python Research-Pipeline/PhaseB/common/phase_b_gate.py --model BERT-base --dataset SNLI --decide
python Research-Pipeline/PhaseB/Step-1_Arm-Budget/compute_arm_budget.py --dataset SNLI --combos BERT-base__SNLI
python Research-Pipeline/PhaseB/Step-2_Train-Arms/train_arm.py --model BERT-base --dataset SNLI --arm targeted
python Research-Pipeline/PhaseB/common/phase_b_gate.py --model BERT-base --dataset SNLI --seal
# ... the same two lines for --arm random and --arm oracle
python Research-Pipeline/PhaseB/common/phase_b_gate.py --status
```

Do not start a combination's next Phase A seed while its Phase B seed is
pending: Phase A's workspace reset clears the arms' outputs and the two files
Phase B reads, and its training replaces the weights the arms continue from.
Once the records exist,
[`aggregate_seeds.py`](../PhaseA/Step-4_Consistency-and-Diagnosis/README.md#-across-seeds)
builds the Phase B tables.

---

## 📂 Folders and Outputs

| Path | Holds |
|------|-------|
| `Step-1_Arm-Budget/` | `compute_arm_budget.py` |
| `Step-2_Train-Arms/` | `train_arm.py`, one arm of one combination end to end |
| [`Step-4_Significance/`](Step-4_Significance/README.md) | the McNemar, bootstrap and sign-test functions |
| `common/` | the gate and seal (`phase_b_gate.py`), the attachment to Phase A and the arm paths (`phaseb_context.py`), eligibility and selection |
| `generated/<DATASET>/<MODEL>__<DATASET>/arm_budget.json` | the row budget of the last seed budgeted |
| `results/<arm>/Step-0_Arm/results/<MODEL>__<DATASET>/arm_summary.json` | the arm's seeds, rows, accuracy and K |
| `results/<arm>/Step-2_Paraphrase-Inference/` and `results/<arm>/Step-3_DkNN-and-Layer-Distance/` | the arm's predictions and its Credibility and layer-distance results, in Phase A's layout |
| `results/records/<MODEL>__<DATASET>/seed_<SEED>.json` | one Phase B record per seed, 105 in all, 6 of them exemptions |
| `results/phase_b_*.csv`, `results/phase_b_sign_test.json` | the tables across seeds, from `aggregate_seeds.py` |

The arm files in git hold each combination's fifth seed, `2134331396`.
ModernBERT-large x SNLI has none, because its fifth seed was exempt and the
Phase A run of that seed cleared the arm folders.
