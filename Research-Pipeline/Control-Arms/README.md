# 🧩 Control-Arms

Phase B trains a model for one more epoch on the original training split plus new
paraphrases, and its fooling rate falls. It compares `targeted` with `random`,
two arms with the same number of added rows. This folder adds arms that separate
the other explanations, and measures all of them also on hypotheses that no model
was trained on:

1. How much of the repair comes only from training longer?
2. Does the repair hold on new hypotheses?
3. Do added paraphrases help also where the diagnosis of Phase A said that they
   would not?
4. Does Credibility still help when the selection uses no evaluation paraphrase?

Everything here is on seed 2134331396, the fifth and last of each combination,
because only the weights of the last seed were kept.

---

## 📂 Structure

| Path | Role |
|------|------|
| [`selections.py`](selections.py) | Which rows every arm adds |
| [`check_selections.py`](check_selections.py) | Gate 4: compares the selections of all 21 combinations with `expected_selections.csv` |
| [`train_control_arm.py`](train_control_arm.py) | Starts one arm: sets its seed and its folders |
| [`control_run.py`](control_run.py) | One arm from the selection to its predictions |
| [`training.py`](training.py) | The training block of Phase B |
| [`show_training_difference.py`](show_training_difference.py) | Shows every line that differs between this block and the original |
| [`check_gate_5.py`](check_gate_5.py) | Gate 5: the repeated arms give the fooling rate of Phase B |
| [`summarize.py`](summarize.py) | Builds the exports and the tables from the finished arms |
| [`smoke_test.py`](smoke_test.py) | Runs one arm on 50 hypotheses |
| [`arms_export.py`](arms_export.py) | Writes and reads the exports, and describes what is in them |
| [`control_paths.py`](control_paths.py) | Paths, and the names and the seeds of the arms |
| `Control-Arms-Export-<CORPUS>.zip` | The predictions of every arm |
| `results/` | The tables, the gates, and `arm.json` with the metrics and the training loss of each arm |

---

## 🧪 The Arms

Every arm starts from the Phase A weights and trains for one epoch on the full
original training split plus its added rows, at 0.2 times the tuned learning rate.

| Arm | Added rows |
|-----|------------|
| `no-data` | None |
| `repeat-data` | As many rows as `targeted` adds, from the original training split itself: as many full copies as fit, and the rest drawn at random without replacement |
| `targeted` | As in Phase B: the augmentation paraphrases of the hypotheses with an anomalous drop of Credibility |
| `random` | As in Phase B: the same number of hypotheses, drawn at random |
| `low-credibility` | The augmentation paraphrases of the hypotheses with the lowest Credibility, until they reach the rows of `targeted` |

`no-data` makes fewer optimizer steps than `targeted`, because it has fewer rows.
`repeat-data` makes as many steps and sees no new sentence. `low-credibility` uses
only the Credibility of the hypothesis. It needs no evaluation paraphrase.

The number of rows is what is equal between the arms, and not the number of
hypotheses. The rule that cuts them is `trim_to_budget` of Phase B.

The seed of an arm is the run seed plus the CRC of its name, as in Phase B, so
`targeted` and `random` have the seeds that they had there. The training block is
a copy of the one in `train_arm.py`, because that script attaches only to a seed
that is still open. The copy differs in one added line, which runs the gates
between loading the weights and training them.

Two combinations did not run Phase B on this seed, because the diagnosis did not
indicate it: ModernBERT-large x SNLI and DeBERTa-xlarge x MNLI. Here they are
trained for question 3, and the column `left_out_by_the_rule` marks them.

---

## 📐 What Is Measured

| Place | Hypotheses | Paraphrases |
|-------|------------|-------------|
| `evaluation` | The population of Phase A on the training split | The evaluation bank of Phase A |
| `test_bank` | The population of the held-out evaluation on the test split | Its test bank, see [`Held-Out-Evaluation`](../Held-Out-Evaluation/README.md) |

The population is the one of the Phase A model, so all the arms are measured on
the same hypotheses. As in Phase B, a paraphrase is compared with the answer of
the arm itself on the hypothesis, and the share of hypotheses that the arm still
classifies correctly is reported next to it. Accuracy is measured on the
validation and the test split.

The hypotheses are classified by the model right after its training, and the
paraphrases after its weights were saved and loaded again. This is the order of
Phase B, so the numbers can be compared with its records.

---

## 🚦 Gates

| Gate | Where | What has to hold |
|------|-------|------------------|
| 4 | Once, before any training | All the numbers of the 21 selections are exactly the ones of `expected_selections.csv`, and the added rows are the budget that Phase B recorded |
| 1 and 1b | At the start of every arm | The loaded weights are the ones that Phase A measured |
| 5 | After `targeted` and `random` | Their RFR on the evaluation paraphrases is within 0.01 of the one that Phase B recorded |

On BERT-base x ANLI, which runs first, gate 5 decides whether any other arm is
trained. On the other combinations it is reported in `results/gates.csv`, and an
arm outside it stays in the tables.

---

## 🚀 Running It

It needs what the held-out evaluation needs, and its finished run of the same
combination.

```bash
cd Research-Pipeline/Control-Arms
python check_selections.py                                                   # gate 4
python smoke_test.py --model BERT-base                                       # one arm on 50 hypotheses
python train_control_arm.py --model BERT-base --dataset ANLI --arm targeted  # one run for each arm
python check_gate_5.py                                                       # after targeted and random of BERT-base x ANLI
python summarize.py                                                          # the exports and the tables, at any time
```

The training copy and the weights of the arm are written to `--local-disk`, and
are deleted at the end of the run. Runs of different arms can work at the same time
and in any order. The file `DONE` is written last. A folder that has it is skipped,
and a folder without it is started again.

`summarize.py` computes the tables from the exports only, so after a clone it
rebuilds all of them without a model and without a GPU. The bootstrap of a large
corpus takes minutes, so finished comparisons are kept in `results/tests/`.

---

## 📊 The Results

| File in `results/` | One row for each | What it holds |
|--------------------|------------------|---------------|
| `control_arms.csv` | combination, arm and place | Accuracy, RFR, SFR, PC, PA, the flip rate of a single paraphrase, the selected hypotheses, the added rows and the optimizer steps |
| `control_arms_tests.csv` | combination, place and pair of arms | The two RFR values, their difference with a 95% bootstrap interval (10,000 resamples), and the exact McNemar p-value |
| `gates.csv` | combination and arm | Gates 1, 1b and 5 |
| `gates/gate_4/selections.csv` | combination | The numbers of every selection |

In `control_arms.csv`, `baseline` is the model of Phase A. A row with `recorded` = 1
is an arm of Phase B on this seed, `oracle` included. It is there for comparison,
and no test uses it.
