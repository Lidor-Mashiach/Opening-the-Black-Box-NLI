# 📊 Phase B Step-4: Significance Testing

The statistical tests behind Phase B's central claim, that augmenting the
hypotheses Credibility flags lowers the fooling rate more than augmenting the
same number of random ones. Two tests at two levels, chosen to match the
measure and the data design as Dror et al. (2018) recommend, and reported
together because neither stands in for the other. The full account is in
[Statistical Tests](../../../RESEARCH_NOTES.md#-statistical-tests).

---

## 🎯 Which Tests, and Why

**Within each seed: McNemar's test.** Every arm is evaluated on the same
hypotheses with the same paraphrases, and the outcome per hypothesis is binary:
did at least one of its paraphrases flip the answer, which is the event RFR
counts. Paired binary outcomes call for McNemar's test, which uses only the
discordant hypotheses:

| | the other arm flipped it | the other arm did not |
|--|--|--|
| **targeted flipped it** | no information | favors the other arm (`c`) |
| **targeted did not** | favors targeted (`b`) | no information |

The exact binomial form is used rather than the chi-square approximation, and
it is computed in log space, because `b + c` runs into the tens of thousands,
where binomial coefficients overflow the float range.

**Beside it: a paired bootstrap.** 10,000 resamples of hypotheses, with both
arms always drawn together, give a 95 percent interval on the RFR difference.
McNemar asks whether the difference is real, the bootstrap how large it is.

Both are computed for `targeted` against `random` (the claim), against the
Phase A baseline, and against `oracle`.

**Across combinations: a sign test.** A two-sided sign test with one vote per
combination: `targeted` wins it when its RFR, averaged over the combination's
seeds, is below `random`'s. A combination whose mean difference is exactly zero
casts no vote. This is the replicability check, and on its own it discards both
the effect sizes and the pairing, so it is reported beside the per-seed tests,
not instead of them.

---

## 🔄 Where the Tests Run

The functions live in [`significance_tests.py`](significance_tests.py). Two
callers load them from that file, so every number comes from the same code:

- **When a seed is sealed.** As the last arm of a seed finishes,
  [`phase_b_gate.py`](../common/phase_b_gate.py) computes the RFR of the
  baseline and of each arm and the three comparisons, with the seed itself as
  the bootstrap seed, and writes them into the seed's Phase B record. It has to
  happen then, because the next seed overwrites the prediction tables. A record
  without these numbers is not sealed, and the seed stays pending.
- **Across seeds.**
  [`aggregate_seeds.py`](../../PhaseA/Step-4_Consistency-and-Diagnosis/README.md#-across-seeds)
  collects the per-seed tests from the records into
  `PhaseB/results/phase_b_significance_per_seed.csv`, and runs the sign test
  into `phase_b_sign_test_per_combination.csv` and `phase_b_sign_test.json`.

---

## 📥 Inputs

Only files already on disk. No model, no training and no GPU:

| Input | Where |
|-------|-------|
| Each arm's predictions | `PhaseB/results/<arm>/Step-2_Paraphrase-Inference/results/<MODEL>__<DATASET>/paraphrase_predictions.csv` |
| The baseline's predictions | `PhaseA/Step-2_Paraphrase-Inference/results/<MODEL>__<DATASET>/paraphrase_predictions.csv` |
| Gold labels | `Runtime-Data/<MODEL>/<DATASET>/paraphrases_used.csv` |

The tests stop if a prediction row has no gold label, or if any arm covers a
different set of hypotheses than `targeted`: without the same hypotheses on
both sides there is no pairing, and no paired test is valid.

---

## 📈 The Result

- `targeted` beats `random` in all 20 eligible combinations, and the sign test
  gives 20 of 20, p = 1.9e-06.
- It is below `random` in all 99 seeds, by 0.43 to 2.30 points of RFR, with an
  exact McNemar p of at most 3.8e-10 and a bootstrap interval entirely below
  zero in every seed.
- Against the baseline, `targeted` is lower in all 99 seeds, and significant in
  every one.

The oracle comparison and the rest are in
[Phase B: The Intervention](../../../RESEARCH_NOTES.md#-phase-b-the-intervention).

---

## 🚀 Running It Alone

The script also runs by itself, on the seed each combination has pending:
recorded by Phase A and not yet by Phase B. Without `--combos` it tests every
combination whose Phase A diagnosis is `generalization`:

```bash
python Research-Pipeline/PhaseB/Step-4_Significance/significance_tests.py
python Research-Pipeline/PhaseB/Step-4_Significance/significance_tests.py --combos BERT-base__SNLI --seed 1238762169
```

It writes `PhaseB/results/significance/significance_tests.csv` and
`significance_summary.json`. `--strict` refuses to run while any combination
still lacks a Phase A diagnosis. The bootstrap seed defaults to 1238762169, the
first seed of the registry, whatever seed is attached, so pass `--seed` to
match it. The numbers reported by the study are the per-seed ones in the
records, not this script's output.
