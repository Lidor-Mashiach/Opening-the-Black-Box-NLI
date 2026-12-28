"""What the flips of Phase A look like: which way they go, and after which rewording.

It reads the predictions of all seven models on the evaluation paraphrases,
from Predictions-Export.zip, and the sentences from the evaluation banks. No
model is loaded and no GPU is used. Everything is on seed 2134331396.

Eight small tables are written to results/:

    label_transitions.csv        from which label to which label a paraphrase flips
    rewording_types.csv          the flip rate after each kind of rewording, for each corpus
    rewording_types_by_model.csv the same, for each model
    flips_shared_by_models.csv   how many of the seven models the same paraphrase flips
    rfr_by_paraphrase_count.csv  RFR by the number of paraphrases of a hypothesis
    diagnosis_80_and_100.csv     the flip ratio and the correlation on 80% and on 100% of the hypotheses
    arm_overlap.csv              how much the hypotheses of targeted and oracle overlap
    examples.csv                 six hypotheses, each with one paraphrase that flips and one that does not

Run:  python Research-Pipeline/Flip-Analysis/analyze_flips.py
"""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
EXPORT = HERE / "Predictions-Export.zip"
RESULTS = HERE / "results"
CORPORA = {"SNLI": "SNLI-Stanford_NLI", "MNLI": "MNLI-MultiGenre_NLI", "ANLI": "ANLI-Adversarial_NLI"}
MODELS = ("BERT-base", "RoBERTa-large", "DeBERTa-large", "DeBERTa-xlarge", "ModernBERT-large",
          "Qwen3-8B-Base", "Mistral-7B-v0.3")
LABELS = ("entailment", "neutral", "contradiction")

# ---------------------------------------------------------------------------
# The kinds of rewording. Fixed word lists and thresholds, no language model.
# ---------------------------------------------------------------------------
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
NEGATION = frozenset("no not never none nobody nothing nowhere neither nor without cannot".split())
QUANTITY = frozenset("all every each some any many much few several most more less least fewer only both half "
                     "always often sometimes usually rarely".split())
FUNCTION = frozenset("a an the of in on at to for from by with and or is are was were be been being it its this "
                     "that these those there he she they his her their him them as has have had do does did will "
                     "would can could".split())

TYPES = {
    "few_words_kept": "At most a third of the content words of the hypothesis are kept",
    "most_words_kept": "At least two thirds of the content words of the hypothesis are kept",
    "order_changed": "The content words that are kept come in another order",
    "negation_added": "The paraphrase has a negation word and the hypothesis has none",
    "negation_removed": "The hypothesis has a negation word and the paraphrase has none",
    "quantity_changed": "A quantity word such as all, some or more was added, removed or replaced",
    "longer": "More than 1.25 times as many words as the hypothesis",
    "shorter": "Less than 0.8 times as many words as the hypothesis",
}

# Six hypotheses chosen by hand, because both paraphrases are fluent and keep the meaning.
# (pair_id, para_idx of the paraphrase that flips some models, para_idx of the one that flips none)
EXAMPLES = {
    "SNLI": (("SNLI-train-0124091", 2, 1), ("SNLI-train-0279646", 1, 0)),
    "MNLI": (("MNLI-train-0033596", 3, 0), ("MNLI-train-0311122", 2, 1)),
    "ANLI": (("ANLI-train-0077034", 4, 0), ("ANLI-train-0135382", 0, 3)),
}


def describe(sentence):
    """The words of a sentence, its content words in order, and its negation and quantity words."""
    words = WORD.findall(sentence.lower().replace("\u2019", "'"))
    content = list(dict.fromkeys(word for word in words if word not in FUNCTION))
    negated = any(word in NEGATION or word.endswith("n't") for word in words)
    return len(words), content, frozenset(content), negated, frozenset(words) & QUANTITY


def rewording_types(hypothesis, paraphrase):
    """One 0 or 1 for each kind of rewording, in the order of TYPES. One paraphrase can have several."""
    length_h, order_h, set_h, negated_h, quantity_h = hypothesis
    length_p, order_p, set_p, negated_p, quantity_p = paraphrase
    kept = len(set_h & set_p)
    share = kept / len(set_h) if set_h else 1.0
    ratio = length_p / length_h if length_h else 1.0
    reordered = kept > 1 and [w for w in order_h if w in set_p] != [w for w in order_p if w in set_h]
    return (share <= 1 / 3, share >= 2 / 3, reordered, negated_p and not negated_h, negated_h and not negated_p,
            quantity_h != quantity_p, ratio > 1.25, ratio < 0.8)


def classify_bank(bank):
    """The kinds of rewording of every paraphrase of a bank, one column for each kind."""
    table = np.zeros((len(bank), len(TYPES)), dtype=bool)
    previous, described = None, None
    for row, (hypothesis, paraphrase) in enumerate(zip(bank["hypothesis"], bank["paraphrase"])):
        if hypothesis != previous:
            previous, described = hypothesis, describe(hypothesis)
        table[row] = rewording_types(described, describe(paraphrase))
    return table


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
class Export:
    """The exported arrays of one corpus."""

    def __init__(self, archive, corpus):
        self.archive, self.corpus = archive, corpus

    def __getitem__(self, name):
        return np.load(io.BytesIO(self.archive.read(f"{self.corpus}/{name}.npy")), allow_pickle=False)


def read_bank(corpus, export):
    """The evaluation bank, after checking that its rows are the rows of the export."""
    path = REPO_ROOT / "Datasets" / CORPORA[corpus] / "paraphrases" / "paraphrase_bank.csv"
    if not path.is_file():
        raise SystemExit(f"The evaluation bank was not found: {path}\nDownload it as described in Datasets/README.md.")
    bank = pd.read_csv(path, usecols=["pair_id", "premise", "hypothesis", "paraphrase", "label", "para_idx"],
                       keep_default_na=False)
    names = export["pair_id"].astype(str)[export["hypothesis_of_row"]]
    same = (len(bank) == len(names) and (bank["pair_id"].to_numpy(dtype=str) == names).all()
            and (bank["para_idx"].to_numpy() == export["para_idx"]).all()
            and (bank["label"].to_numpy() == export["label"]).all())
    if not same:
        raise SystemExit(f"{path} is not the bank that the predictions were made on.")
    return bank


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def within_hypothesis_ratio(flip, has_type, hypothesis):
    """The Mantel-Haenszel risk ratio, with each hypothesis as a stratum.

    It compares paraphrases of the same hypothesis only: how often those of
    this kind flip, against the other paraphrases of that hypothesis. So it
    does not depend on some hypotheses being harder than others.
    """
    size = hypothesis.max() + 1
    count = lambda chosen: np.bincount(hypothesis[chosen], minlength=size).astype(np.float64)
    n_with, n_without = count(has_type), count(~has_type)
    flips_with, flips_without = count(has_type & flip), count(~has_type & flip)
    total = np.maximum(n_with + n_without, 1)
    return (flips_with * n_without / total).sum() / (flips_without * n_with / total).sum()


def main():
    if not EXPORT.is_file():
        raise SystemExit(f"{EXPORT} was not found.")
    RESULTS.mkdir(exist_ok=True)
    transitions, types, shared, by_count, overlap, examples = [], [], [], [], [], []

    with zipfile.ZipFile(EXPORT) as archive:
        summary = pd.read_csv(io.BytesIO(archive.read("summary.csv")))
        for corpus in CORPORA:
            print(corpus, flush=True)
            export = Export(archive, corpus)
            bank = read_bank(corpus, export)
            kinds = classify_bank(bank)
            hypothesis, label = export["hypothesis_of_row"], export["label"]
            flips_of_row = np.zeros(len(bank), dtype=np.int64)
            models_of_row = np.zeros(len(bank), dtype=np.int64)

            for model in MODELS:
                predicted, anomalous = export[f"prediction__{model}"], export[f"anomalous__{model}"] == 1
                tested = predicted >= 0
                flip = tested & (predicted != label)
                flips_of_row += flip
                models_of_row += tested

                # 1. From which label to which label
                for before in range(3):
                    rows = tested & (label == before)
                    for after in range(3):
                        if after != before:
                            flipped = int((rows & (predicted == after)).sum())
                            transitions.append((corpus, model, LABELS[before], LABELS[after], int(rows.sum()), flipped))

                # 2. After which rewording
                h, f = hypothesis[tested], flip[tested]
                for number, name in enumerate(TYPES):
                    k = kinds[tested, number]
                    types.append((corpus, model, name, len(k), int(k.sum()), int(f[k].sum()), int(f[~k].sum()),
                                  within_hypothesis_ratio(f, k, h)))

                # 3. RFR by the number of paraphrases
                n_paraphrases = np.bincount(h)
                n_flips = np.bincount(h, weights=f)
                for n in range(1, 6):
                    chosen = n_paraphrases == n
                    by_count.append((corpus, model, n, int(chosen.sum()), int((n_flips[chosen] > 0).sum())))

                # 4. Targeted and oracle, as Phase B selects them
                targeted = np.zeros(len(n_paraphrases), dtype=bool)
                oracle = np.zeros(len(n_paraphrases), dtype=bool)
                targeted[hypothesis[tested & anomalous]] = True
                oracle[hypothesis[flip]] = True
                overlap.append((corpus, model, int(targeted.sum()), int(oracle.sum()), int((targeted & oracle).sum()),
                                int((n_paraphrases > 0).sum())))

            everywhere = models_of_row == len(MODELS)
            counts = np.bincount(flips_of_row[everywhere], minlength=len(MODELS) + 1)
            for pair_id, *chosen in EXAMPLES[corpus]:
                for para_idx in chosen:
                    row = np.flatnonzero((bank["pair_id"] == pair_id) & (bank["para_idx"] == para_idx))[0]
                    sentences = bank.iloc[row]
                    predictions = [LABELS[export[f"prediction__{model}"][row]] for model in MODELS]
                    examples.append((corpus, pair_id, para_idx, sentences["premise"], sentences["hypothesis"],
                                     LABELS[label[row]], sentences["paraphrase"], int(flips_of_row[row]), *predictions))
            shared += [(corpus, n, int(count), int(everywhere.sum())) for n, count in enumerate(counts)]

    # ---- from counts to shares -------------------------------------------
    t = pd.DataFrame(transitions, columns=["corpus", "model", "from", "to", "paraphrases_of_this_label", "flips"])
    t["flip_rate"] = t["flips"] / t["paraphrases_of_this_label"]
    t["share_of_all_flips"] = t["flips"] / t.groupby(["corpus", "model"])["flips"].transform("sum")

    m = pd.DataFrame(types, columns=["corpus", "model", "type", "paraphrases", "of_this_type", "flips_of_this_type",
                                     "flips_of_others", "ratio_within_hypothesis"])
    m["share_of_paraphrases"] = m["of_this_type"] / m["paraphrases"]
    m["flip_rate"] = m["flips_of_this_type"] / m["of_this_type"]
    m["flip_rate_of_others"] = m["flips_of_others"] / (m["paraphrases"] - m["of_this_type"])
    m["ratio"] = m["flip_rate"] / m["flip_rate_of_others"]
    kinds = m.groupby(["corpus", "type"], sort=False).agg(
        share_of_paraphrases=("share_of_paraphrases", "mean"), flip_rate=("flip_rate", "mean"),
        flip_rate_of_others=("flip_rate_of_others", "mean"), ratio=("ratio", "mean"),
        ratio_within_hypothesis=("ratio_within_hypothesis", "mean"),
        lowest_model=("ratio_within_hypothesis", "min"), highest_model=("ratio_within_hypothesis", "max"),
        models_above_1=("ratio_within_hypothesis", lambda values: int((values > 1).sum()))).reset_index()

    s = pd.DataFrame(shared, columns=["corpus", "models_that_flip", "paraphrases", "tested_on_all_models"])
    s["share"] = s["paraphrases"] / s["tested_on_all_models"]
    flipped_once = s[s["models_that_flip"] > 0].groupby("corpus")["paraphrases"].sum()
    s["share_of_flipping"] = np.where(s["models_that_flip"] > 0, s["paraphrases"] / s["corpus"].map(flipped_once), np.nan)

    c = pd.DataFrame(by_count, columns=["corpus", "model", "paraphrases_per_hypothesis", "hypotheses", "with_a_flip"])
    whole = c.groupby(["corpus", "model"])[["hypotheses", "with_a_flip"]].transform("sum")
    c["share_of_hypotheses"] = c["hypotheses"] / whole["hypotheses"]
    c["rfr"] = c["with_a_flip"] / c["hypotheses"]
    c["rfr_all_hypotheses"] = whole["with_a_flip"] / whole["hypotheses"]

    o = pd.DataFrame(overlap, columns=["corpus", "model", "targeted", "oracle", "in_both", "hypotheses"])
    o["share_of_targeted_in_oracle"] = o["in_both"] / o["targeted"]
    o["share_of_oracle_in_targeted"] = o["in_both"] / o["oracle"]
    o["expected_at_random"] = o["oracle"] / o["hypotheses"]

    x = pd.DataFrame(examples, columns=["corpus", "pair_id", "para_idx", "premise", "hypothesis", "gold_label",
                                        "paraphrase", "models_that_flip", *MODELS])
    d = summary[["corpus", "model", "flip_ratio_80", "flip_ratio_100", "correlation_80", "correlation_100"]]
    for name, table in (("label_transitions", t), ("rewording_types", kinds), ("rewording_types_by_model", m),
                        ("flips_shared_by_models", s), ("rfr_by_paraphrase_count", c),
                        ("diagnosis_80_and_100", d), ("arm_overlap", o), ("examples", x)):
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
        print(f"  results/{name}.csv  {len(table)} rows")

    # ---- the check against the published numbers ---------------------------
    rfr = c.groupby(["corpus", "model"])["rfr_all_hypotheses"].first()
    gap = max(abs(rfr[row.corpus, row.model] - row.rfr) for row in summary.itertuples())
    print(f"RFR of all {len(summary)} combinations against Phase A: largest difference {gap:.1e}")


if __name__ == "__main__":
    main()
