"""How similar the augmentation paraphrases are to the evaluation paraphrases of the same hypothesis.

No sentence is in both banks for the same hypothesis. This goes further and
measures how many words the two sets share. The similarity of two sentences is
the number of distinct words in both of them, divided by the number of distinct
words in either of them: 0 is no word in common, and 1 is the same words.

Some similarity is expected, because every paraphrase has to keep the meaning
of its hypothesis. The evaluation paraphrases show how much: each of them is
compared with the other evaluation paraphrases of its hypothesis, in the same way.

Both banks of each corpus are read in full. No model is loaded and no GPU is
used. It writes results/bank_similarity.csv.

Run:  python Research-Pipeline/Flip-Analysis/compare_banks.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_flips import CORPORA, REPO_ROOT, RESULTS, WORD


def read_words(path):
    """The words of every paraphrase, in order, grouped by hypothesis."""
    if not path.is_file():
        raise SystemExit(f"The bank was not found: {path}\nDownload it as described in Datasets/README.md.")
    bank = pd.read_csv(path, usecols=["pair_id", "paraphrase"], keep_default_na=False)
    words = defaultdict(list)
    for pair_id, sentence in zip(bank["pair_id"], bank["paraphrase"]):
        words[pair_id].append(tuple(WORD.findall(sentence.lower().replace("\u2019", "'"))))
    return words


def compare(words, others):
    """One paraphrase against others: mean similarity, highest similarity, and whether one has the same words in order."""
    own = frozenset(words)
    values = []
    for other in others:
        shared = len(own.intersection(other))
        values.append(shared / (len(own) + len(set(other)) - shared))
    return sum(values) / len(values), max(values), words in others


def main():
    rows = []
    for corpus, folder in CORPORA.items():
        folder = REPO_ROOT / "Datasets" / folder / "paraphrases"
        evaluation = read_words(folder / "paraphrase_bank.csv")
        augmentation = read_words(folder / "augmentation_bank.csv")
        compared = {
            "augmentation": [compare(words, evaluation[pair_id])
                             for pair_id, group in augmentation.items() for words in group],
            "evaluation": [compare(words, group[:i] + group[i + 1:])
                           for group in evaluation.values() if len(group) > 1 for i, words in enumerate(group)],
        }
        for name, values in compared.items():
            mean, closest, same = np.array(values, dtype=float).T
            rows.append((corpus, name, len(values), mean.mean(), closest.mean(), np.median(closest),
                         (closest >= 0.8).mean(), int(same.sum()), same.mean()))
            print(f"{corpus}  {name:<13} mean {mean.mean():.3f}   closest {closest.mean():.3f}   "
                  f"closest is 0.8 or more {100 * (closest >= 0.8).mean():.1f}%   "
                  f"same words in order {100 * same.mean():.2f}%", flush=True)
    table = pd.DataFrame(rows, columns=["corpus", "paraphrases", "count", "mean_similarity", "closest_mean",
                                        "closest_median", "share_closest_0.8_or_more", "same_words_in_order",
                                        "share_same_words_in_order"])
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "bank_similarity.csv", index=False, float_format="%.6g", lineterminator="\n")
    print("results/bank_similarity.csv")


if __name__ == "__main__":
    main()
