"""How many training pairs are longer than the maximum input length, for each model.

A model reads at most training.max_seq_len tokens of a premise and hypothesis
(128 in the encoders, 256 in the decoders), and the rest is cut. This counts
the pairs of the evaluation banks that are longer. Encoders cut from the
longer of the two sentences, so mostly from the premise, and the count of the
pairs whose hypothesis is cut as well is given separately. Decoders cut from
the right, so from the hypothesis.

Only the tokenizers in Models/raw/ are used. No model is loaded and no GPU is
used. It writes results/truncation.csv.

Run:  python Research-Pipeline/Flip-Analysis/count_truncation.py
"""
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO_ROOT / "Research-Pipeline")]

from analyze_flips import CORPORA, MODELS
from common.config_loader import load_config, raw_backbone_dir

CHUNK = 20_000


def lengths(tokenizer, *sentences, **options):
    """The number of tokens of each input, without cutting."""
    ids = tokenizer(*sentences, truncation=False, verbose=False, return_attention_mask=False,
                    return_token_type_ids=False, **options)["input_ids"]
    return [len(one) for one in ids]


def count_model(tokenizer, cfg, premises, hypotheses):
    """Pairs that are cut, and pairs whose hypothesis is cut."""
    limit = cfg["training"]["max_seq_len"]
    separator = (cfg.get("tokenizer") or {}).get("pair_separator")
    # A token has at least one byte, so a pair with fewer bytes than the limit always fits.
    long_enough = [i for i, (p, h) in enumerate(zip(premises, hypotheses))
                   if len(p.encode()) + len(h.encode()) + 4 > limit]
    cut = hypothesis_cut = 0
    for start in range(0, len(long_enough), CHUNK):
        rows = long_enough[start:start + CHUNK]
        p, h = [premises[i] for i in rows], [hypotheses[i] for i in rows]
        if separator:
            total = lengths(tokenizer, [a + separator + b for a, b in zip(p, h)], add_special_tokens=False)
            over = sum(n > limit for n in total)
            cut, hypothesis_cut = cut + over, hypothesis_cut + over
        else:
            chosen = [k for k, n in enumerate(lengths(tokenizer, p, h)) if n > limit]
            if chosen:
                p, h = [p[k] for k in chosen], [h[k] for k in chosen]
                alone = lengths(tokenizer, h, add_special_tokens=False)
                read = tokenizer(p, h, truncation=True, max_length=limit)
                kept = [sum(part == 1 for part in read.sequence_ids(k)) for k in range(len(chosen))]
                hypothesis_cut += sum(a > b for a, b in zip(alone, kept))
                cut += len(chosen)
    return limit, cut, hypothesis_cut


def main():
    rows = []
    for corpus, folder in CORPORA.items():
        bank = pd.read_csv(REPO_ROOT / "Datasets" / folder / "paraphrases" / "paraphrase_bank.csv",
                           usecols=["pair_id", "premise", "hypothesis"], keep_default_na=False)
        pairs = bank.drop_duplicates("pair_id")
        premises, hypotheses = pairs["premise"].tolist(), pairs["hypothesis"].tolist()
        for model in MODELS:
            cfg = load_config(model, corpus)
            tokenizer = AutoTokenizer.from_pretrained(raw_backbone_dir(cfg))
            limit, cut, hypothesis_cut = count_model(tokenizer, cfg, premises, hypotheses)
            rows.append((corpus, model, limit, len(pairs), cut, cut / len(pairs), hypothesis_cut))
            print(f"{corpus}  {model:<17} {cut:>6,} of {len(pairs):,} pairs are cut ({100 * cut / len(pairs):.3f}%), "
                  f"the hypothesis in {hypothesis_cut:,}", flush=True)
    table = pd.DataFrame(rows, columns=["corpus", "model", "max_tokens", "pairs", "cut", "share_cut", "hypothesis_cut"])
    (HERE / "results").mkdir(exist_ok=True)
    table.to_csv(HERE / "results" / "truncation.csv", index=False, float_format="%.6g", lineterminator="\n")
    print("results/truncation.csv")


if __name__ == "__main__":
    main()
