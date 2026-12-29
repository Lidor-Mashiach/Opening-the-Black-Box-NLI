"""Build the paraphrase bank of a test split.

The process is the one that built the evaluation bank of the training split:
the same generator, verifier, settings, gates and seed, through the same
functions of setup-files/Paraphrase-Generator/generate_paraphrases.py. Only the
split is different.

Some hypotheses end with no paraphrase. They go through the same process once
more without the gold label gate, into a separate file that is never mixed with
the main bank.

Writes, in banks/<DATASET>/:
    test_bank.csv                        the main bank
    test_bank_stats.json                 the same fields as paraphrase_bank_stats.json
    test_bank_no_label_gate.csv          only hypotheses that the main bank does not cover
    test_bank_no_label_gate_stats.json
    train_overlap.json                   test pairs that also appear word for word in training

Run:  python build_test_bank.py --dataset ANLI
"""
import argparse
import os
import sys

import held_out                                      # first, it sets the import paths
import numpy as np
import pandas as pd
import torch

from common import atomic_io, data_loading
from common.gpu import resolve_device
from common.sampling import deterministic_pool_sample

generator_script = held_out.load_script(
    held_out.REPO_ROOT / "setup-files" / "Paraphrase-Generator" / "generate_paraphrases.py")

BANK_COLUMNS = ["pair_id", "premise", "hypothesis", "paraphrase", "label", "para_idx"]


class WithoutLabelGate:
    """The verifier with one gate open: any relation to the premise is accepted."""

    def __init__(self, verifier):
        self.verifier = verifier

    def verify_batch(self, premises, hypotheses, candidates, gold_labels):
        equivalent, _ = self.verifier.verify_batch(premises, hypotheses, candidates, gold_labels)
        return equivalent, np.ones_like(equivalent)


def paraphrase(records, generator, verifier, cfg):
    """Fill every hypothesis toward the quota. Returns the rows and their statistics."""
    settings = cfg["paraphrases"]
    quota = settings["per_hypothesis"]
    bounds = (float(settings["length_ratio"]["min"]), float(settings["length_ratio"]["max"]))
    counters = {"rejected_length": 0, "rejected_equivalence": 0, "rejected_relation": 0, "accepted": 0}
    verified = {r["pair_id"]: [] for r in records}
    tried = {r["pair_id"]: {generator_script._normalize(r["hypothesis"])} for r in records}
    fill_round = generator_script.fill_quota_over_rounds(
        records, generator, verifier, verified, tried, quota, settings["generation_batch_size"],
        bounds, counters, int(settings["max_generation_rounds"]), cfg["seed"], cfg["dataset_key"],
        patience=int(settings["early_stop_patience"]))

    rows = [{**{k: r[k] for k in ("pair_id", "premise", "hypothesis", "label")},
             "paraphrase": text, "para_idx": i}
            for r in records for i, text in enumerate(verified[r["pair_id"]][:quota])]
    bank = pd.DataFrame(rows, columns=BANK_COLUMNS)

    counts = pd.Series([len(v) for v in verified.values()], dtype=int)
    rounds = pd.Series(list(fill_round.values()), dtype=int)
    hypothesis_words = bank["hypothesis"].str.split().str.len()
    paraphrase_words = bank["paraphrase"].str.split().str.len()
    stats = {
        "dataset": cfg["dataset_key"],
        "split": "test",
        "generator_model": settings["generator_model"],
        "verifier_model": settings["verifier_model"],
        "target_paraphrases_per_hypothesis": quota,
        "policy": "keep partial (at least 1), only hypotheses with 0 verified are dropped",
        "length_ratio_bounds": list(bounds),
        "pool_size": len(records),
        "max_generation_rounds": int(settings["max_generation_rounds"]),
        "hypotheses_kept": int((counts > 0).sum()),
        "hypotheses_at_full_quota": int((counts == quota).sum()),
        "hypotheses_partial": int(((counts > 0) & (counts < quota)).sum()),
        "paraphrase_count_histogram": {str(k): int(v) for k, v in counts.value_counts().sort_index().items()},
        "fill_rounds_histogram": {str(k): int(v) for k, v in rounds.value_counts().sort_index().items()},
        "hypotheses_dropped_zero_verified": int((counts == 0).sum()),
        "paraphrase_rows": len(bank),
        "gate_rejections": {k: v for k, v in counters.items() if k != "accepted"},
        "length_stats": {
            "hypothesis_mean_words": round(float(hypothesis_words.mean()), 2),
            "hypothesis_std_words": round(float(hypothesis_words.std()), 2),
            "paraphrase_mean_words": round(float(paraphrase_words.mean()), 2),
            "paraphrase_std_words": round(float(paraphrase_words.std()), 2),
            "mean_length_ratio": round(float((paraphrase_words / hypothesis_words).mean()), 3),
        } if len(bank) else None,
        "shard": None,
    }
    return bank, stats


def seed_everything(cfg):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])


def main(dataset, smoke=None):
    if "NLI_SEED" in os.environ:
        sys.exit("STOP: NLI_SEED is set. The training bank was built with the seed of configs/base.yaml, "
                 "and this bank has to use the same one. Run: unset NLI_SEED")
    folder = held_out.start_folder(held_out.bank_dir(dataset, smoke))
    if folder is None:
        return

    cfg = generator_script.load_generator_config(dataset)
    test = data_loading.add_pair_ids(data_loading.load_nli(cfg, "test"), cfg, "test")
    pool = deterministic_pool_sample(
        test.to_pandas()[["pair_id", "premise", "hypothesis", "label"]], cfg)

    train = data_loading.load_nli(cfg, "train")
    train_pairs = set(zip(train["premise"], train["hypothesis"]))
    shared = sum(pair in train_pairs for pair in zip(pool["premise"], pool["hypothesis"]))
    atomic_io.write_json(folder / "train_overlap.json", {
        "dataset": dataset, "test_pairs": len(pool), "also_in_training": shared,
        "share": shared / len(pool)})
    print(f"[bank] {dataset}: {shared} of {len(pool)} test pairs also appear word for word in training")

    if smoke:
        pool = pool.head(held_out.SMOKE_HYPOTHESES)
    records = pool.to_dict("records")

    device = resolve_device("test paraphrase bank")
    seed_everything(cfg)
    generator = generator_script.ParaphraseGenerator(cfg, device)
    verifier = generator_script.EntailmentVerifier(cfg, device)

    bank, stats = paraphrase(records, generator, verifier, cfg)
    atomic_io.to_csv(bank, folder / "test_bank.csv", index=False)
    atomic_io.write_json(folder / "test_bank_stats.json", stats)
    print(f"[bank] {dataset}: {stats['hypotheses_kept']} of {len(records)} hypotheses are covered, "
          f"{len(bank)} paraphrases")

    covered = set(bank["pair_id"])
    uncovered = [r for r in records if r["pair_id"] not in covered]
    seed_everything(cfg)
    extra, extra_stats = paraphrase(uncovered, generator, WithoutLabelGate(verifier), cfg)
    extra_stats["policy"] = "only hypotheses that test_bank.csv does not cover, without the gold label gate"
    atomic_io.to_csv(extra, folder / "test_bank_no_label_gate.csv", index=False)
    atomic_io.write_json(folder / "test_bank_no_label_gate_stats.json", extra_stats)
    print(f"[bank] {dataset}: without the gold label gate, {extra_stats['hypotheses_kept']} of the other "
          f"{len(uncovered)} hypotheses have a paraphrase")

    held_out.finish_folder(folder)
    print(f"[bank] {dataset}: BANK READY")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=held_out.DATASETS)
    parser.add_argument("--smoke", metavar="NAME", help="50 hypotheses, into smoke/NAME/")
    args = parser.parse_args()
    main(args.dataset, args.smoke)
