"""Build the DATASET-level AUGMENTATION bank - the second static, shareable asset.

WHAT THIS IS, AND HOW IT DIFFERS FROM THE EVALUATION BANK
    Two banks now exist per dataset, built by the same generator, the same
    gates and the same verifier, from the same anchor:

        paraphrase_bank.csv    the EVALUATION bank - TESTED on, never trained on
        augmentation_bank.csv  the AUGMENTATION bank - TRAINED on, never tested on

    Both are rewordings OF THE HYPOTHESIS, verified against
    (premise, hypothesis). Neither is ever a paraphrase of a paraphrase: that
    would drift from the anchor and its gold label would stop being
    trustworthy.

    The ONLY difference is the duplicate memory. The evaluation bank seeds it
    with the hypothesis alone. This bank seeds it with the hypothesis AND with
    every evaluation paraphrase that hypothesis already holds, so a sentence
    the evaluation bank already contains can never be produced here.

WHY IT MOVED OUT OF PHASE B
    It used to be generated inside Phase B, for the union of whatever arms of
    whatever combinations happened to be eligible in that run. That made the
    augmentation pool a function of the model roster: add a model, and the
    pool no longer covers what the experiment needs. Built here instead, over
    EVERY hypothesis in the evaluation bank, the pool is model-independent and
    complete - any arm of any combination of any model, present or future,
    finds its hypotheses already covered.

COVERAGE
    Every pair_id in the evaluation bank. A hypothesis absent from that bank
    verified zero evaluation paraphrases, so it can never be tested and no arm
    can ever select it - covering it here would produce rows nothing consumes.

SHARDING
    Five disjoint contiguous slices of the same ordered pair_id list, cut by
    floor division (start = i*n//5, end = (i+1)*n//5). The slices are exactly
    covering whether or not n divides by five: the last shard absorbs the
    remainder, and no pair_id can be dropped or duplicated at a seam.

ANTI-LEAK, IN THREE LAYERS
    1. the seeded `tried` memory rejects a repeat BEFORE any gate runs
    2. this script re-checks every kept row against the evaluation bank and
       aborts if one collided
    3. merge_augmentation_shards.py re-checks the assembled bank globally
    Any one of them failing stops the run rather than writing a leaked row.

Output:  Datasets/<dataset>/paraphrases/augmentation_bank.csv
         (pair_id, premise, hypothesis, paraphrase, label, para_idx)
         + augmentation_bank_stats.json

Run:  python generate_augmentation.py --datasets SNLI --shard-index 0 --num-shards 5
      python generate_augmentation.py --datasets SNLI          (single unsharded run)
      python generate_augmentation.py                          (every dataset, in sequence)
"""
import argparse
import json
import os
import sys
from pathlib import Path

# Same allocator setting as the evaluation-bank generator, for the same reason:
# generation is the memory-spiky phase and fragmentation strands reserved blocks.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline"),
                str(Path(__file__).resolve().parent)]

import numpy as np
import pandas as pd
import torch

from common.gpu import resolve_device
from common.logging_utils import banner, log

# The evaluation-bank generator IS the definition of a valid paraphrase: the
# gates, the verifier, the round loop and the normalisation all come from it.
# A second copy of that logic would silently drift from the bank it must not
# collide with.
import generate_paraphrases as G

BANK_COLUMNS = ["pair_id", "premise", "hypothesis", "paraphrase", "label", "para_idx"]

# Target augmentation paraphrases per hypothesis. The pilot measured 4.80 to
# 4.95 actually landing once the evaluation bank has taken its five, so the
# full quota is affordable rather than aspirational.
AUGMENTATIONS_PER_HYPOTHESIS = 5

DEFAULT_NUM_SHARDS = 5


class _GuardedSet(set):
    """`tried` memory that counts the repeats it blocks.

    The generator checks `key in tried[pid]` before every gate. Subclassing
    the set instruments that check without touching the generator. What it
    blocks is either a candidate this run already produced, or - the case that
    matters - one identical to a sentence the EVALUATION bank already holds,
    which is a sentence Phase A tests on.
    """
    blocked = 0

    def __contains__(self, item):
        hit = super().__contains__(item)
        if hit:
            _GuardedSet.blocked += 1
        return hit


def augmentation_bank_csv(dataset_key):
    """The augmentation bank, beside the evaluation bank it must not collide with."""
    return G.registry_bank_csv(dataset_key).with_name("augmentation_bank.csv")


def shard_paths(dataset_key, shard_index, num_shards):
    """Output CSV + stats path for a shard, or the final bank when unsharded.

    Shards live in their own subdirectory so they can never sit next to, or be
    confused with, either finished bank.
    """
    final = augmentation_bank_csv(dataset_key)
    if num_shards and num_shards > 1:
        csv = (final.parent / "augmentation_shards" /
               f"augmentation_bank.part{shard_index:03d}of{num_shards:03d}.csv")
        stats = csv.with_name(csv.name[:-4] + "_stats.json")
    else:
        csv = final
        stats = final.parent / "augmentation_bank_stats.json"
    return csv, stats


def load_evaluation_bank(dataset_key):
    """The evaluation bank, READ-ONLY: the anchor text and what already exists.

    Returns (records, existing) where records carry the premise, hypothesis and
    gold label per pair_id, and existing maps pair_id to the evaluation
    paraphrases that hypothesis already holds. `existing` is what makes the
    anti-leak seeding possible.
    """
    bank_csv = G.registry_bank_csv(dataset_key)
    if not bank_csv.exists():
        raise SystemExit(
            f"[augmentation] no evaluation bank at {bank_csv}\n"
            f"          The augmentation bank is built AGAINST the evaluation "
            f"bank - its duplicate guard is seeded from it, so the evaluation "
            f"bank must exist first. Run generate_paraphrases.py for "
            f"{dataset_key}.")
    bank = pd.read_csv(bank_csv, keep_default_na=False)
    bank["pair_id"] = bank["pair_id"].astype(str)

    records, existing = [], {}
    for pid, group in bank.groupby("pair_id", sort=False):
        first = group.iloc[0]
        records.append({"pair_id": pid,
                        "premise": str(first["premise"]),
                        "hypothesis": str(first["hypothesis"]),
                        "label": int(first["label"])})
        existing[pid] = [str(t) for t in group["paraphrase"]]
    return records, existing


def generate_for_dataset(dataset_key, generator, verifier, cfg, target,
                         shard_index=None, num_shards=None, rebuild=False,
                         limit=None):
    sharded = bool(num_shards and num_shards > 1)
    out_csv, stats_path = shard_paths(dataset_key, shard_index, num_shards)
    if out_csv.exists() and not rebuild:
        what = f"shard {shard_index + 1}/{num_shards}" if sharded else "bank"
        log("SKIP", f"augmentation {what} already exists at {out_csv} - "
            f"protected like the evaluation bank, regenerate with --rebuild",
            dataset=dataset_key)
        return None

    banner("AUGMENT", "building the static augmentation bank"
           + (f" (shard {shard_index + 1}/{num_shards})" if sharded else ""),
           dataset=dataset_key)

    records, existing = load_evaluation_bank(dataset_key)
    total = len(records)
    log("AUGMENT", f"evaluation bank holds {total:,} hypotheses and "
        f"{sum(len(v) for v in existing.values()):,} paraphrases - EVERY "
        f"hypothesis is augmented", dataset=dataset_key)

    if limit is not None:
        records = records[:limit]

    if sharded:
        start = shard_index * len(records) // num_shards
        end = (shard_index + 1) * len(records) // num_shards
        records = records[start:end]
        log("AUGMENT", f"shard {shard_index + 1}/{num_shards}: hypotheses "
            f"[{start:,}:{end:,}) of {total:,} -> {len(records):,} in this job",
            dataset=dataset_key)

    if not records:
        raise SystemExit(f"[augmentation] shard {shard_index} of {dataset_key} "
                         f"is empty - fewer hypotheses than shards?")

    # ---- the duplicate memory, seeded against the evaluation bank ---------
    verified = {r["pair_id"]: [] for r in records}
    tried = {}
    for r in records:
        pid = r["pair_id"]
        guard = _GuardedSet()
        guard.add(G._normalize(r["hypothesis"]))     # never echo the anchor
        for text in existing[pid]:                   # never repeat an evaluation row
            guard.add(G._normalize(text))
        tried[pid] = guard
    _GuardedSet.blocked = 0

    # ---- generate, through the evaluation bank's own gates ---------------
    length_bounds = (float(cfg["paraphrases"]["length_ratio"]["min"]),
                     float(cfg["paraphrases"]["length_ratio"]["max"]))
    gen_bs = cfg["paraphrases"]["generation_batch_size"]
    max_rounds = int(cfg["paraphrases"].get("max_generation_rounds", 6))
    patience = int(cfg["paraphrases"].get("early_stop_patience", 2))

    # Seed offset by shard so concurrent shards draw different candidates
    # while each one stays reproducible on its own.
    seed = int(cfg["seed"]) + (shard_index or 0)
    torch.manual_seed(seed)
    np.random.seed(seed)

    counters = {"rejected_length": 0, "rejected_equivalence": 0,
                "rejected_relation": 0, "accepted": 0}
    log("AUGMENT", f"asking for up to {target} augmentation paraphrases each, "
        f"over at most {max_rounds} rounds", dataset=dataset_key)
    fill_round = G.fill_quota_over_rounds(
        records, generator, verifier, verified, tried, target, gen_bs,
        length_bounds, counters, max_rounds, seed, dataset_key, patience)

    # ---- LAYER 2: prove nothing collided, before writing anything --------
    rows, collisions = [], 0
    for r in records:
        pid = r["pair_id"]
        forbidden = {G._normalize(t) for t in existing[pid]}
        forbidden.add(G._normalize(r["hypothesis"]))
        seen_here = set()
        for text in verified[pid]:
            key = G._normalize(text)
            if key in forbidden or key in seen_here:
                collisions += 1
                continue
            seen_here.add(key)
            rows.append({"pair_id": pid, "premise": r["premise"],
                         "hypothesis": r["hypothesis"], "paraphrase": text,
                         "label": r["label"], "para_idx": len(seen_here) - 1})
    if collisions:
        raise SystemExit(
            f"[augmentation] {collisions} generated rows match an evaluation "
            f"paraphrase, the hypothesis itself, or each other - the duplicate "
            f"guard failed and NOTHING was written. A tested sentence must "
            f"never reach a training set.")

    # ---- write ----------------------------------------------------------
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=BANK_COLUMNS)
    if sharded:
        # Atomic part write: a job killed mid-write must never leave a
        # truncated part, because the skip-if-exists check would treat it as
        # done and the merge would silently assemble an incomplete bank.
        tmp = out_csv.with_name(f"{out_csv.name[:-4]}.tmp.{os.getpid()}.csv")
        frame.to_csv(tmp, index=False)
        tmp.replace(out_csv)
    else:
        frame.to_csv(out_csv, index=False)

    got = np.array([len(verified[r["pair_id"]]) for r in records])
    stats = {
        "dataset": dataset_key,
        "bank": "augmentation",
        "built_against_evaluation_bank": str(G.registry_bank_csv(dataset_key)),
        "generator_model": cfg["paraphrases"]["generator_model"],
        "verifier_model": cfg["paraphrases"]["verifier_model"],
        "target_per_hypothesis": target,
        "policy": "keep partial (>=1), only 0-verified hypotheses are absent",
        "length_ratio_bounds": list(length_bounds),
        "max_generation_rounds": max_rounds,
        "seed": seed,
        "hypotheses_in_evaluation_bank": total,
        "hypotheses_in_this_shard": len(records),
        "augmentation_rows": len(rows),
        "augmentation_mean": float(got.mean()) if len(got) else 0.0,
        "reached_target": int((got == target).sum()),
        "partial": int(((got > 0) & (got < target)).sum()),
        "zero_new": int((got == 0).sum()),
        "paraphrase_count_histogram": {str(i): int((got == i).sum())
                                       for i in range(target + 1)},
        "fill_rounds_histogram": {str(r): sum(1 for v in fill_round.values() if v == r)
                                  for r in sorted(set(fill_round.values()))},
        "duplicate_guard_blocked": int(_GuardedSet.blocked),
        "collisions_with_evaluation_bank": collisions,
        "gate_rejections": {k: v for k, v in counters.items() if k != "accepted"},
        "output_csv": str(out_csv),
        "shard": ({"index": shard_index, "num_shards": num_shards}
                  if sharded else None),
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    log("AUGMENT", f"{len(rows):,} augmentation rows for {len(records):,} "
        f"hypotheses (mean {stats['augmentation_mean']:.2f}, "
        f"{stats['zero_new']:,} yielded nothing)", dataset=dataset_key)
    log("AUGMENT", f"duplicate guard blocked {_GuardedSet.blocked:,} candidates, "
        f"collisions with the evaluation bank: {collisions}", dataset=dataset_key)
    log("AUGMENT", f"written -> {out_csv}", dataset=dataset_key)
    return stats


def main(datasets, target, shard_index, num_shards, rebuild, limit):
    sharded = bool(num_shards and num_shards > 1)

    # decide what needs work BEFORE loading any model
    todo = []
    for dataset_key in datasets:
        cfg = G.load_generator_config(dataset_key)
        out_csv, _ = shard_paths(dataset_key, shard_index, num_shards)
        if out_csv.exists() and not rebuild:
            what = f"shard {shard_index + 1}/{num_shards}" if sharded else "bank"
            log("SKIP", f"augmentation {what} exists - use --rebuild to "
                f"regenerate", dataset=dataset_key)
        else:
            todo.append((dataset_key, cfg))
    if not todo:
        log("AUGMENT", "nothing to do - all requested outputs exist")
        return

    # The augmentation bank is an INPUT to Phase B and is invisible to Phase A,
    # so building it resets nothing. Phase A's diagnosis and its archived runs
    # are untouched, and every Phase B arm already wipes its own workspace on
    # each rerun.
    log("AUGMENT", "no derived data is reset - Phase A never reads this bank, "
        "and every Phase B arm wipes its own workspace on rerun")

    device = resolve_device("augmentation bank generation")
    generator = verifier = None
    for dataset_key, cfg in todo:
        if generator is None:                 # shared across datasets
            generator = G.ParaphraseGenerator(cfg, device)
            verifier = G.EntailmentVerifier(cfg, device)
        generate_for_dataset(dataset_key, generator, verifier, cfg, target,
                             shard_index=shard_index, num_shards=num_shards,
                             rebuild=rebuild, limit=limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=None,
                        help="comma-separated subset of the DATASETS registry "
                             "(default: all of it)")
    parser.add_argument("--target", type=int, default=AUGMENTATIONS_PER_HYPOTHESIS,
                        help=f"augmentation paraphrases to aim for per "
                             f"hypothesis (default {AUGMENTATIONS_PER_HYPOTHESIS})")
    parser.add_argument("--shard-index", type=int, default=None,
                        help="0-based index of THIS shard (requires --num-shards)")
    parser.add_argument("--num-shards", type=int, default=None,
                        help=f"split the dataset into this many disjoint shards "
                             f"for parallel jobs (the study uses "
                             f"{DEFAULT_NUM_SHARDS})")
    parser.add_argument("--rebuild", action="store_true",
                        help="regenerate an existing output")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap the hypotheses considered (quick trial run)")
    args = parser.parse_args()

    if (args.num_shards is None) != (args.shard_index is None):
        parser.error("--num-shards and --shard-index must be given together")
    if args.num_shards is not None:
        if args.num_shards < 1:
            parser.error("--num-shards must be >= 1")
        if not (0 <= args.shard_index < args.num_shards):
            parser.error("--shard-index must be in [0, --num-shards)")

    main(args.datasets.split(",") if args.datasets else list(G.DATASETS),
         args.target, args.shard_index, args.num_shards, args.rebuild, args.limit)
