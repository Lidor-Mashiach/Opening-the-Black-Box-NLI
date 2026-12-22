"""Assemble the augmentation shards into the final bank, and prove it is clean.

Five parallel jobs each write augmentation_bank.partIIIofNNN.csv for a disjoint
slice of one dataset's hypotheses. This concatenates them into the single,
canonical

    Datasets/<dataset>/paraphrases/augmentation_bank.csv

and then runs the LAST of the three anti-leak layers: a global check of the
assembled bank against the entire evaluation bank. The per-shard checks can
only see their own slice, so this is the only place a cross-shard mistake -
a stale part from a different --num-shards run, a shard rerun after the
evaluation bank changed - would surface.

    LAYER 1  seeded duplicate memory, inside the generator, before any gate
    LAYER 2  per-shard re-check, in generate_augmentation.py
    LAYER 3  global re-check against the whole evaluation bank, here

If layer 3 finds a single collision the bank is NOT written. A leaked row
would put a sentence Phase A tests on into a Phase B training set, which
invalidates every comparison the phase makes, so failing loudly is the only
acceptable outcome.

Run:  python merge_augmentation_shards.py --datasets SNLI
      python merge_augmentation_shards.py                  (every dataset with parts)
      python merge_augmentation_shards.py --datasets SNLI --keep-parts
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline"),
                str(Path(__file__).resolve().parent)]

import pandas as pd

from common.logging_utils import banner, log

import generate_paraphrases as G
import generate_augmentation as A

PART_RE = re.compile(r"augmentation_bank\.part(\d+)of(\d+)\.csv$")
REQUIRED = ("pair_id", "premise", "hypothesis", "paraphrase", "label", "para_idx")


def _length_profile(frame):
    """Word-count profile, so both banks can be compared on the same numbers."""
    if not len(frame):
        return None
    hw = frame["hypothesis"].astype(str).str.split().str.len()
    pw = frame["paraphrase"].astype(str).str.split().str.len()
    return {"hypothesis_mean_words": round(float(hw.mean()), 2),
            "hypothesis_std_words": round(float(hw.std()), 2),
            "paraphrase_mean_words": round(float(pw.mean()), 2),
            "paraphrase_std_words": round(float(pw.std()), 2),
            "mean_length_ratio": round(float((pw / hw).mean()), 3),
            "min_length_ratio": round(float((pw / hw).min()), 3),
            "max_length_ratio": round(float((pw / hw).max()), 3)}


def _merge_stats(part_paths, final_csv, bank, evaluation_rows, evaluation_hyps,
                 dataset_key, self_duplicates):
    """One bank-level stats file from the per-shard ones."""
    sums = {"hypotheses_in_this_shard": 0, "augmentation_rows": 0,
            "reached_target": 0, "partial": 0, "zero_new": 0,
            "duplicate_guard_blocked": 0}
    gate, count_hist, fill_hist, meta = {}, {}, {}, {}
    for p in part_paths:
        sp = p.with_name(p.name[:-4] + "_stats.json")
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        meta = meta or {k: s.get(k) for k in (
            "dataset", "bank", "built_against_evaluation_bank",
            "generator_model", "verifier_model", "target_per_hypothesis",
            "policy", "length_ratio_bounds", "max_generation_rounds")}
        for k in sums:
            sums[k] += int(s.get(k, 0) or 0)
        for k, v in (s.get("gate_rejections") or {}).items():
            gate[k] = gate.get(k, 0) + int(v)
        for k, v in (s.get("paraphrase_count_histogram") or {}).items():
            count_hist[k] = count_hist.get(k, 0) + int(v)
        for k, v in (s.get("fill_rounds_histogram") or {}).items():
            fill_hist[k] = fill_hist.get(k, 0) + int(v)

    length_stats = _length_profile(bank)
    evaluation_length_stats = _length_profile(
        pd.read_csv(G.registry_bank_csv(dataset_key), keep_default_na=False))

    covered = int(bank["pair_id"].nunique()) if len(bank) else 0
    stats = {**meta,
             "merged_from_shards": len(part_paths),
             "evaluation_bank_hypotheses": evaluation_hyps,
             "evaluation_bank_rows": evaluation_rows,
             "hypotheses_covered": covered,
             "hypotheses_with_no_augmentation": evaluation_hyps - covered,
             "coverage_share": round(covered / evaluation_hyps, 4) if evaluation_hyps else 0.0,
             "augmentation_rows": int(len(bank)),
             "augmentation_mean": round(len(bank) / covered, 3) if covered else 0.0,
             "reached_target": sums["reached_target"],
             "partial": sums["partial"],
             "zero_new": sums["zero_new"],
             "paraphrase_count_histogram": {k: count_hist[k]
                                            for k in sorted(count_hist, key=int)},
             "fill_rounds_histogram": {k: fill_hist[k]
                                       for k in sorted(fill_hist, key=int)},
             "duplicate_guard_blocked": sums["duplicate_guard_blocked"],
             "collisions_with_evaluation_bank": 0,
             "leak_check": "global, against the full evaluation bank, passed",
             "gate_rejections": gate,
             "self_duplicates_dropped": self_duplicates,
             "self_duplicates_in_final_bank": 0,
             "length_stats": length_stats,
             "evaluation_length_stats": evaluation_length_stats,
             "complexity_note": ("both banks pass the SAME length-ratio gate "
                                 "against the SAME hypothesis, so these two "
                                 "profiles should sit on top of each other"),
             "output_csv": str(final_csv)}
    (final_csv.parent / "augmentation_bank_stats.json").write_text(
        json.dumps(stats, indent=2))
    return stats


def global_leak_check(bank, dataset_key):
    """LAYER 3: no augmentation row may equal an evaluation row or an anchor.

    Compared on the normalised form - lowercase, collapsed whitespace, no
    trailing punctuation - so a repeat cannot slip through on casing or a
    final period. The comparison is per hypothesis: two DIFFERENT hypotheses
    are allowed to share a wording, and forbidding that would reject valid
    rows for no reason.
    """
    evaluation = pd.read_csv(G.registry_bank_csv(dataset_key), keep_default_na=False)
    evaluation["pair_id"] = evaluation["pair_id"].astype(str)

    forbidden = {}
    for pid, group in evaluation.groupby("pair_id", sort=False):
        keys = {G._normalize(t) for t in group["paraphrase"]}
        keys.add(G._normalize(group.iloc[0]["hypothesis"]))
        forbidden[pid] = keys

    offenders, self_dupes = [], []
    for pid, group in bank.groupby("pair_id", sort=False):
        block = forbidden.get(pid)
        if block is None:
            offenders.append((pid, "<hypothesis absent from the evaluation bank>"))
            continue
        seen = set()
        for text in group["paraphrase"]:
            key = G._normalize(text)
            if key in block:
                offenders.append((pid, str(text)))
            elif key in seen:
                # two augmentations of ONE hypothesis that are the same
                # sentence - duplicate training signal, and a sign the guard
                # was bypassed somewhere upstream
                self_dupes.append((pid, str(text)))
            seen.add(key)
    return offenders, self_dupes, len(evaluation), int(evaluation["pair_id"].nunique())


def merge_dataset(dataset_key, rebuild=False, keep_parts=False):
    final_csv = A.augmentation_bank_csv(dataset_key)
    if final_csv.exists() and not rebuild:
        log("SKIP", f"augmentation bank already exists at {final_csv} - use "
            f"--rebuild to reassemble from shards", dataset=dataset_key)
        return

    parts_dir = final_csv.parent / "augmentation_shards"
    part_paths = sorted(p for p in parts_dir.glob("augmentation_bank.part*of*.csv")
                        if PART_RE.search(p.name)) if parts_dir.exists() else []
    if not part_paths:
        log("WARN", f"no shard parts in {parts_dir} - nothing to merge",
            dataset=dataset_key)
        return

    # Every part must declare the SAME total. Parts left over from a run with
    # a different --num-shards would otherwise pass the completeness check
    # below - the total is read from one filename, and a mixed set covers
    # every index of the smaller total - and the merge would concatenate two
    # overlapping partitions of the same dataset. Leakage and duplicates would
    # still be caught downstream, but coverage and the per-hypothesis quota
    # would be silently wrong, so the mixture is refused outright.
    declared = {int(PART_RE.search(p.name).group(2)) for p in part_paths}
    if len(declared) > 1:
        listing = "".join(f"            {p.name}\n" for p in part_paths)
        raise SystemExit(
            f"[merge] {dataset_key}: shard parts from DIFFERENT runs are "
            f"present - they declare {sorted(declared)} shards:\n{listing}"
            f"          These are overlapping partitions of the same dataset. "
            f"Delete the stale set, keep one complete run, then merge again. "
            f"NOTHING was written.")
    num_shards = declared.pop()
    have = sorted(int(PART_RE.search(p.name).group(1)) for p in part_paths)
    duplicated = sorted({i for i in have if have.count(i) > 1})
    if duplicated:
        raise SystemExit(
            f"[merge] {dataset_key}: shard index(es) {duplicated} appear more "
            f"than once. NOTHING was written.")
    missing = [i for i in range(num_shards) if i not in have]
    if missing:
        raise SystemExit(
            f"[merge] {dataset_key}: expected {num_shards} shards, missing "
            f"{missing}. An incomplete augmentation bank would silently give "
            f"some hypotheses no augmentation at all, which changes what every "
            f"arm can select. Re-run the missing shard(s), then merge again. "
            f"NOTHING was written.")

    banner("AUGMENT", f"merging {len(part_paths)} augmentation shard(s)",
           dataset=dataset_key)
    frames = []
    for p in part_paths:
        try:
            df = pd.read_csv(p, keep_default_na=False)
        except pd.errors.EmptyDataError:
            log("WARN", f"  part {p.name}: empty file - skipped",
                dataset=dataset_key)
            continue
        missing_cols = [c for c in REQUIRED if c not in df.columns]
        if missing_cols:
            raise SystemExit(f"[merge] {p.name} is malformed - missing columns "
                             f"{missing_cols}. Delete it, re-run that shard, "
                             f"then merge again. Aborting WITHOUT writing.")
        if len(df) == 0:
            log("WARN", f"  part {p.name}: 0 rows - skipped", dataset=dataset_key)
            continue
        df["pair_id"] = df["pair_id"].astype(str)
        frames.append(df)
        log("AUGMENT", f"  part {p.name}: {len(df):,} rows, "
            f"{df['pair_id'].nunique():,} hypotheses", dataset=dataset_key)

    if not frames:
        raise SystemExit(f"[merge] every {dataset_key} augmentation shard is "
                         f"empty - nothing to assemble.")

    bank = pd.concat(frames, ignore_index=True)
    before = len(bank)
    # Deduplicate on the NORMALISED key, not the raw string: "A dog runs" and
    # "a dog runs." are the same sentence, and raw-text dedup would keep both.
    # The generator's per-hypothesis memory already makes this impossible
    # within a shard - this is the layer that catches a stale part file from a
    # different --num-shards run, or a shard rerun against a changed bank.
    bank["_key"] = bank["paraphrase"].map(G._normalize)
    # COUNT self-duplicates BEFORE removing them. The generator's
    # per-hypothesis memory makes them impossible, so a non-zero count here
    # means something upstream was bypassed - a stale part file from a
    # different --num-shards run, or a hand-edited shard. They are dropped
    # rather than fatal, because a redundant training row is harmless once
    # removed, but the number is recorded and logged loudly so it can never
    # pass unnoticed.
    self_duplicates = int(bank.duplicated(["pair_id", "_key"]).sum())
    bank = bank.drop_duplicates(["pair_id", "_key"]).drop(columns="_key")
    if self_duplicates:
        log("WARN", f"{self_duplicates:,} augmentation row(s) duplicated "
            f"another augmentation of the SAME hypothesis and were dropped - "
            f"the generator's guard makes this impossible, so check for a "
            f"stale shard part", dataset=dataset_key)
    target = int(A.AUGMENTATIONS_PER_HYPOTHESIS)
    bank = bank.sort_values(["pair_id", "para_idx"])
    bank = bank.groupby("pair_id", sort=False).head(target).reset_index(drop=True)
    bank["para_idx"] = bank.groupby("pair_id", sort=False).cumcount()
    if before != len(bank):
        log("WARN", f"{before - len(bank):,} row(s) dropped as duplicates or "
            f"over the per-hypothesis quota of {target} - para_idx renumbered "
            f"contiguously", dataset=dataset_key)

    # ---- LAYER 3, before a single byte is written -----------------------
    offenders, self_dupes, evaluation_rows, evaluation_hyps = global_leak_check(
        bank, dataset_key)
    if self_dupes:
        # unreachable unless the dedup above is broken - assert it anyway
        raise SystemExit(
            f"[merge] INVARIANT VIOLATED: {len(self_dupes)} self-duplicate "
            f"row(s) survived deduplication in {dataset_key}. NOT written.")
    if offenders:
        sample = "\n".join(f"            {pid}: {text!r}"
                           for pid, text in offenders[:10])
        raise SystemExit(
            f"[merge] LEAK DETECTED in {dataset_key}: {len(offenders)} "
            f"augmentation row(s) match an evaluation paraphrase or their own "
            f"hypothesis.\n{sample}\n"
            f"          The augmentation bank was NOT written. A sentence "
            f"Phase A tests on must never enter a Phase B training set.")
    log("AUGMENT", f"global leak check passed: 0 of {len(bank):,} augmentation "
        f"rows collide with the {evaluation_rows:,}-row evaluation bank, and "
        f"0 duplicate another augmentation of the same hypothesis",
        dataset=dataset_key)

    # deterministic order, by the hypothesis's original index
    order = bank["pair_id"].astype(str).str.extract(r"-(\d+)$")[0].astype(int)
    bank = (bank.assign(_o=order).sort_values(["_o", "para_idx"])
            .drop(columns="_o").reset_index(drop=True))

    tmp = final_csv.with_name("augmentation_bank.tmp.csv")
    bank[list(REQUIRED)].to_csv(tmp, index=False)
    if final_csv.exists():
        backup = final_csv.with_name("augmentation_bank.backup.csv")
        final_csv.replace(backup)
        log("AUGMENT", f"previous augmentation bank preserved -> {backup}",
            dataset=dataset_key)
    tmp.replace(final_csv)

    stats = _merge_stats(part_paths, final_csv, bank, evaluation_rows,
                         evaluation_hyps, dataset_key, self_duplicates)
    ls, es = stats["length_stats"], stats["evaluation_length_stats"]
    if ls and es:
        log("AUGMENT", f"complexity match - mean length ratio "
            f"{ls['mean_length_ratio']} augmentation vs "
            f"{es['mean_length_ratio']} evaluation (same gate, same bounds)",
            dataset=dataset_key)
    log("AUGMENT", f"assembled bank -> {final_csv} ({len(bank):,} rows over "
        f"{stats['hypotheses_covered']:,} hypotheses, mean "
        f"{stats['augmentation_mean']}, coverage {stats['coverage_share']:.1%} "
        f"of the evaluation bank)", dataset=dataset_key)

    if not keep_parts:
        for p in part_paths:
            p.unlink(missing_ok=True)
            p.with_name(p.name[:-4] + "_stats.json").unlink(missing_ok=True)
        try:
            parts_dir.rmdir()
        except OSError:
            pass
        log("CLEAN", f"removed {len(part_paths)} shard part file(s) and the "
            f"augmentation_shards/ dir (pass --keep-parts to retain them)",
            dataset=dataset_key)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=None,
                        help="comma-separated subset of the DATASETS registry")
    parser.add_argument("--rebuild", action="store_true",
                        help="reassemble even if the final bank exists (the "
                             "previous one is kept as augmentation_bank.backup.csv)")
    parser.add_argument("--keep-parts", action="store_true",
                        help="do NOT delete the shard part files after merging")
    args = parser.parse_args()
    datasets = args.datasets.split(",") if args.datasets else list(G.DATASETS)
    for dataset_key in datasets:
        if dataset_key not in G.DATASETS:
            raise SystemExit(f"[merge] unknown dataset '{dataset_key}', known: "
                             f"{', '.join(G.DATASETS)}")
        merge_dataset(dataset_key, rebuild=args.rebuild, keep_parts=args.keep_parts)


if __name__ == "__main__":
    main()
