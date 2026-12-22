"""Verify that every hypothesis and ALL of its rewordings are mutually unique.

WHAT THIS PROVES
    For each hypothesis X, one collection is assembled:

        { X }  +  { every EVALUATION paraphrase of X }
               +  { every AUGMENTATION paraphrase of X }

    and every member of that collection must be distinct from every other.
    A single repeat anywhere inside it is a fault, whatever its origin:

      X == an evaluation paraphrase   the bank contains the sentence it was
                                      meant to reword
      X == an augmentation            training would see the original as if
                                      it were a variant
      evaluation == augmentation      A LEAK - a sentence Phase A tests on
                                      would enter a Phase B training set
      augmentation == augmentation    the same wording weighted twice
      evaluation == evaluation        the evaluation bank repeats itself

    Checking one collection rather than three separate rules means no pair is
    missed and no ordering assumption is made about which bank a duplicate
    came from.

FULL, NEVER SAMPLED
    Every hypothesis in the dataset is checked, and every row of both banks.
    Nothing here subsets, samples or truncates. The only argument that limits
    anything is --show, which caps how many offending collections are PRINTED
    after they have all been counted.

INDEPENDENT
    Nothing is imported from the pipeline. The paths are derived from the
    dataset name, the CSVs are read from disk, and the comparison is
    re-implemented here - so a fault in the generator or the merger cannot
    hide behind the code that produced it.

    Every pair is compared twice: RAW string equality, which depends on no
    normalisation choice at all, and NORMALISED equality - lowercase,
    collapsed whitespace, no trailing sentence punctuation - which catches
    "A dog runs" against "a dog runs."

RAW SPLIT CROSS-CHECK
    The hypothesis text is also compared against the frozen parquet snapshot
    in raw/, so a bank that drifted from the original corpus is caught rather
    than assumed correct.

Run:  python verify_bank_uniqueness.py --dataset SNLI
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# dataset key -> folder under Datasets/. The only thing that has to be known
# in advance: everything else is derived from it.
DATASET_DIRS = {"SNLI": "SNLI-Stanford_NLI",
                "MNLI": "MNLI-MultiGenre_NLI",
                "ANLI": "ANLI-Adversarial_NLI"}

_WS = re.compile(r"\s+")


def norm(text):
    """Lowercase, collapse whitespace, drop trailing sentence punctuation.

    Written here rather than imported, so this file does not test the
    pipeline's normaliser with the pipeline's own normaliser.
    """
    return _WS.sub(" ", str(text).strip().lower()).rstrip(" .?!")


def paths_for(repo, key):
    base = repo / "Datasets" / DATASET_DIRS[key]
    return {"raw": base / "raw",
            "evaluation": base / "paraphrases" / "paraphrase_bank.csv",
            "augmentation": base / "paraphrases" / "augmentation_bank.csv"}


def load_raw_hypotheses(raw_dir):
    """pair_id -> hypothesis from the frozen train snapshot, if it exists."""
    p = raw_dir / "train.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p, columns=["pair_id", "hypothesis"])
    return dict(zip(df["pair_id"].astype(str), df["hypothesis"].astype(str)))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASET_DIRS),
                    help="everything else is derived from this")
    ap.add_argument("--repo", default=".", help="project root (default: cwd)")
    ap.add_argument("--show", type=int, default=10,
                    help="offending collections to PRINT (all are counted "
                         "regardless - this does not limit the check)")
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    key = a.dataset
    P = paths_for(repo, key)

    print("=" * 78)
    print(f"PER-HYPOTHESIS UNIQUENESS - {key}")
    print("=" * 78)
    print(f"  project root : {repo}")
    for k, v in P.items():
        mark = "OK " if v.exists() else "MISSING"
        print(f"  {k:12} : [{mark}] {v}")
    missing = [k for k, v in P.items() if not v.exists()]
    if "evaluation" in missing or "augmentation" in missing:
        print("\n  cannot verify without both banks")
        return 2
    print()

    print("  reading the evaluation bank ...", flush=True)
    ev = pd.read_csv(P["evaluation"], usecols=["pair_id", "hypothesis", "paraphrase"],
                     keep_default_na=False, dtype=str)
    print(f"    {len(ev):,} rows, {ev['pair_id'].nunique():,} hypotheses")

    print("  reading the augmentation bank ...", flush=True)
    au = pd.read_csv(P["augmentation"], usecols=["pair_id", "hypothesis", "paraphrase"],
                     keep_default_na=False, dtype=str)
    print(f"    {len(au):,} rows, {au['pair_id'].nunique():,} hypotheses")

    print("  reading the raw train snapshot ...", flush=True)
    raw = load_raw_hypotheses(P["raw"])
    print(f"    {len(raw):,} hypotheses" if raw else
          "    not present - the raw cross-check will be skipped")
    print()

    print("  grouping ...", flush=True)
    ev_g = {pid: (g["hypothesis"].iloc[0], list(g["paraphrase"]))
            for pid, g in ev.groupby("pair_id", sort=False)}
    au_g = {pid: list(g["paraphrase"]) for pid, g in au.groupby("pair_id", sort=False)}
    au_h = {pid: g["hypothesis"].iloc[0] for pid, g in au.groupby("pair_id", sort=False)}
    del ev, au

    # ---- the check ------------------------------------------------------
    n_hyp = len(ev_g)
    stats = Counter()
    offenders, orphans, drifted, raw_drift = [], [], [], []

    print(f"  checking all {n_hyp:,} collections ...", flush=True)
    for i, (pid, (hyp, ev_p)) in enumerate(ev_g.items(), 1):
        if i % 100_000 == 0:
            print(f"    {i:,} / {n_hyp:,}", flush=True)
        au_p = au_g.get(pid, [])

        # the augmentation bank must carry the same hypothesis text
        if pid in au_h and au_h[pid] != hyp:
            drifted.append((pid, hyp, au_h[pid]))
        # and both must agree with the frozen corpus
        if raw is not None and pid in raw and raw[pid] != hyp:
            raw_drift.append((pid, raw[pid], hyp))

        # one collection: the hypothesis, then both banks' rewordings
        members = [("hypothesis", hyp)]
        members += [("evaluation", t) for t in ev_p]
        members += [("augmentation", t) for t in au_p]

        stats["collections"] += 1
        stats["members"] += len(members)
        stats["evaluation_rows"] += len(ev_p)
        stats["augmentation_rows"] += len(au_p)
        if not au_p:
            stats["no_augmentation"] += 1

        raw_seen, norm_seen, dupes = {}, {}, []
        for origin, text in members:
            n = norm(text)
            if text in raw_seen:
                dupes.append(("raw", raw_seen[text], origin, text))
            elif n in norm_seen:
                dupes.append(("normalised", norm_seen[n], origin, text))
            raw_seen.setdefault(text, origin)
            norm_seen.setdefault(n, origin)

        if dupes:
            stats["collections_with_duplicates"] += 1
            stats["duplicate_pairs"] += len(dupes)
            for kind, a_, b_, text in dupes:
                stats[f"{kind}:{'+'.join(sorted((a_, b_)))}"] += 1
            offenders.append((pid, hyp, ev_p, au_p, dupes))

    for pid in au_g:
        if pid not in ev_g:
            orphans.append(pid)

    # ---- report ---------------------------------------------------------
    print()
    print("=" * 78)
    print(f"SUMMARY - {key}")
    print("=" * 78)
    print(f"  collections checked (one per hypothesis) : {stats['collections']:,}")
    print(f"  total members compared                   : {stats['members']:,}")
    print(f"    hypotheses                             : {stats['collections']:,}")
    print(f"    evaluation paraphrases                 : {stats['evaluation_rows']:,}")
    print(f"    augmentation paraphrases               : {stats['augmentation_rows']:,}")
    print(f"  hypotheses with no augmentation at all   : {stats['no_augmentation']:,}"
          f"  ({stats['no_augmentation'] / max(stats['collections'], 1):.2%})")
    print()
    print(f"  collections containing a duplicate       : {stats['collections_with_duplicates']:,}")
    print(f"  duplicate pairs found                    : {stats['duplicate_pairs']:,}")
    if stats["duplicate_pairs"]:
        print("  broken down by which two sources collided:")
        for k in sorted(k for k in stats if ":" in k):
            print(f"    {k:44} {stats[k]:,}")
    print()
    print(f"  augmented hypotheses absent from the bank: {len(orphans):,}")
    print(f"  hypothesis text differing between banks  : {len(drifted):,}")
    print(f"  hypothesis text differing from raw/      : "
          f"{len(raw_drift):,}" if raw is not None else
          "  hypothesis text differing from raw/      : not checked")

    for label, rows in (("DUPLICATE", offenders), ("ORPHAN", orphans),
                        ("BANK DRIFT", drifted), ("RAW DRIFT", raw_drift)):
        if not rows:
            continue
        print()
        print(f"  first {min(a.show, len(rows))} of {len(rows):,} {label}:")
        for r in rows[:a.show]:
            if label == "DUPLICATE":
                pid, hyp, ev_p, au_p, dupes = r
                print(f"    {pid}")
                print(f"      hypothesis    : {hyp!r}")
                for t in ev_p:
                    print(f"      evaluation    : {t!r}")
                for t in au_p:
                    print(f"      augmentation  : {t!r}")
                for kind, a_, b_, text in dupes:
                    print(f"      -> {kind} duplicate between {a_} and {b_}: {text!r}")
            elif label == "ORPHAN":
                print(f"    {r}")
            else:
                print(f"    {r[0]}\n      {r[1]!r}\n      {r[2]!r}")

    clean = not (stats["duplicate_pairs"] or orphans or drifted or raw_drift)
    print()
    print("=" * 78)
    print(f"RESULT - {key}: " + ("EVERY COLLECTION IS UNIQUE" if clean
                                 else "FAULTS FOUND, SEE ABOVE"))
    print("=" * 78)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
