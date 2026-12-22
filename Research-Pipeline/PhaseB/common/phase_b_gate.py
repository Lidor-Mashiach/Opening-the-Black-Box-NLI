"""Phase B's per-seed gate: decide, record, and release - one combination.

WHAT IT DECIDES
    Phase B runs on a (combination, seed) if and only if THAT SEED's Phase A
    record says so. The gate is the `generalization` verdict, unchanged from
    the published study: only that scenario says the paraphrases of flagged
    hypotheses landed where training data is thin, and augmentation is a data
    instrument. `classifier` says only the decision moved, `representation`
    says the encoder needs different pretraining - adding data tests a remedy
    against a problem it does not address.

WHY PER SEED AND NOT PER COMBINATION
    The verdict is a measurement, and measurements vary. A combination can
    qualify on one seed and not on another, and that variation is itself a
    result worth reporting - it says how stable the diagnosis is. Gating per
    combination would have to pick one seed's answer and apply it to all of
    them, which throws that information away and silently mixes samples.

WHY AN EXEMPTION IS STILL RECORDED
    A missing record means 'not run yet'. If a combination Phase A excluded
    simply had no Phase B record, every submission would retry it forever and
    the aggregation could never tell 'excluded' from 'pending'. So an
    exemption is written explicitly, with needs_phase_b=False and the verdict
    that produced it, and it counts as done.

DISK
    Phase A already released this combination's runtime data when it sealed
    the seed, and kept the weights only because Phase B was indicated. Once
    Phase B has finished - or has been recorded as not indicated - those
    weights have no further consumer on this seed and are released here.

Run:  python phase_b_gate.py --model BERT-base --dataset SNLI --decide
      python phase_b_gate.py --model BERT-base --dataset SNLI --seal
      python phase_b_gate.py --status
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "Research-Pipeline")]

from common.config_loader import (checkpoint_dir, list_dataset_keys,
                                  list_model_keys, load_config)
from common.logging_utils import banner, log
from common import seed_registry


def _phaseb_module(name):
    import importlib.util
    path = REPO_ROOT / "Research-Pipeline" / "PhaseB" / "common" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = _phaseb_module("phaseb_context")


def pending_seed(model_key, dataset_key):
    """The first seed with a Phase A record but no Phase B record.

    Phase B walks the SAME registry in the SAME order, one step behind Phase
    A. It can never run ahead: a seed with no Phase A record has no diagnosis
    to gate on and no checkpoint to continue from.
    """
    a_done = set(seed_registry.completed_seeds(model_key, dataset_key, "A"))
    b_done = set(seed_registry.completed_seeds(model_key, dataset_key, "B"))
    for seed in seed_registry.load_seeds():
        if seed in a_done and seed not in b_done:
            return seed
    return None


def decide(model_key, dataset_key, seed=None):
    """Should Phase B run on this combination's next pending seed?

    Prints a single machine-readable line so an sbatch can branch on it
    without parsing the log, and exits 0 when Phase B should run, 10 when it
    should not, and 20 when there is nothing pending.
    """
    seed = seed or pending_seed(model_key, dataset_key)
    if seed is None:
        a_done = seed_registry.completed_seeds(model_key, dataset_key, "A")
        b_done = seed_registry.completed_seeds(model_key, dataset_key, "B")
        if not a_done:
            print("DECISION=NO_PHASE_A")
            log("GATE", f"no Phase A record at all - run Phase A first",
                model_key, dataset_key)
        else:
            print("DECISION=ALL_DONE")
            log("GATE", f"every Phase A seed ({len(a_done)}) already has a "
                f"Phase B record ({len(b_done)})", model_key, dataset_key)
        return 20, None, None

    record = seed_registry.read_phase_a_record(model_key, dataset_key, seed)
    if record is None:
        print("DECISION=NO_PHASE_A")
        return 20, seed, None

    verdict = record.get("credibility_verdict")
    needs = bool(record.get("needs_phase_b"))
    print(f"DECISION={'RUN' if needs else 'SKIP'}")
    print(f"SEED={seed}")
    print(f"VERDICT={verdict}")
    log("GATE", f"seed {seed}: Phase A verdict '{verdict}' -> Phase B "
        f"{'RUNS' if needs else 'is NOT indicated'}", model_key, dataset_key)
    return (0 if needs else 10), seed, record


def _seed_metrics(model_key, dataset_key):
    """All consistency metrics plus the Step-3 summaries, baseline and arms.

    Consistency metrics (RFR, SFR, PC, PA and its 50/75 variants) come from
    compute_consistency_metrics.metrics_from_predictions - the SAME function
    Phase A uses - against the SAME frozen gold labels. The Step-3 summaries
    (credibility, layer distance, K) are the ones each arm's own Step-3 wrote,
    read now because the next seed overwrites them.
    """
    import importlib.util
    here = REPO_ROOT / "Research-Pipeline" / "PhaseA" / "Step-4_Consistency-and-Diagnosis"
    spec = importlib.util.spec_from_file_location("_ccm", here / "compute_consistency_metrics.py")
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    import pandas as pd

    combo = f"{model_key}__{dataset_key}"
    gold = pd.read_csv(REPO_ROOT / "Runtime-Data" / model_key / dataset_key / "paraphrases_used.csv",
                       keep_default_na=False, usecols=["pair_id", "para_idx", "label"])
    gold["pair_id"] = gold["pair_id"].astype(str)
    step2, step3 = "Step-2_Paraphrase-Inference", "Step-3_DkNN-and-Layer-Distance"
    roots = {"baseline": (C.PHASE_A_DIR / step2 / "results" / combo,
                          C.PHASE_A_DIR / step3 / "results" / combo)}
    for arm in C.ARMS:
        roots[arm] = (C.arm_results_dir(model_key, dataset_key, arm, step2),
                      C.arm_results_dir(model_key, dataset_key, arm, step3))
    out = {}
    for who, (s2, s3) in roots.items():
        pred = s2 / "paraphrase_predictions.csv"
        if not pred.exists():
            raise RuntimeError(f"no prediction table for '{who}' at {pred}")
        entry = dict(M.metrics_from_predictions(pd.read_csv(pred), gold))
        for name, key in (("credibility_summary.json", "credibility"),
                          ("distance_summary.json", "layer_distance"),
                          ("k_selection.json", "k_selection")):
            f = s3 / name
            if not f.exists():
                raise RuntimeError(f"no {name} for '{who}' at {f}")
            entry[key] = json.loads(f.read_text())
        out[who] = entry
    # The baseline's accuracy sits beside the arms' own, from Phase A's
    # evaluation of this seed, so the table shows whether the intervention
    # cost any accuracy - not only whether it helped consistency.
    ev = C.PHASE_A_DIR / "Step-1_Train-Filter-Encode" / combo / "results" / "baseline_eval.json"
    if not ev.exists():
        raise RuntimeError(f"no Phase A evaluation at {ev}")
    ev = json.loads(ev.read_text())
    for k in ("validation_accuracy", "test_accuracy"):
        out["baseline"][k] = ev.get(k)
    return out


def _seed_significance(model_key, dataset_key, seed):
    """RFR per arm and the paired tests, for THIS seed, computed at seal time.

    WHY HERE. Each arm's prediction table is kept per combination, not per
    seed, and the next seed's arms overwrite it. Phase A's table goes the same
    way when the next seed's Phase A starts. The moment the LAST arm finishes
    is therefore the only moment every table this seed produced still exists.
    Computed later, from files, the numbers would describe another seed - or
    nothing at all, since significance_tests.py attaches to a PENDING seed and
    there is none once a seed is sealed.

    NO NEW STATISTICS. The functions are significance_tests.py's own - the
    same McNemar, bootstrap and RFR - loaded from that file, so a number here
    and a number from that script can never disagree.
    """
    import importlib.util
    path = REPO_ROOT / "Research-Pipeline" / "PhaseB" / "Step-4_Significance" / "significance_tests.py"
    spec = importlib.util.spec_from_file_location("_seed_significance_tests", path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)

    combo = f"{model_key}__{dataset_key}"
    step2 = "Step-2_Paraphrase-Inference"
    paths = {"baseline": C.PHASE_A_DIR / step2 / "results" / combo / "paraphrase_predictions.csv"}
    for arm in C.ARMS:
        paths[arm] = C.arm_results_dir(model_key, dataset_key, arm, step2) / "paraphrase_predictions.csv"
    missing = [a for a, pth in paths.items() if not pth.exists()]
    if missing:
        raise RuntimeError(f"prediction table(s) missing for {missing}")

    gold = S.gold_labels(model_key, dataset_key)
    flags = {a: S.flip_flags(pth, gold) for a, pth in paths.items()}
    index = flags["targeted"].index
    for a, f in flags.items():
        if not f.index.equals(index):
            raise RuntimeError(f"arm '{a}' covers a different hypothesis set than "
                               f"'targeted' - the arms are not paired")

    rfr = {a: float(f.mean()) for a, f in flags.items()}
    tests = {}
    for other in ("random", "baseline", "oracle"):
        t = flags["targeted"].to_numpy(); o = flags[other].to_numpy()
        b = int(((o == 1) & (t == 0)).sum())      # targeted saved it
        c = int(((t == 1) & (o == 0)).sum())      # targeted broke it
        lo, hi, mean_diff = S.paired_bootstrap(flags["targeted"], flags[other],
                                               S.N_BOOTSTRAP, int(seed))
        tests[f"targeted_vs_{other}"] = {
            "hypotheses": int(len(index)),
            "rfr_targeted": rfr["targeted"], f"rfr_{other}": rfr[other],
            "rfr_difference": rfr["targeted"] - rfr[other],
            "discordant_favoring_targeted": b, "discordant_favoring_other": c,
            "mcnemar_exact_p": S.exact_mcnemar_p(b, c),
            "bootstrap_ci_low": lo, "bootstrap_ci_high": hi,
            "bootstrap_mean_difference": mean_diff,
            "bootstrap_iterations": S.N_BOOTSTRAP}
    return rfr, tests


def seal(model_key, dataset_key, seed=None, keep_weights=False):
    """Write the Phase B record for this seed and release the weights.

    Called on BOTH paths: after the arms have run, and immediately when the
    gate says Phase B is not indicated. Either way the seed is closed and
    nothing about this combination stays on disk except CSV-level results.
    """
    code, seed, record = decide(model_key, dataset_key, seed)
    if code == 20:
        # Nothing pending. When every Phase A seed already has its Phase B
        # record, another arm sealed this seed a moment ago: arms finishing
        # together each see all three summaries, and only one gets there
        # first. The seed is closed, so this arm succeeded. Reported as a
        # failure, it failed the job of an arm whose work was sealed.
        a_done = set(seed_registry.completed_seeds(model_key, dataset_key, "A"))
        b_done = set(seed_registry.completed_seeds(model_key, dataset_key, "B"))
        if a_done and a_done <= b_done:
            log("SEAL", "nothing left to seal - another arm already closed this "
                "seed", model_key, dataset_key)
            return 0
        return 1

    payload = {"needs_phase_b": code == 0,
               "credibility_verdict": record.get("credibility_verdict"),
               "phase_a_gate_reason": record.get("phase_b_gate_reason")}

    if code == 0:
        # collect whatever the arms produced for THIS seed
        #
        # Each arm keeps ONE summary file, not one per seed, and an arm clears
        # it only when it starts. So until an arm has started on this seed,
        # its file still holds the summary of the seed BEFORE - a seed that is
        # already closed. That summary says nothing about this seed: the arm
        # simply has not run here yet.
        #
        # It used to be read as a genuine mismatch, so the seal was refused
        # with exit 1 and the arm's job was reported FAILED although its
        # training had succeeded. Whenever arms ran one after another - as the
        # 8B decoders must, for disk - the first two arms of every seed after
        # the first failed that way. A leftover from a CLOSED seed is now
        # treated as "not run yet"; any other mismatch is still refused below.
        closed = set(seed_registry.completed_seeds(model_key, dataset_key, "B"))
        arms, leftover = {}, {}
        for arm in C.ARMS:
            summary = (C.arm_results_dir(model_key, dataset_key, arm,
                                         "Step-0_Arm") / "arm_summary.json")
            if summary.exists():
                content = json.loads(summary.read_text())
                prior = content.get("run_seed")
                if prior != seed and prior in closed:
                    leftover[arm] = prior
                    continue
                arms[arm] = content
        if leftover:
            log("PENDING", f"seed {seed}: arm(s) {', '.join(leftover)} still "
                f"hold the summary of closed seed(s) {sorted(set(leftover.values()))} "
                f"- they have not run on this seed yet", model_key, dataset_key)
        missing = [a for a in C.ARMS if a not in arms]
        if missing:
            # NOT an error. All three arms run concurrently and each one
            # attempts to seal when it finishes, so the first two to finish
            # legitimately find the third still running. Only the last one
            # completes the seal. Exit 2 tells the caller "not yet, and that
            # is fine" so a job does not fail for winning a race.
            log("PENDING", f"seed {seed}: still waiting on arm(s) "
                f"{', '.join(missing)} - the last arm to finish seals the "
                f"seed", model_key, dataset_key)
            return 2
        payload["arms"] = arms
        payload["arm_seeds"] = {a: arms[a].get("arm_seed") for a in C.ARMS}
        # the Phase A seed each arm actually continued from, so a mismatch can
        # never hide inside an aggregate
        continued = {a: arms[a].get("run_seed") for a in C.ARMS}
        payload["continued_from_run_seed"] = continued
        wrong = {a: s for a, s in continued.items() if s not in (None, seed)}
        if wrong:
            log("ERROR", f"arm(s) {wrong} continued from a DIFFERENT Phase A "
                f"seed than {seed} - refusing to seal, the comparison would "
                f"mix samples", model_key, dataset_key)
            return 1
        # The headline Phase B numbers for THIS seed - see _seed_significance.
        # A Phase B record without them is never sealed: the seed stays
        # pending, so rerunning the last arm computes them again.
        try:
            rfr, tests = _seed_significance(model_key, dataset_key, seed)
        except Exception as exc:
            log("ERROR", f"seed {seed}: could not compute RFR / McNemar ({exc}) - "
                f"refusing to seal without the headline Phase B numbers",
                model_key, dataset_key)
            return 1
        # EVERY Phase A metric, for the baseline and each arm, so the record
        # can show whether the intervention improved them all - not RFR alone
        # while quietly costing another. Same code as Phase A; see
        # _seed_metrics. The Phase A side is this seed's own Phase A numbers.
        try:
            metrics = _seed_metrics(model_key, dataset_key)
        except Exception as exc:
            log("ERROR", f"seed {seed}: could not compute the arm metrics ({exc}) "
                f"- refusing to seal", model_key, dataset_key)
            return 1
        for arm in C.ARMS:
            payload["arms"][arm].update(metrics[arm])
        payload["arms"]["baseline"] = metrics["baseline"]
        payload["significance"] = tests
    else:
        payload["arms"] = None
        payload["note"] = ("Phase A did not return 'generalization' on this "
                           "seed, so the intervention is not indicated here. "
                           "Recorded rather than left absent, so the seed "
                           "counts as closed and is never retried.")

    seed_registry.write_phase_b_record(model_key, dataset_key, seed, payload)

    if keep_weights:
        log("CLEAN", "weights kept (--keep-weights)", model_key, dataset_key)
    else:
        cfg = load_config(model_key, dataset_key)
        published = bool((cfg.get("nli_checkpoints") or {}).get(dataset_key))
        ckpt = checkpoint_dir(cfg)
        if published:
            log("CLEAN", "weights kept - published checkpoint, shared across "
                "seeds and never run-derived", model_key, dataset_key)
        elif ckpt.exists():
            freed = sum(f.stat().st_size for f in ckpt.rglob("*") if f.is_file())
            shutil.rmtree(ckpt, ignore_errors=True)
            log("CLEAN", f"{freed / 1024**3:.2f} GB of Phase A weights released "
                f"- seed {seed} is closed on both phases", model_key, dataset_key)
    return 0


def status():
    models, datasets = list_model_keys(), list_dataset_keys()
    rows = seed_registry.progress(models, datasets)
    total = len(seed_registry.load_seeds())
    width = max(len(r["combo"]) for r in rows)
    print(f"{'combination'.ljust(width)}  PhaseA  PhaseB  next A       next B")
    print(f"{'-' * width}  ------  ------  -----------  -----------")
    for r in rows:
        nb = pending_seed(r["model"], r["dataset"])
        print(f"{r['combo'].ljust(width)}  "
              f"{r['phase_a_done']:>2}/{total}   {r['phase_b_done']:>2}/{total}   "
              f"{str(r['next_a'] or '-'):<11}  {str(nb or '-'):<11}")
    done_a = sum(r["phase_a_done"] for r in rows)
    done_b = sum(r["phase_b_done"] for r in rows)
    print(f"\n{len(rows)} combination(s) x {total} seed(s) = {len(rows) * total} "
          f"runs per phase")
    print(f"Phase A: {done_a} recorded, {len(rows) * total - done_a} remaining")
    print(f"Phase B: {done_b} recorded, {len(rows) * total - done_b} remaining")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model")
    parser.add_argument("--dataset")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--decide", action="store_true",
                        help="print the decision and exit 0 (run) / 10 (skip) "
                             "/ 20 (nothing pending)")
    parser.add_argument("--seal", action="store_true",
                        help="write the Phase B record for this seed and "
                             "release the weights")
    parser.add_argument("--keep-weights", action="store_true")
    parser.add_argument("--status", action="store_true",
                        help="progress of every combination over the registry")
    args = parser.parse_args()

    if args.status:
        status()
        sys.exit(0)
    if not (args.model and args.dataset):
        parser.error("--model and --dataset are required unless --status")
    if args.seal:
        # 0 sealed, 1 refused (a real problem), 2 other arms still running
        sys.exit(seal(args.model, args.dataset, args.seed, args.keep_weights))
    if args.decide:
        banner("GATE", "Phase B decision", args.model, args.dataset)
        sys.exit(decide(args.model, args.dataset, args.seed)[0])
    parser.error("give --decide, --seal or --status")
