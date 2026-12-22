"""The Phase A run that Phase B attaches to, and where Phase B writes.

WHY THIS IS A MODULE AND NOT A FLAG
    Phase B is not a fresh experiment. It improves ONE Phase A run: it starts
    from that run's checkpoint, selects hypotheses from that run's
    credibility table, and compares against that run's numbers. Get the run
    wrong and every result is meaningless while looking perfectly normal - so
    the attachment is resolved once, verified, and written into the outputs.

WHAT IT VERIFIES
    * The archived run in results/runs/ and the checkpoint still on disk
      carry the SAME seed. A mismatch means a later Phase A run replaced the
      checkpoint after the archive was written, and Phase B refuses rather
      than fine-tuning weights the credibility table does not describe.
    * The credibility table and the per-model paraphrase copy both exist.

ISOLATION
    Phase A's Runtime-Data, checkpoints and results are INPUTS. Phase B sets
    NLI_RUNTIME_ROOT and NLI_PHASE_DIR before any pipeline module resolves a
    path, so encoding, inference and the Step-3 scripts write into Phase B's
    own tree while reading Phase A's through explicit, absolute paths. Phase A
    is never written to.

SEED
    Phase B never draws one. It pins NLI_SEED to the attached run's seed, so
    the fine-tune, the arm draws and every downstream split reproduce that
    run's conditions. Each arm then offsets that seed by a fixed amount per
    arm name, so the three arms differ where they must (the random draw) and
    agree everywhere else.
"""
import json
import os
import re
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE_A_DIR = REPO_ROOT / "Research-Pipeline" / "PhaseA"
PHASE_B_DIR = REPO_ROOT / "Research-Pipeline" / "PhaseB"

RUNS_DIR = PHASE_A_DIR / "Step-4_Consistency-and-Diagnosis" / "results" / "runs"
STEP3_DIRNAME = "Step-3_DkNN-and-Layer-Distance"
STEP2_DIRNAME = "Step-2_Paraphrase-Inference"
ARMS = ("targeted", "random", "oracle")

# Phase B's own tree - created here, never overlapping Phase A
RUNTIME_ROOT = PHASE_B_DIR / "Runtime-Data"
RESULTS_ROOT = PHASE_B_DIR / "results"
GENERATED_ROOT = PHASE_B_DIR / "generated"


def attached_run(model_key, dataset_key, seed=None):
    """The (combination, seed) Phase B attaches to: (run_id, seed).

    Phase A no longer archives whole multi-combination runs. Each combination
    seals its own seed with a record, so the thing to attach to is a RECORD -
    specifically the first seed this combination has a Phase A record for and
    no Phase B record yet.

    Reading it per combination rather than globally is what lets combinations
    advance independently: one can be on its third seed while another is on
    its first, and neither has to wait for the other or be kept alive for it.
    """
    import sys as _sys
    _sys.path[:0] = [str(REPO_ROOT / "Research-Pipeline")]
    from common import seed_registry

    if seed is None:
        a_done = set(seed_registry.completed_seeds(model_key, dataset_key, "A"))
        b_done = set(seed_registry.completed_seeds(model_key, dataset_key, "B"))
        for candidate in seed_registry.load_seeds():
            if candidate in a_done and candidate not in b_done:
                seed = candidate
                break
    if seed is None:
        raise SystemExit(
            f"[phase-b] {model_key} x {dataset_key}: no seed is pending.\n"
            f"          Phase B attaches to a seed that Phase A has RECORDED "
            f"and Phase B has not. Either Phase A has not run for this "
            f"combination, or every recorded seed already has a Phase B "
            f"record.\n"
            f"          Check: python Research-Pipeline/PhaseB/common/"
            f"phase_b_gate.py --status")
    if seed_registry.read_phase_a_record(model_key, dataset_key, seed) is None:
        raise SystemExit(
            f"[phase-b] {model_key} x {dataset_key}: no Phase A record for "
            f"seed {seed}.\n          Phase B cannot run a seed Phase A has "
            f"not sealed - there is no diagnosis to gate on and no checkpoint "
            f"to continue from.")
    return f"{model_key}__{dataset_key}_seed_{seed}", int(seed)


def phase_a_checkpoint(model_key, dataset_key):
    """Phase A's final checkpoint for this combination, as an absolute path."""
    combo = f"{model_key}__{dataset_key}"
    return (PHASE_A_DIR / "Step-1_Train-Filter-Encode" / combo / "results"
            / "checkpoints" / "final")


def phase_a_checkpoint_seed(model_key, dataset_key):
    """The seed stamped on the checkpoint directory, or None."""
    marker = phase_a_checkpoint(model_key, dataset_key).parent / "run_seed.txt"
    if not marker.exists():
        return None
    try:
        return int(marker.read_text().strip())
    except ValueError:
        return None


def phase_a_paths(model_key, dataset_key):
    """Every Phase A artifact Phase B reads, resolved absolutely."""
    combo = f"{model_key}__{dataset_key}"
    return {
        "checkpoint": phase_a_checkpoint(model_key, dataset_key),
        "credibility": PHASE_A_DIR / STEP3_DIRNAME / "results" / combo / "credibility.csv",
        "credibility_summary": PHASE_A_DIR / STEP3_DIRNAME / "results" / combo / "credibility_summary.json",
        "k_selection": PHASE_A_DIR / STEP3_DIRNAME / "results" / combo / "k_selection.json",
        "predictions": PHASE_A_DIR / STEP2_DIRNAME / "results" / combo / "paraphrase_predictions.csv",
        "inference_stats": PHASE_A_DIR / STEP2_DIRNAME / "results" / combo / "inference_stats.json",
        "paraphrases_used": REPO_ROOT / "Runtime-Data" / model_key / dataset_key / "paraphrases_used.csv",
        "train_correct": REPO_ROOT / "Runtime-Data" / model_key / dataset_key / "train_correct.csv",
    }


def arm_seed(base_seed, arm):
    """A per-arm seed derived from the run's, stable and collision-free.

    The arms must agree on everything the run fixes and differ only where
    they are meant to - the random draw. A CRC of the arm name added to the
    run seed gives each arm its own deterministic stream without a second
    source of randomness to record.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} - expected one of {ARMS}")
    return (base_seed + zlib.crc32(arm.encode())) % (2 ** 31 - 1)


def arm_runtime_dir(model_key, dataset_key, arm):
    return RUNTIME_ROOT / arm / model_key / dataset_key


def arm_phase_dir(arm):
    """The results root each arm's pipeline steps resolve against."""
    return RESULTS_ROOT / arm


def arm_results_dir(model_key, dataset_key, arm, step_dirname=STEP3_DIRNAME):
    return arm_phase_dir(arm) / step_dirname / "results" / f"{model_key}__{dataset_key}"


def generated_dir(dataset_key):
    """Phase B's own per-dataset folder.

    Since the augmentation pool became a dataset-level static asset, the only
    thing Phase B writes here is arm_budget.json - the row budget, which is
    the one quantity that genuinely belongs to this phase because it is
    derived from the credibility tables Phase A produces.
    """
    return GENERATED_ROOT / dataset_key


def arm_budget_json(dataset_key, combo):
    """The row budget for ONE combination - written by compute_arm_budget.py,
    read by train_arm.py. The single place that path is defined.

    WHY PER COMBINATION. This used to be one arm_budget.json per DATASET,
    shared by every model on it. Each budget job is submitted for a single
    combination and wrote the file holding only its own budget, so when two
    models' budget jobs ran close together the second overwrote the first,
    and the first model's arms then failed with a KeyError on their own
    combination. One file per combination means no two jobs ever write the
    same file, whatever order they run in.
    """
    return generated_dir(dataset_key) / combo / "arm_budget.json"


def augmentation_bank_csv(dataset_key):
    """The static augmentation bank, read-only, beside the evaluation bank.

    Both banks are built once per dataset by
    setup-files/Paraphrase-Generator/, from the same generator, gates and
    verifier, and both are rewordings OF THE HYPOTHESIS:

        paraphrase_bank.csv    TESTED on, never trained on
        augmentation_bank.csv  TRAINED on, never tested on

    The augmentation bank's duplicate memory was seeded with the evaluation
    bank, and a global leak check ran at merge time, so the two are disjoint
    per hypothesis by construction. Phase B reads this file and never writes
    it - the pool no longer depends on which models are in the study, so
    adding a model cannot leave it partially covered.
    """
    dataset_dirs = {"SNLI": "Datasets/SNLI-Stanford_NLI",
                    "MNLI": "Datasets/MNLI-MultiGenre_NLI",
                    "ANLI": "Datasets/ANLI-Adversarial_NLI"}
    if dataset_key not in dataset_dirs:
        raise ValueError(f"unknown dataset {dataset_key!r} - expected one of "
                         f"{sorted(dataset_dirs)}")
    return (REPO_ROOT / dataset_dirs[dataset_key] / "paraphrases"
            / "augmentation_bank.csv")


def wipe_arm_workspace(model_key, dataset_key, arm):
    """Delete everything a previous attempt at THIS arm left behind.

    An arm is rerun after a failure or a cancellation, and whatever the last
    attempt wrote is a partial state of unknown depth: weights saved from an
    interrupted epoch, a bank encoded by weights that no longer exist, a
    prediction table half-written. Reusing any of it would produce a result
    that looks finished and is not comparable to the other arms, which is a
    worse outcome than paying for the training again.

    So every rerun starts from nothing. Only this arm's own directories are
    touched - the other arms, Phase A, and the datasets are untouched.
    """
    import shutil
    combo = f"{model_key}__{dataset_key}"
    phase = arm_phase_dir(arm)
    targets = [
        arm_runtime_dir(model_key, dataset_key, arm),
        phase / "Step-1_Train-Filter-Encode" / combo / "results",
        phase / "Step-2_Paraphrase-Inference" / "results" / combo,
        phase / STEP3_DIRNAME / "results" / combo,
        phase / "Step-0_Arm" / "results" / combo,
    ]
    removed = 0
    for target in targets:
        if target.exists():
            shutil.rmtree(target)
            removed += 1
    return removed, targets


def activate(model_key, dataset_key, arm, seed):
    """Point every pipeline path at THIS arm, before anything resolves one.

    Must run before common.config_loader is used to build a path, which in
    practice means before the encoding, inference and Step-3 modules are
    imported by the caller.
    """
    os.environ["NLI_SEED"] = str(seed)
    os.environ["NLI_RUNTIME_ROOT"] = str(RUNTIME_ROOT / arm)
    os.environ["NLI_PHASE_DIR"] = str(arm_phase_dir(arm))
    arm_runtime_dir(model_key, dataset_key, arm).mkdir(parents=True, exist_ok=True)


def resolve(model_key, dataset_key, arm=None, require_checkpoint=True):
    """Attach to this combination's pending Phase A seed, verifying coherence.

    The seed guard below is the important part: the checkpoint on disk carries
    the seed it was trained under, and if that disagrees with the record's
    seed the run is refused. Without it an arm could continue from weights
    belonging to a DIFFERENT sample and the comparison would mix seeds
    invisibly.
    """
    run_id, run_seed = attached_run(model_key, dataset_key)
    paths = phase_a_paths(model_key, dataset_key)

    missing = [n for n, p in paths.items()
               if n in ("credibility", "paraphrases_used") and not p.exists()]
    if missing:
        raise SystemExit(
            f"[phase-b] {model_key} x {dataset_key}: missing Phase A artifacts "
            f"{missing}\n          Phase B reads a finished run - these are "
            f"produced by Steps 2 and 3.")

    ckpt_seed = phase_a_checkpoint_seed(model_key, dataset_key)
    start_from = paths["checkpoint"]
    published = False
    if not start_from.exists():
        # A combination that uses an official published checkpoint never
        # trained in Phase A, so it has no local weights - but it still
        # passed the gate and is still a model Phase B can improve. Continue
        # from the published weights instead. They carry no run seed, which
        # is correct: nothing about them varies between Phase A runs.
        fallback = REPO_ROOT / "Models" / "finetuned" / f"{model_key}__{dataset_key}"
        if (fallback / "config.json").exists():
            start_from, published, ckpt_seed = fallback, True, None
    paths["checkpoint"] = start_from
    if require_checkpoint:
        if not start_from.exists():
            raise SystemExit(
                f"[phase-b] no weights to continue from for "
                f"{model_key} x {dataset_key}.\n"
                f"          Looked for a Phase A checkpoint at\n"
                f"            {phase_a_checkpoint(model_key, dataset_key)}\n"
                f"          and a published one at\n"
                f"            {REPO_ROOT / 'Models' / 'finetuned' / (model_key + '__' + dataset_key)}")
        if ckpt_seed is not None and ckpt_seed != run_seed:
            raise SystemExit(
                f"[phase-b] REFUSING TO RUN: the archived run is seed "
                f"{run_seed} but the checkpoint on disk carries {ckpt_seed}.\n"
                f"          A later Phase A run replaced these weights after "
                f"the archive was written, so the credibility table and the "
                f"model no longer describe each other. Re-run Phase A and its "
                f"aggregation, or restore the matching checkpoint.")

    seed = arm_seed(run_seed, arm) if arm else run_seed
    return {
        "run_id": run_id,
        "run_seed": run_seed,
        "checkpoint_seed": ckpt_seed,
        "checkpoint_is_published": published,
        "arm": arm,
        "seed": seed,
        "model_key": model_key,
        "dataset_key": dataset_key,
        "combo": f"{model_key}__{dataset_key}",
        "phase_a": {k: str(v) for k, v in paths.items()},
    }
