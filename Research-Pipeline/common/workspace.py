"""Runtime-Data lifecycle - the ONLY place run-derived data lives and dies.

Datasets/ is read-only (raw corpora + the static paraphrase banks). Every
run-derived artifact of a combination - the reduced dataset copy, the
hypothesis/paraphrase encodings and the per-model paraphrase copy - lives in
Runtime-Data/<MODEL>/<DATASET>/.

clean_combo_workspace() is called at the START of a combination's Step-1 run:
it deletes the combination's Runtime-Data folder AND its Step-2/3/4 result
folders from any previous run, so runs never mix leftovers. The Optuna studies
and tuned configs are preserved; checkpoints are governed by training's
seed guard - every run (fresh random seed) retrains, while a resubmitted
run with the SAME pinned NLI_SEED resumes its rolling checkpoint.
"""
import shutil

from .config_loader import combo_runtime_dir, step_results_dir
from .logging_utils import log

_DOWNSTREAM_STEP_DIRS = (
    "Step-2_Paraphrase-Inference",
    "Step-3_DkNN-and-Layer-Distance",
    "Step-4_Consistency-and-Diagnosis",
)


def clean_combo_workspace(cfg):
    """Fresh start for one combination: wipe derived data + stale results."""
    targets = [combo_runtime_dir(cfg)]
    targets += [step_results_dir(d, cfg) for d in _DOWNSTREAM_STEP_DIRS]
    removed = 0
    for target in targets:
        if target.exists():
            shutil.rmtree(target)
            removed += 1
    removed += _clear_arm_outputs(cfg)
    combo_runtime_dir(cfg).mkdir(parents=True, exist_ok=True)
    log("CLEAN", f"workspace reset ({removed} leftover folder(s) removed) -> "
        f"{combo_runtime_dir(cfg)}",
        cfg.get("model_key"), cfg.get("dataset_key"))


def _clear_arm_outputs(cfg):
    """Clear all three Phase B arms' outputs for this combination.

    WHY HERE. A new seed's Phase A is the one moment when no arm of this
    combination can be running (the previous seed's Phase B must be closed
    before this runs), and before any arm of THIS seed has started. Each arm
    clears only ITS OWN folders when it starts, so until the other two arms
    start, their folders still hold whatever was there before - and the arm
    that finishes first seals against them.



    Uses phaseb_context.wipe_arm_workspace - the exact clearing each arm
    already applies to itself - so the two can never disagree on what an
    arm's output is. Phase B never calls this module, so an arm never clears
    another arm mid-run.
    """
    import importlib.util
    from .config_loader import REPO_ROOT
    path = REPO_ROOT / "Research-Pipeline" / "PhaseB" / "common" / "phaseb_context.py"
    spec = importlib.util.spec_from_file_location("_phaseb_context_for_clean", path)
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    removed = 0
    for arm in C.ARMS:
        n, _ = C.wipe_arm_workspace(cfg["model_key"], cfg["dataset_key"], arm)
        removed += n
    return removed
