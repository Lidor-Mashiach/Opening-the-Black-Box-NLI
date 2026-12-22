"""Per-combination seed selection from a fixed registry - the run ledger.

WHAT THIS REPLACES, AND WHY
    The published study ran one seed at a time ACROSS ALL COMBINATIONS: a
    shared Runtime-Data/run_seed.json held the seed, every combination job
    read it, and the aggregation job retired it so the next submission drew a
    fresh one. That coupling forced two things we can no longer afford.

    First, every combination's derived data had to stay on disk until the
    aggregation job had read all of it - the reduced dataset copy, the
    encodings, the checkpoints, for every combination at once. With 7 models
    over 3 datasets and 8B decoders whose representation bank alone runs to
    hundreds of gigabytes, that is not storable.

    Second, adding a seed meant re-running the whole project, because the
    cross-run statistics were computed from artifacts that only existed
    together during a run.

THE NEW MODEL
    Seeds live in configs/seeds.json, an ORDERED list. A combination is run
    against them one at a time, and each completed (combination, seed) leaves
    a small JSON RECORD behind:

        PhaseA/results/records/<combo>/seed_<SEED>.json
        PhaseB/results/records/<combo>/seed_<SEED>.json

    Both ledgers sit outside every folder a run deletes. See PHASE_A_RECORDS
    below for why that placement is load-bearing.

    The record holds every number the analysis needs. Once it is written, all
    the heavy derived data of that (combination, seed) can be deleted - it has
    served its purpose and is exactly reproducible from the seed if ever
    needed again.

    Selecting a seed is therefore just: read the registry in order, return the
    first one this combination has no record for. That gives three properties
    the old mechanism could not:

      * a combination never repeats a seed, because the record IS the marker
      * combinations are INDEPENDENT - one can be on seed 3 while another is
        on seed 1, and nothing has to be held alive to coordinate them
      * adding a seed to the registry, or a model to the study, needs no
        re-run of anything that already finished

    Mean and standard deviation are computed at the end from the records, and
    because every combination draws from the SAME ordered registry, the set of
    seeds is identical across combinations once they have all caught up - so
    cross-model comparison at a fixed seed stays valid.

WHAT IS NOT CHANGED
    Within a single (combination, seed) run the seed is constant and is
    exported as NLI_SEED, exactly as before, so training's seed guard, the
    val/test split and every downstream consumer behave identically. This
    module decides WHICH seed a job runs - it does not change what a seed
    does.
"""
import json
import os
from pathlib import Path

from .config_loader import CONFIGS_DIR, REPO_ROOT
from . import atomic_io
from .logging_utils import log

SEEDS_FILE = CONFIGS_DIR / "seeds.json"

# Step-4's results folder. Aggregated CSVs are written here by
# aggregate_seeds.py. It is NOT where the records live - see PHASE_A_RECORDS.
PHASE_A_RESULTS = (REPO_ROOT / "Research-Pipeline" / "PhaseA"
                   / "Step-4_Consistency-and-Diagnosis" / "results")

# The ledgers. Both sit OUTSIDE every folder a run deletes.
#
# The Phase A records used to live in PHASE_A_RESULTS/<combo>/seeds/. That is
# inside Step-4's per-combination results folder, which clean_combo_workspace
# deletes at the START of every Phase A run so a new run never mixes with the
# last one's leftovers. So every new seed deleted the record of the seed
# before it: the rotation saw the earlier seed as never run, went back to it,
# and alternated between the first two seeds forever without reaching five.
#
# A record is the permanent result of a finished seed. It must not live in a
# folder that exists to be wiped. This mirrors how the Phase B records were
# already placed, which is why Phase B was never affected.
PHASE_A_RECORDS = (REPO_ROOT / "Research-Pipeline" / "PhaseA" / "results"
                   / "records")
PHASE_B_RECORDS = (REPO_ROOT / "Research-Pipeline" / "PhaseB" / "results"
                   / "records")


# ---- the registry ------------------------------------------------------

def load_seeds():
    """The ordered seed list. Order is meaningful and must never be shuffled.

    Combinations walk the list in order, so a combination that has done two
    seeds has done the FIRST two. Reordering the file would make an already
    completed seed look pending and a pending one look done.
    """
    if not SEEDS_FILE.exists():
        raise SystemExit(
            f"[seeds] missing {SEEDS_FILE}\n"
            f"        It holds the ordered list of research seeds. Create it as\n"
            f'        {{"seeds": [1299843651, 1889936735, ...]}}')
    payload = json.loads(SEEDS_FILE.read_text())
    seeds = [int(s) for s in payload["seeds"]]
    if len(set(seeds)) != len(seeds):
        dupes = sorted({s for s in seeds if seeds.count(s) > 1})
        raise SystemExit(f"[seeds] {SEEDS_FILE} lists duplicate seed(s) "
                         f"{dupes}. A repeated seed would be recorded once and "
                         f"silently reduce n_runs.")
    if not seeds:
        raise SystemExit(f"[seeds] {SEEDS_FILE} lists no seeds")
    return seeds


# ---- record locations --------------------------------------------------

def combo_name(model_key, dataset_key):
    return f"{model_key}__{dataset_key}"


def phase_a_seed_dir(model_key, dataset_key):
    return PHASE_A_RECORDS / combo_name(model_key, dataset_key)


def phase_a_record(model_key, dataset_key, seed):
    return phase_a_seed_dir(model_key, dataset_key) / f"seed_{seed}.json"


def phase_b_seed_dir(model_key, dataset_key):
    return PHASE_B_RECORDS / combo_name(model_key, dataset_key)


def phase_b_record(model_key, dataset_key, seed):
    return phase_b_seed_dir(model_key, dataset_key) / f"seed_{seed}.json"


# ---- selection ---------------------------------------------------------

def completed_seeds(model_key, dataset_key, phase="A"):
    """Seeds this combination already has a record for, registry order.

    A record file that exists but does not parse is treated as NOT completed
    and reported: a truncated record - a job killed mid-write - must be redone
    rather than counted, because a half-written record would drop the
    combination out of the seed rotation while contributing nothing to the
    statistics.
    """
    record_of = phase_a_record if phase == "A" else phase_b_record
    done, broken = [], []
    for seed in load_seeds():
        path = record_of(model_key, dataset_key, seed)
        if not path.exists():
            continue
        try:
            json.loads(path.read_text())
            done.append(seed)
        except (json.JSONDecodeError, OSError):
            broken.append(seed)
    if broken:
        log("WARN", f"unreadable Phase {phase} record(s) for seed(s) {broken} - "
            f"treated as NOT done and will be redone", model_key, dataset_key)
    return done


def next_seed(model_key, dataset_key, phase="A"):
    """The first registry seed with no record, or None when all are done."""
    done = set(completed_seeds(model_key, dataset_key, phase))
    for seed in load_seeds():
        if seed not in done:
            return seed
    return None


def resolve_seed_for_run(model_key, dataset_key):
    """Pick this job's seed and export it, or stop cleanly when finished.

    An explicit NLI_SEED overrides the registry entirely - that is how a past
    run is reproduced exactly - but it is still checked against the registry,
    because a seed outside the list would produce a record no aggregation
    counts, and silently doing nothing useful is worse than refusing.
    """
    seeds = load_seeds()
    pinned = os.environ.get("NLI_SEED")
    if pinned is not None:
        seed = int(pinned)
        if seed not in seeds:
            raise SystemExit(
                f"[seeds] NLI_SEED={seed} is not in {SEEDS_FILE}. Records are "
                f"aggregated over the registry, so a seed outside it would be "
                f"written and never counted. Add it to the registry, or unset "
                f"NLI_SEED to take the next pending one.")
        log("SEEDS", f"seed {seed} pinned by NLI_SEED (position "
            f"{seeds.index(seed) + 1}/{len(seeds)})", model_key, dataset_key)
        return seed

    done = completed_seeds(model_key, dataset_key)
    seed = next_seed(model_key, dataset_key)
    if seed is None:
        return None
    os.environ["NLI_SEED"] = str(seed)
    log("SEEDS", f"seed {seed} selected - position {seeds.index(seed) + 1} of "
        f"{len(seeds)}, {len(done)} already recorded for this combination",
        model_key, dataset_key)
    return seed


# ---- writing records ---------------------------------------------------

def write_phase_a_record(model_key, dataset_key, seed, payload):
    """Persist one (combination, seed) Phase A result. Written LAST.

    This file is both the research record and the completion marker, so it is
    written only after everything it describes succeeded, and it is written
    atomically - a partially written marker would take the combination out of
    the seed rotation while holding no usable numbers.
    """
    path = phase_a_record(model_key, dataset_key, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"model": model_key, "dataset": dataset_key, "seed": int(seed),
            "phase": "A", **payload}
    # atomic_io: a temporary file private to THIS process. The shared
    # `<record>.tmp` it replaces collided when two arms sealed at once - one
    # renamed it away and the other's rename then failed.
    atomic_io.write_json(path, body)
    log("SEEDS", f"Phase A record written -> {path}", model_key, dataset_key)
    return path


def write_phase_b_record(model_key, dataset_key, seed, payload):
    """Persist one (combination, seed) Phase B result, or its exemption.

    A combination Phase A did not qualify still gets a record, carrying
    needs_phase_b=False. The absence of a file means 'not run yet', so an
    exemption must be recorded explicitly - otherwise a combination Phase A
    excluded would be retried on every submission forever.
    """
    path = phase_b_record(model_key, dataset_key, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"model": model_key, "dataset": dataset_key, "seed": int(seed),
            "phase": "B", **payload}
    # atomic_io: a temporary file private to THIS process. The shared
    # `<record>.tmp` it replaces collided when two arms sealed at once - one
    # renamed it away and the other's rename then failed.
    atomic_io.write_json(path, body)
    log("SEEDS", f"Phase B record written -> {path}", model_key, dataset_key)
    return path


def read_phase_a_record(model_key, dataset_key, seed):
    """The Phase A record Phase B continues from, or None."""
    path = phase_a_record(model_key, dataset_key, seed)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


# ---- reporting ---------------------------------------------------------

def progress(models, datasets):
    """Rows describing where every combination stands, for the status view."""
    seeds = load_seeds()
    rows = []
    for dataset in datasets:
        for model in models:
            a_done = completed_seeds(model, dataset, "A")
            b_done = completed_seeds(model, dataset, "B")
            rows.append({"combo": combo_name(model, dataset),
                         "model": model, "dataset": dataset,
                         "phase_a_done": len(a_done),
                         "phase_b_done": len(b_done),
                         "total_seeds": len(seeds),
                         "next_a": next_seed(model, dataset, "A"),
                         "next_b": next_seed(model, dataset, "B")})
    return rows
