"""The run seed lifecycle - ONE seed per research run, fully automatic.

THE SEMANTICS (why two layers):
* WITHIN a run the seed must be CONSTANT: the twelve combination jobs, the
  aggregation job and any SLURM requeue of a crashed job are one coherent
  research sample - and training's seed guard resumes a crash only when the
  seed matches.
* ACROSS runs the seed must be FRESH: the same seed reproduces (almost
  bit-identically) the same trained models and the same results, so
  averaging repeated runs is meaningful only when every run draws its own
  random seed.

THE MECHANISM (zero manual steps):
* The first pipeline job of a run finds no Runtime-Data/run_seed.json,
  draws a random seed and claims the file ATOMICALLY (O_CREAT | O_EXCL is a
  single kernel syscall - if two jobs race, exactly one creates the file and
  the other gets FileExistsError and reads the winner's seed). A reader that
  catches the file created-but-not-yet-written retries briefly, and the
  winner itself re-reads the file after writing and adopts what is on disk.
* Every later job of the run - including a requeued crash - reads the same
  file, so the whole run shares one seed with nothing exported by hand.
* The aggregation job archives the run under that seed and then RETIRES the
  file, so the next combination job anyone submits starts a fresh run with
  a fresh seed, automatically.
* An explicit NLI_SEED in the environment overrides everything (exact
  reproduction of a past run) and leaves the file untouched.

The file lives at the Runtime-Data ROOT - outside every combination's
<MODEL>/<DATASET> folder, so per-combination workspace wipes never touch it,
and .gitignore keeps it local.
"""
import json
import os
import random
import time

from .config_loader import RUNTIME_DIR
from .logging_utils import log

SEED_FILE = RUNTIME_DIR / "run_seed.json"


def _read_seed_file():
    """Parse the seed file, retrying briefly while a racing writer finishes."""
    for _ in range(20):
        try:
            payload = json.loads(SEED_FILE.read_text())
            return int(payload["seed"])
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError):
            time.sleep(0.25)
    raise RuntimeError(f"could not read a valid seed from {SEED_FILE} - "
                       f"delete the file and resubmit")


def ensure_run_seed():
    """Resolve the run's seed: environment -> shared file -> fresh claim.

    Sets NLI_SEED in the environment either way, so every child process
    (the per-step subprocesses, training, encoding) inherits it through the
    normal load_config() injection. Returns (seed, source) where source is
    'env', 'file' or 'new'.
    """
    pinned = os.environ.get("NLI_SEED")
    if pinned is not None:
        return int(pinned), "env"

    if SEED_FILE.exists():
        seed = _read_seed_file()
        os.environ["NLI_SEED"] = str(seed)
        return seed, "file"

    seed = random.SystemRandom().randint(1, 2 ** 31 - 1)
    SEED_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(SEED_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        seed = _read_seed_file()             # lost the race - use the winner's
        os.environ["NLI_SEED"] = str(seed)
        return seed, "file"
    with os.fdopen(fd, "w") as f:
        json.dump({"seed": seed, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    # belt over the O_EXCL claim: adopt whatever the file holds AFTER the
    # write, so even a pathological double-create on a quirky network
    # filesystem converges every job on ONE seed
    seed = _read_seed_file()
    os.environ["NLI_SEED"] = str(seed)
    return seed, "new"


def current_run_seed():
    """The run's seed WITHOUT creating one: environment -> file -> None.

    The aggregation job uses this - it must never open a new run by itself.
    Returns (seed, source) with source 'env', 'file' or (None, None).
    """
    pinned = os.environ.get("NLI_SEED")
    if pinned is not None:
        return int(pinned), "env"
    if SEED_FILE.exists():
        seed = _read_seed_file()
        os.environ["NLI_SEED"] = str(seed)
        return seed, "file"
    return None, None


def retire_run_seed(seed):
    """End the run: remove the shared file so the NEXT job starts fresh.

    Called by the aggregation flow after a successful archive. A mismatching
    file (someone already started a newer run) is left alone, loudly.
    """
    if not SEED_FILE.exists():
        return
    try:
        on_disk = _read_seed_file()
    except RuntimeError:
        on_disk = None
    if on_disk is not None and on_disk != int(seed):
        log("WARN", f"run seed file holds {on_disk}, not {seed} - a newer run "
            f"already started; leaving the file in place")
        return
    SEED_FILE.unlink(missing_ok=True)
    log("PIPELINE", f"run seed {seed} retired - the next pipeline job "
        f"submitted starts a FRESH run with a fresh seed")
