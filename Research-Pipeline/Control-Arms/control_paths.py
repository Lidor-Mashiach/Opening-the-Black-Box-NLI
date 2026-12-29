"""Where everything of this folder is, and the names and the seeds of the arms. Imports nothing of the project.

train_control_arm.py needs these before it imports the project, because the
project reads the folders and the seed of a run from environment variables.
"""
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "Held-Out-Evaluation"))      # the gates, the test banks and the exports

SEED = 2134331396                 # the only seed whose weights were kept
ARMS = ("no-data", "repeat-data", "targeted", "random", "low-credibility")


def arm_seed(arm):
    """The rule of phaseb_context.arm_seed, which accepts only the names of Phase B.

    targeted and random get the seeds that they had in Phase B.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}, expected one of {ARMS}")
    return (SEED + zlib.crc32(arm.encode())) % (2 ** 31 - 1)


def root(smoke=None):
    """Everything is written below this folder. Each smoke test has its own."""
    return HERE / "smoke" / smoke if smoke else HERE


def result_dir(combo, arm, smoke=None):
    return root(smoke) / "results" / f"{combo}_seed_{SEED}" / arm


def gate_dir(name):
    return HERE / "results" / "gates" / name


def export_path(dataset, smoke=None):
    return root(smoke) / f"Control-Arms-Export-{dataset}.zip"
