"""Where everything of this folder is. Imports nothing of the project.

measure_signals.py needs these paths before it imports the project, because the
project reads the folders of a run from environment variables.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "Held-Out-Evaluation"))      # the gates, the exports and the signals

SEED = 2134331396                 # the only seed whose weights were kept
K = 75                            # neighbors at every layer, as in the whole study


def root(smoke=None):
    """Everything is written below this folder. Each smoke test has its own."""
    return HERE / "smoke" / smoke if smoke else HERE


def result_dir(combo, smoke=None):
    return root(smoke) / "results" / f"{combo}_seed_{SEED}"


def smoke_passed_dir(model):
    return HERE / "results" / "gates" / f"smoke_{model}"


def export_path(dataset, smoke=None):
    return root(smoke) / f"Signal-Comparison-Export-{dataset}.zip"
