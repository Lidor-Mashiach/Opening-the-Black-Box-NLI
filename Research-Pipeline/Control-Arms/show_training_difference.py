"""Show every line that differs between the training block of Phase B and the copy in training.py.

Run:  python show_training_difference.py
"""
import difflib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "PhaseB" / "Step-2_Train-Arms" / "train_arm.py"
COPY = HERE / "training.py"
FIRST, LAST = "    # ---- 2. the augmented training set", ("    # ---- 5. the FIXED", "    # ---- the end of the copy")


def block(path):
    text = path.read_text(encoding="utf-8")
    start = text.index(FIRST)
    end = min(text.index(mark, start) for mark in LAST if mark in text[start:])
    return text[start:end].rstrip().splitlines()


if __name__ == "__main__":
    old, new = block(ORIGINAL), block(COPY)
    print(f"{len(old)} lines in PhaseB/Step-2_Train-Arms/train_arm.py, {len(new)} in Control-Arms/training.py")
    difference = list(difflib.unified_diff(old, new, "train_arm.py", "training.py", lineterm="", n=2))
    print("\n".join(difference) if difference else "identical")
