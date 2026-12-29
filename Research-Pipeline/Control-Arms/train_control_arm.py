"""Train one arm for one epoch from the weights of Phase A, and measure it in two places.

The arms are in selections.py, the training is in training.py, and the job is in
control_run.py. This file only prepares the folders and the seed. The project reads
them from environment variables, so they are set here, before any module of the
project is imported. Nothing is written to PhaseA/, PhaseB/ or Runtime-Data/.

The training copy and the weights of the arm are written to --local-disk, and are
deleted at the end, also after an error. Without it they go to a folder of this run.

Run:  python train_control_arm.py --model BERT-base --dataset ANLI --arm no-data
"""
import argparse
import os
from pathlib import Path

import control_paths


def main(model, dataset, arm, local_disk=None, smoke=None):
    work = Path(local_disk) if local_disk else control_paths.result_dir(f"{model}__{dataset}", arm, smoke) / "work"
    work = work.resolve() / "control-arm"
    os.environ["NLI_SEED"] = str(control_paths.arm_seed(arm))
    os.environ["NLI_PHASE_DIR"] = str(work / "phase")
    os.environ["NLI_RUNTIME_ROOT"] = str(work / "runtime")
    os.environ.pop("NLI_BANK_ROOT", None)

    import control_run                               # here and not above, for the reason in the first lines
    control_run.run(model, dataset, arm, work, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--arm", required=True, choices=control_paths.ARMS)
    parser.add_argument("--local-disk", metavar="FOLDER", help="where the training copy and the weights are written")
    parser.add_argument("--smoke", metavar="NAME", help="50 hypotheses and 200 training rows, into smoke/NAME/")
    args = parser.parse_args()
    main(args.model, args.dataset, args.arm, args.local_disk, args.smoke)
