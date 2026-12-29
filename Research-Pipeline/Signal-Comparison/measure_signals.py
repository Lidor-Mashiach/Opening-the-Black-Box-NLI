"""Measure every signal of one fine-tuned model, for its training and its test hypotheses.

Inference and nearest neighbors only, nothing is trained. The model is the one of
Phase A on the last seed, and so are the functions: build_filtered_dataset,
encode_hypothesis_bank and neighbor_labels_pass. The measurement is in signal_run.py.

This file only prepares the folders. The project functions find the weights and
write their files through environment variables, so these are set here, before
any module of the project is imported. Nothing is written to PhaseA/ or to
Runtime-Data/.

The bank of representations is large, up to about 150 GB. It is written to
NLI_BANK_ROOT when this is set, for example to a local disk, and it is deleted at
the end, also after an error.

Run:  python measure_signals.py --model BERT-base --dataset ANLI
"""
import argparse
import os

import signal_paths


def main(model, dataset, smoke=None):
    work = signal_paths.result_dir(f"{model}__{dataset}", smoke) / "work"
    os.environ["NLI_SEED"] = str(signal_paths.SEED)
    os.environ["NLI_PHASE_DIR"] = str(work / "phase")
    os.environ["NLI_RUNTIME_ROOT"] = str(work / "runtime")
    os.environ.setdefault("NLI_BANK_ROOT", str(work / "bank"))

    import signal_run                                # here and not above, for the reason in the first lines
    signal_run.run(model, dataset, work, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--smoke", metavar="NAME", help="50 hypotheses and a small bank, into smoke/NAME/")
    args = parser.parse_args()
    main(args.model, args.dataset, args.smoke)
