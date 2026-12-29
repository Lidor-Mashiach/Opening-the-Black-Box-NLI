"""Run the whole flow on 50 hypotheses, to find crashes before the long jobs.

From the bank to the tables, with the real models, on ANLI. Everything is written
to smoke/<MODEL>/, which is deleted when all the steps passed. Gates 1 and 1b run
in full. Gate 2 runs only for BERT-base, on 50 training hypotheses, so its numbers
are not compared. That it passed is written to results/gates/smoke_<MODEL>/.

Run:  python smoke_test.py --model BERT-base
"""
import argparse
import shutil
import subprocess
import sys

import held_out
from evaluate_held_out import GATE_2


def main(model):
    name = ["--smoke", model]
    run = ["evaluate_held_out.py", "--model", model, "--dataset", "ANLI", *name]
    steps = [["build_test_bank.py", "--dataset", "ANLI", *name]]
    steps += [[*run, "--stage", "gate2"]] if model == GATE_2[0] else []
    steps += [run, ["summarize.py", *name]]
    passed, folder = held_out.gate_dir(f"smoke_{model}"), held_out.root(model)
    if held_out.is_done(passed):
        print(f"The smoke test of {model} already passed, nothing to do")
        return
    shutil.rmtree(folder, ignore_errors=True)
    for script, *arguments in steps:
        print(f"\n===== {script} {' '.join(arguments)}", flush=True)
        code = subprocess.run([sys.executable, "-u", str(held_out.HERE / script), *arguments]).returncode
        if code:
            sys.exit(f"SMOKE TEST FAILED in {script}. The files are in smoke/{model}")
    shutil.rmtree(folder)
    held_out.finish_folder(held_out.start_folder(passed))
    print(f"\nSMOKE TEST PASSED: {model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="BERT-base", choices=held_out.MODELS)
    main(parser.parse_args().model)
