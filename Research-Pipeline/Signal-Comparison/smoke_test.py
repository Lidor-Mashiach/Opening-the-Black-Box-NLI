"""Run the whole flow on 50 hypotheses, to find crashes before the long jobs.

With the real model on ANLI, and a bank of the first 2,000 training examples.
Everything is written to smoke/<MODEL>/, which is deleted when all the steps passed.
Gates 1 and 1b run in full. The others are calculated and not compared, because
the bank is small. That it passed is written to results/gates/smoke_<MODEL>/.

Run:  python smoke_test.py --model BERT-base
"""
import argparse
import shutil
import subprocess
import sys

import signal_paths                                  # first, it sets the import path
import held_out


def main(model):
    passed, folder = signal_paths.smoke_passed_dir(model), signal_paths.root(model)
    if held_out.is_done(passed):
        print(f"The smoke test of {model} already passed, nothing to do")
        return
    shutil.rmtree(folder, ignore_errors=True)
    for script, *arguments in (["measure_signals.py", "--model", model, "--dataset", "ANLI", "--smoke", model],
                               ["summarize.py", "--smoke", model]):
        print(f"\n===== {script} {' '.join(arguments)}", flush=True)
        code = subprocess.run([sys.executable, "-u", str(signal_paths.HERE / script), *arguments]).returncode
        if code:
            sys.exit(f"SMOKE TEST FAILED in {script}. The files are in smoke/{model}")
    shutil.rmtree(folder)
    held_out.finish_folder(held_out.start_folder(passed))
    print(f"\nSMOKE TEST PASSED: {model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="BERT-base", choices=held_out.MODELS)
    main(parser.parse_args().model)
