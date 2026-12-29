"""Run one arm on 50 hypotheses, to find crashes before the long jobs.

With the real model on ANLI, 200 training rows, and the targeted arm. Everything is
written to smoke/<MODEL>/, which is deleted when all the steps passed. Gates 1 and 1b
run in full. It needs the finished held-out run of the same combination. That it
passed is written to results/gates/smoke_<MODEL>/.

Run:  python smoke_test.py --model BERT-base
"""
import argparse
import shutil
import subprocess
import sys

import control_paths                                 # first, it sets the import path
import held_out


def main(model, local_disk):
    passed, folder = control_paths.gate_dir(f"smoke_{model}"), control_paths.root(model)
    if held_out.is_done(passed):
        print(f"The smoke test of {model} already passed, nothing to do")
        return
    shutil.rmtree(folder, ignore_errors=True)
    disk = ["--local-disk", local_disk] if local_disk else []
    for script, *arguments in (["train_control_arm.py", "--model", model, "--dataset", "ANLI", "--arm", "targeted",
                                "--smoke", model, *disk],
                               ["summarize.py", "--smoke", model]):
        print(f"\n===== {script} {' '.join(arguments)}", flush=True)
        code = subprocess.run([sys.executable, "-u", str(control_paths.HERE / script), *arguments]).returncode
        if code:
            sys.exit(f"SMOKE TEST FAILED in {script}. The files are in smoke/{model}")
    shutil.rmtree(folder)
    held_out.finish_folder(held_out.start_folder(passed))
    print(f"\nSMOKE TEST PASSED: {model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="BERT-base", choices=held_out.MODELS)
    parser.add_argument("--local-disk", metavar="FOLDER", help="where the training copy and the weights are written")
    args = parser.parse_args()
    main(args.model, args.local_disk)
