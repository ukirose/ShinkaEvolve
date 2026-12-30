"""The evaluator of every case. Plain Python, so any environment and image runs it.

It writes each step to witness.txt next to its results. That is the only
account of what happened that does not come from the launcher.
"""

import argparse
import json
import os
import signal
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--program_path")
parser.add_argument("--results_dir")
parser.add_argument("--mode")
args = parser.parse_args()
os.makedirs(args.results_dir, exist_ok=True)


def result(name, text):
    with open(os.path.join(args.results_dir, name), "w") as handle:
        handle.write(text)


def note(text):
    with open(os.path.join(args.results_dir, "witness.txt"), "a") as handle:
        handle.write(text + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def metrics():
    result("metrics.json", json.dumps({"combined_score": 7.0}))


def correct(value=True, error=None):
    result("correct.json", json.dumps({"correct": value, "error": error}))


def sleep():
    note("sleeping")
    time.sleep(600)
    note("woke up by itself")


note("started by " + sys.executable)
mode = args.mode
if mode == "kill-9":
    note("sending signal 9 to itself")
    os.kill(os.getpid(), signal.SIGKILL)
elif mode == "memory":
    held = []
    for step in range(1, 65):  # 512 MB, far above the limit of the case
        held.append(b"x" * (8 << 20))
        note(f"holding {step * 8} MB")
    note("got all the memory")
elif mode == "exit-3":
    note("leaving with 3")
    sys.exit(3)
elif mode == "raise":
    note("raising")
    raise RuntimeError("the evaluator raises")
elif mode == "nothing":
    note("leaving with 0, no files")
elif mode == "only-metrics":
    metrics()
    note("leaving with 0, metrics.json only")
elif mode == "only-correct":
    correct()
    note("leaving with 0, correct.json only")
elif mode == "broken-json":
    metrics()
    result("correct.json", '{"correct": tru')
    note("leaving with 0, correct.json is broken")
elif mode == "fine":
    metrics()
    correct()
    note("leaving with 0, both files")
elif mode == "fine-then-exit-3":
    metrics()
    correct()
    note("leaving with 3, both files")
    sys.exit(3)
elif mode == "incorrect-then-exit-1":
    metrics()
    correct(False, "case 7 is wrong")
    note("leaving with 1, both files, not correct")
    sys.exit(1)
elif mode == "sleep":
    sleep()
elif mode == "fine-then-sleep":
    metrics()
    correct()
    sleep()
else:
    raise SystemExit(f"unknown mode {mode}")
