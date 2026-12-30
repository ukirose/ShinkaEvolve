"""An evaluator as the examples write it: shinka runs the program and reports."""

import argparse
from pathlib import Path

from shinka.core import run_shinka_eval

parser = argparse.ArgumentParser()
parser.add_argument("--program_path")
parser.add_argument("--results_dir")
parser.add_argument("--mode")
args = parser.parse_args()
run_shinka_eval(
    program_path=args.program_path,
    results_dir=args.results_dir,
    experiment_fn_name="run_experiment",
    num_runs=1,
    aggregate_metrics_fn=lambda runs: {"combined_score": 1.0},
)
Path(args.results_dir, "witness.txt").write_text("run_shinka_eval returned\n")
