"""Compare main with a pull request, in alternating runs on one machine.

    python measure/measure.py pr9 MAIN PR     clustering, measured by replay9.py
    python measure/measure.py pr10 MAIN PR    one evaluation, and 16 runs with 8 workers

MAIN and PR are checkouts of the two versions. Both use the same installed packages:
PYTHONPATH selects the version. The first round warms up the caches and is not counted.
After that, main runs first in one pair and second in the next. The script stops at the
first run that fails or does not report all of its numbers.
"""

import argparse
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BRANCHES = {"pr9": "cluster-in-embedding-span", "pr10": "lazy-eval-import"}
REPLAY = Path(__file__).resolve().with_name("replay9.py")
MEMORY = "peak memory of the largest process, MB"
PARALLEL = """
import multiprocessing, sys
from shinka.core import run_shinka_eval
run_shinka_eval(
    sys.argv[1], ".", "run_packing", num_runs=16, run_workers=8,
    get_experiment_kwargs=lambda run: {},
    aggregate_metrics_fn=lambda runs: {
        "combined_score": sum(float(score) for _, _, score in runs) / len(runs),
        "start_method": multiprocessing.get_start_method(),
    },
)
"""


def megabytes(usage):
    """The peak memory, which macOS gives in bytes and Linux in kilobytes."""
    return usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def run(tree, *command):
    """Run Python in an empty directory, with shinka from tree.

    Returns the output, the cost, and the JSON files that it wrote to the directory.
    """
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile("w+") as out:
        env = {**os.environ, "PYTHONPATH": str(tree), "TMPDIR": folder}
        env.pop("PYTHONDONTWRITEBYTECODE", None)  # or every run compiles shinka again
        start = time.perf_counter()
        process = subprocess.Popen(
            [sys.executable, *command], cwd=folder, env=env, stdout=out
        )
        _, status, usage = os.wait4(process.pid, 0)  # includes its child processes
        wall = time.perf_counter() - start
        process.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0)
        output = out.read()
        if process.returncode:
            sys.exit(f"{output}\nExit status {process.returncode}: {command}")
        files = {p.name: json.loads(p.read_text()) for p in Path(folder).glob("*.json")}
    cost = {
        "wall time, s": wall,
        "CPU time of all processes, s": usage.ru_utime + usage.ru_stime,
        MEMORY: megabytes(usage),
    }
    return output, cost, files


def clustering(tree):
    """The numbers of replay9.py for single calls and for a run of 200 generations."""
    output, _, _ = run(tree, REPLAY, "0")  # 0 skips the comparison of the data sets
    values = {}
    for programs, cpu, memory in re.findall(
        r"1\. (\d+) programs: CPU (\S+) s, extra peak memory (\S+) MB", output
    ):
        values[f"one call, {programs} programs: CPU time, s"] = float(cpu)
        values[f"one call, {programs} programs: extra peak memory, MB"] = float(memory)
    for cpu, memory, programs in re.findall(
        r"2\. runner: CPU (\S+) s, peak memory (\S+) MB, (\d+) programs", output
    ):
        values["runner, 200 generations: CPU time, s"] = float(cpu)
        values["runner, 200 generations: peak memory, MB"] = float(memory)
        values["runner, 200 generations: programs clustered"] = programs
    if len(values) != 9:
        sys.exit(f"{output}\nreplay9.py did not print all of its numbers")
    if int(programs) < 200:
        sys.exit(f"{output}\nThe runner did not finish its 200 generations")
    return values


def evaluation(name, tree, *command):
    """The cost and the result of one evaluation of the circle packing example."""
    output, cost, files = run(tree, *command)
    if not files["correct.json"]["correct"]:  # the exit status is 0 all the same
        sys.exit(f"{output}\nThe evaluation failed")
    # On Linux, a process starts with the peak memory of its parent, which is this script.
    own = megabytes(resource.getrusage(resource.RUSAGE_SELF))
    if sys.platform == "linux" and cost[MEMORY] <= own:
        sys.exit(f"The evaluation needs less memory than this script ({own:.0f} MB)")
    metrics = files["metrics.json"]
    values = {**cost, "score": repr(metrics["combined_score"])}
    if "start_method" in metrics:
        values["start method of the workers"] = metrics["start_method"]
    return {f"{name}: {label}": value for label, value in values.items()}


def single_evaluation(tree):
    example = tree / "examples/circle_packing"
    arguments = ["--program_path", example / "initial.py", "--results_dir", "."]
    return evaluation("one evaluation", tree, example / "evaluate.py", *arguments)


def parallel_evaluation(tree):
    program = tree / "examples/circle_packing/initial.py"
    return evaluation("16 runs, 8 workers", tree, "-c", PARALLEL, program)


def compare(trees, pairs, measure):
    """Measure both versions in turn. Returns {label: {version: [value per pair]}}."""
    numbers = {}
    for pair in range(pairs + 1):
        for version in ("main", "PR") if pair % 2 else ("PR", "main"):
            values = measure(trees[version])
            print(f"pair {pair}" if pair else "warm-up", version, values, flush=True)
            if pair == 0:
                continue
            for label, value in values.items():
                numbers.setdefault(label, {"main": [], "PR": []})[version].append(value)
    return numbers


def spread(values):
    """The median and the range, with three significant digits."""
    middle, low, high = (
        f"{value:.0f}" if value >= 100 else f"{value:.3g}"
        for value in (statistics.median(values), min(values), max(values))
    )
    return f"{middle} ({low} to {high})"


def table(numbers):
    lines = ["| | pairs | main | PR | PR / main |", "|---|---|---|---|---|"]
    for label, values in numbers.items():
        main, pr = values["main"], values["PR"]
        if isinstance(main[0], str):  # a result, which has to be the same every time
            cells = [", ".join(sorted(set(side))) for side in (main, pr)]
            cells.append("equal" if len({*main, *pr}) == 1 else "DIFFERENT")
        else:
            ratios = [after / before for before, after in zip(main, pr, strict=True)]
            cells = [spread(main), spread(pr), spread(ratios)]
        lines.append(f"| {label} | {len(main)} | {' | '.join(cells)} |")
    return "\n".join(lines)


def ask(*command):
    return subprocess.check_output(command, text=True).strip()


def source(tree):
    """The commit in tree and the file that Python imports, which has to be in tree."""
    output, _, _ = run(tree, "-c", "import shinka; print(shinka.__file__)")
    module = Path(output.strip())
    if module != tree / "shinka/__init__.py":
        sys.exit(f"Expected shinka from {tree}, but Python loaded {module}")
    return f"{ask('git', '-C', tree, 'rev-parse', 'HEAD')}, imported from `{module}`"


def machine():
    if sys.platform == "darwin":
        cpu = ask("sysctl", "-n", "machdep.cpu.brand_string")
        system = f"macOS {ask('sw_vers', '-productVersion')}"
    else:
        name = re.search(r"model name\s*: (.+)", Path("/proc/cpuinfo").read_text())
        cpu = name[1] if name else "unknown"
        system = platform.freedesktop_os_release()["PRETTY_NAME"]
    memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    return {
        "CPU": cpu,
        "cores": os.cpu_count(),
        "memory": f"{memory:.1f} GB",
        "OS": f"{system} ({platform.machine()})",
        "Python": platform.python_version(),
        "load average at the start": round(os.getloadavg()[0], 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("measurement", choices=BRANCHES)
    parser.add_argument("main", type=Path)
    parser.add_argument("pr", type=Path)
    parser.add_argument("--pairs", type=int, help="number of pairs, for a short trial")
    parser.add_argument("--json", type=Path, default=Path("measure.json"))
    args = parser.parse_args()

    trees = {"main": args.main.resolve(), "PR": args.pr.resolve()}
    result = {
        "branch": BRANCHES[args.measurement],
        "versions": {version: source(tree) for version, tree in trees.items()},
        "machine": machine(),
        "notes": [],
    }
    facts = [*result["versions"].items(), *result["machine"].items()]
    report = f"## {args.measurement}: {result['branch']}\n\n"
    report += "".join(f"- {name}: {value}\n" for name, value in facts)
    print(report, flush=True)

    if args.measurement == "pr9":
        result["numbers"] = compare(trees, args.pairs or 6, clustering)
        output, _, _ = run(trees["PR"], REPLAY, "3")
        labels = re.findall(r"^[34]\. (.+)$", output, re.M)
        if len(labels) != 2:
            sys.exit(f"{output}\nreplay9.py did not compare the labels")
        result["notes"] = [
            "For one call, `replay9.py` rounds CPU time to 0.01 s and memory to 1 MB, so "
            "the ratios of small values are rough.",
            *(f"PR, `replay9.py 3`: {line}" for line in labels),
        ]
    else:
        result["numbers"] = {
            **compare(trees, args.pairs or 20, single_evaluation),
            **compare(trees, args.pairs or 10, parallel_evaluation),
        }

    report += f"""
Median (lowest to highest) after one warm-up round. PR / main is calculated inside each
pair. main runs first in one pair and second in the next.

{table(result["numbers"])}

"""
    report += "".join(f"- {note}\n" for note in result["notes"])
    print(report)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(report)
    args.json.write_text(json.dumps(result, indent=1))
    if "DIFFERENT" in report:
        sys.exit("main and the PR did not give the same results")


if __name__ == "__main__":
    main()
