"""Start evaluations through Shinka's own launchers and show what is stored.

    python try_exit_status/run.py --base DIR --head DIR --group local --out DIR

Every case runs on both trees. Launching, polling, the time limit, the stored
row and the repair prompt are the code of the tree. Only the setting up of the
runner object comes from its tests (tests/eval_integrity_utils.py). The
expectations stand in the tables below. Exit status 1: a case differs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import venv
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
SENTENCE = "the evaluation job exited with status"
CONDA_ENV = "shinka-try"
GIVE_UP_SECONDS = 300

NO_CORRECT = r"Correctness file not found at \S+/correct\.json"
NO_METRICS = r"Metrics file not found at \S+/metrics\.json"
BROKEN = r"Could not decode JSON from \S+/correct\.json \(JSONDecodeError: [^\n]*\)"


@dataclass(frozen=True)
class Case:
    """One evaluation and what has to come out of it."""

    name: str
    mode: str = "fine"
    # What the job really ends with. None: the launcher does not know it.
    status: Optional[int] = 0
    # The error that is stored, as a regex. None: the row holds no error.
    problem: Optional[str] = None
    # Whether #296 adds its sentence to that error.
    sentence: bool = True
    # The limit that the runner enforced, as a regex, when Shinka stopped the job.
    stopped_at: Optional[str] = None
    correct: bool = False
    # The last thing that the evaluator did. None: it never started.
    witness: Optional[str] = None
    # Has to be in the repair prompt, so that the model can see the reason.
    cause: Optional[str] = None
    # Nothing is evaluated and no row is stored: the launcher raises this.
    refused: Optional[str] = None
    config: dict[str, Any] = field(default_factory=dict)
    # Changes something after the launcher was set up and before the job starts.
    before_submit: Optional[Callable[["Setup"], None]] = None
    # A first evaluation, from which the runner learns its own hang limit.
    after_a_fine_one: bool = False
    evaluator: str = "evaluator.py"


@dataclass
class Setup:
    """Files and settings of one case."""

    task: Path
    config: dict[str, Any]


def ends(status: int, killed: int) -> list[Case]:
    """The ways in which an evaluator that started can end."""
    missing = r"can't open file '[^']*evaluate\.py'"
    return [
        Case("fine", "fine", 0, correct=True, witness="leaving with 0, both files"),
        Case(
            "kills itself with 9",
            "kill-9",
            killed,
            NO_CORRECT,
            witness="sending signal 9 to itself",
        ),
        Case("ends with 3", "exit-3", 3, NO_CORRECT, witness="leaving with 3"),
        Case(
            "raises an exception",
            "raise",
            1,
            NO_CORRECT,
            witness="raising",
            cause="RuntimeError: the evaluator raises",
        ),
        Case(
            "ends with 0, writes nothing",
            "nothing",
            0,
            NO_CORRECT,
            witness="leaving with 0, no files",
        ),
        Case(
            "writes only metrics.json",
            "only-metrics",
            0,
            NO_CORRECT,
            witness="leaving with 0, metrics.json only",
        ),
        Case(
            "writes only correct.json",
            "only-correct",
            0,
            NO_METRICS,
            witness="leaving with 0, correct.json only",
        ),
        Case(
            "writes broken JSON",
            "broken-json",
            0,
            BROKEN,
            witness="leaving with 0, correct.json is broken",
        ),
        # Both files can be read, so #296 adds nothing.
        Case(
            "correct, then ends with 3",
            "fine-then-exit-3",
            3,
            "Evaluator exited with status 3 after reporting a correct program",
            sentence=False,
            witness="leaving with 3, both files",
        ),
        Case(
            "not correct, ends with 1",
            "incorrect-then-exit-1",
            1,
            witness="leaving with 1, both files, not correct",
        ),
        Case(
            "evaluator file missing",
            "fine",
            2,
            NO_CORRECT,
            cause=missing,
            before_submit=lambda setup: (setup.task / "evaluate.py").unlink(),
        ),
    ]


def time_limit(seconds: int, status: int) -> list[Case]:
    """Shinka itself stops the job."""
    config = {"time": f"00:00:{seconds:02d}"}
    return [
        Case(
            "Shinka stops it at the time limit",
            "sleep",
            status,
            NO_CORRECT,
            stopped_at=str(seconds),
            witness="sleeping",
            config=config,
        ),
        Case(
            "correct, then Shinka stops it",
            "fine-then-sleep",
            status,
            f"Evaluator exited with status {status} after reporting a correct program",
            sentence=False,
            stopped_at=str(seconds),
            witness="sleeping",
            config=config,
        ),
    ]


def plain_cases() -> list[Case]:
    return [
        *ends(1, killed=-9),
        *time_limit(3, status=-9),
        Case(
            "Shinka stops it, no time limit set",
            "sleep",
            -9,
            NO_CORRECT,
            stopped_at=r"6\d(\.\d+)?",
            witness="sleeping",
            after_a_fine_one=True,
        ),
        # The usual evaluator, shinka.core.run_shinka_eval, reports the error itself.
        Case(
            "run_shinka_eval, program raises",
            "",
            0,
            evaluator="wrapped_evaluator.py",
            witness="run_shinka_eval returned",
            cause="the program raises",
        ),
        Case(
            "python_executable missing",
            refused=r"FileNotFoundError.*no-such-python",
            config={"python_executable": "/no-such-python"},
        ),
    ]


def activate_cases(work: Path) -> list[Case]:
    good = work / "venv"
    if not good.exists():
        venv.create(good, symlinks=True, with_pip=False)
    returns, command = work / "returns_4.sh", work / "bad_command.sh"
    returns.write_text("echo 'no GPU here' >&2\nreturn 4\n")
    command.write_text("no_such_command load cuda\n")
    on = {"activate_script": str(good / "bin" / "activate")}
    return [
        *(
            replace(case, config={**on, **case.config})
            for case in [*ends(1, killed=-9), *time_limit(4, status=-9)]
        ),
        Case(
            "activate_script missing",
            status=1,
            problem=NO_CORRECT,
            cause=r"missing\.sh: No such file or directory",
            config={"activate_script": str(work / "missing.sh")},
        ),
        Case(
            "activate_script returns 4",
            status=4,
            problem=NO_CORRECT,
            cause="no GPU here",
            config={"activate_script": str(returns)},
        ),
        Case(
            "activate_script runs an unknown command",
            status=127,
            problem=NO_CORRECT,
            cause="no_such_command: command not found",
            config={"activate_script": str(command)},
        ),
    ]


def conda_cases() -> list[Case]:
    # `conda run` starts bash, which reports a killed child as 128 + signal.
    return [
        *(
            replace(case, config={"conda_env": CONDA_ENV, **case.config})
            for case in [*ends(1, killed=137), *time_limit(15, status=-9)]
        ),
        Case(
            "conda environment missing",
            status=1,
            problem=NO_CORRECT,
            cause="EnvironmentLocationNotFound",
            config={"conda_env": "shinka-no-such-env"},
        ),
    ]


def container_cases(runtime: str) -> list[Case]:
    image = os.environ["SHINKA_CONTAINER_LIVE_IMAGE"]
    removed = "localhost/shinka-try-removed:latest"
    no_python = "localhost/shinka-try-no-python:latest"
    derive_image(runtime, image, removed, "true")
    derive_image(runtime, image, no_python, "rm -f /usr/local/bin/python*")

    def remove_image(_: Setup) -> None:
        subprocess.run([runtime, "rmi", "-f", removed], check=True, capture_output=True)

    memory = r"holding [4-9]\d MB"
    limit = {"time": "00:01:00"}
    return [
        *(
            replace(case, config={"runtime": runtime, "image": image, **case.config})
            for case in [
                *ends(1, killed=137),
                # `docker run` itself is killed, and with it the container.
                *time_limit(10, status=-9),
                # With `time` Shinka's own process is the first one, without it an init.
                Case(
                    "kills itself with 9, time set",
                    "kill-9",
                    137,
                    NO_CORRECT,
                    witness="sending signal 9 to itself",
                    config=limit,
                ),
                Case(
                    "killed at the memory limit",
                    "memory",
                    137,
                    NO_CORRECT,
                    witness=memory,
                    config={"memory_mb": 96},
                ),
                Case(
                    "killed at the memory limit, time set",
                    "memory",
                    137,
                    NO_CORRECT,
                    witness=memory,
                    config={"memory_mb": 96, **limit},
                ),
                Case(
                    "image removed after the start",
                    status=125,
                    problem=NO_CORRECT,
                    cause=r"(?i)no such image|image not known|unable to find image",
                    config={"image": removed},
                    before_submit=remove_image,
                ),
                Case(
                    "image missing",
                    refused="RuntimeError.*is not available",
                    config={"image": "localhost/shinka-no-such-image:never"},
                ),
                Case(
                    "image without python as entry point",
                    refused="RuntimeError.*did not run",
                    config={"image": no_python},
                ),
            ]
        ),
    ]


def slurm_cases(work: Path) -> list[Case]:
    """Shinka keeps only the number of a Slurm job, so it never knows the status."""
    base = {"gpus": 0, "mem": None, "time": "00:05:00"}
    cases = [
        *ends(1, killed=137),
        Case(
            "Slurm stops it at the time limit",
            "sleep",
            None,
            NO_CORRECT,
            witness="sleeping",
            cause="DUE TO TIME LIMIT",
            config={"time": "00:01:00"},
        ),
        # The batch script goes on after a failed activation.
        Case(
            "activate_script missing",
            "nothing",
            problem=NO_CORRECT,
            witness="leaving with 0, no files",
            cause=r"missing\.sh: No such file or directory",
            config={"activate_script": str(work / "missing.sh")},
        ),
        Case(
            "conda environment missing",
            "nothing",
            problem=NO_CORRECT,
            witness="leaving with 0, no files",
            cause="EnvironmentNameNotFound",
            config={"conda_env": "shinka-no-such-env"},
        ),
        Case(
            "partition missing",
            refused="CalledProcessError.*sbatch",
            config={"partition": "no-such-partition"},
        ),
    ]
    unknown = "Evaluator exited with status 3"
    return [
        replace(
            case,
            status=None,
            sentence=False,
            # Without a status a correct result counts, as on main.
            correct=case.correct or unknown in (case.problem or ""),
            problem=None if unknown in (case.problem or "") else case.problem,
            config={**base, **case.config},
        )
        for case in cases
    ]


GROUPS = {
    "local": ["plain", "activate_script"],
    "conda": ["plain", "activate_script", "conda_env"],
    "docker": ["docker"],
    "podman": ["podman"],
    "slurm": ["slurm"],
}


def cases_of(launcher: str, work: Path) -> list[Case]:
    if launcher == "plain":
        return plain_cases()
    if launcher == "activate_script":
        return activate_cases(work)
    if launcher == "conda_env":
        return conda_cases()
    if launcher == "slurm":
        return slurm_cases(work)
    return container_cases(launcher)


def derive_image(runtime: str, image: str, tag: str, command: str) -> None:
    """An image with an id of its own, made without a registry."""
    name = f"shinka-try-{os.getpid()}"
    run = [runtime, "run", "--name", name, "--user=0", "--entrypoint=sh", image]
    subprocess.run([*run, "-c", command], check=True, capture_output=True)
    subprocess.run([runtime, "commit", name, tag], check=True, capture_output=True)
    subprocess.run([runtime, "rm", name], check=True, capture_output=True)


def outside_view(launcher: str, handle: Any, scheduler: Any, since: float) -> str:
    """What the runtime or the cluster says about the job, for the reader only."""
    try:
        if launcher == "slurm":
            text = subprocess.run(
                ["scontrol", "--oneliner", "show", "job", str(handle)],
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
            return " ".join(re.findall(r"\b(?:JobState|Reason|ExitCode)=\S+", text))
        if launcher not in ("docker", "podman"):
            return ""
        time.sleep(1)  # --until takes whole seconds, and the end was just now
        stream = ["--stream=false"] if launcher == "podman" else []
        events = subprocess.run(
            [
                launcher,
                "events",
                *stream,
                f"--since={int(since)}",
                f"--until={int(time.time())}",
                "--filter",
                f"label=shinka.run={scheduler.run_id}",
                "--format={{json .}}",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        seen = []
        for line in events.stdout.splitlines():
            event = json.loads(line)
            action = str(event.get("Action") or event.get("Status") or "")
            if action not in ("oom", "die", "died", "kill"):
                continue
            attributes = (event.get("Actor") or {}).get("Attributes") or event
            code = attributes.get("exitCode", attributes.get("ContainerExitCode"))
            seen.append(action if code is None else f"{action} {code}")
        return f"{launcher} events: " + (
            ", ".join(seen) or events.stderr.strip() or "none"
        )
    except Exception as error:  # only an extra for the reader
        return f"{type(error).__name__}: {error}"


async def evaluate(tree: Path, launcher: str, case: Case, work: Path) -> dict[str, Any]:
    """Run one case as the runner does and return what a user would find."""
    from eval_integrity_utils import children, make_job, make_runner, open_database
    from shinka.core.sampler import PromptSampler
    from shinka.launch import (
        JobScheduler,
        LocalContainerJobConfig,
        LocalJobConfig,
        SlurmCondaJobConfig,
    )

    task = work / "task"
    task.mkdir()
    shutil.copyfile(HERE / case.evaluator, task / "evaluate.py")
    program = work / "gen_1" / "main.py"
    program.parent.mkdir()
    program.write_text(
        "def run_experiment(seed):\n    raise ValueError('the program raises')\n"
    )
    results_dir = program.parent / "results"
    results_dir.mkdir()
    setup = Setup(
        task,
        {
            "eval_program_path": str(task / "evaluate.py"),
            "extra_cmd_args": {"mode": case.mode},
            **case.config,
        },
    )
    job_type, config_type = {
        "docker": ("local_container", LocalContainerJobConfig),
        "podman": ("local_container", LocalContainerJobConfig),
        "slurm": ("slurm_conda", SlurmCondaJobConfig),
    }.get(launcher, ("local", LocalJobConfig))
    row: dict[str, Any] = {"launcher": launcher, "case": case.name}
    since = time.time()
    scheduler = None
    try:
        config = config_type(**setup.config)
        scheduler = JobScheduler(job_type, config)
        if case.after_a_fine_one:
            config.extra_cmd_args = {"mode": "fine"}
            scheduler.run(str(program), str(work / "first"))
            config.extra_cmd_args = {"mode": case.mode}
        if case.before_submit is not None:
            case.before_submit(setup)
        handle = await scheduler.submit_async_nonblocking(
            str(program), str(results_dir)
        )
    except Exception as error:
        if scheduler is not None:
            scheduler.shutdown()
        # Only where a refusal is expected may it hide the traceback.
        if case.refused is None:
            traceback.print_exc()
        return {**row, "refused": f"{type(error).__name__}: {error}"}

    try:
        async with open_database(work) as (sync_db, async_db):
            runner = make_runner(async_db, scheduler)
            runner.job_config = config
            now = time.time()
            job = make_job(
                job_id=handle,
                exec_fname=str(program),
                results_dir=str(results_dir),
                start_time=now,
                evaluation_submitted_at=now,
                evaluation_started_at=now,
            )
            while True:  # the two ways in which _job_monitor_task ends a job
                (running,) = await scheduler.batch_check_status_async([job])
                if isinstance(running, BaseException):
                    raise running
                if not running:
                    break
                if runner._is_job_hung(job):
                    if not await scheduler.cancel_job_async(handle):
                        raise RuntimeError("could not cancel the job")
                    break
                if time.time() - now > GIVE_UP_SECONDS:
                    await scheduler.cancel_job_async(handle)
                    raise RuntimeError(f"still running after {GIVE_UP_SECONDS} s")
                await asyncio.sleep(0.1)
            seconds = time.time() - now
            if not await runner._process_single_job_safely(job):
                raise RuntimeError("the runner did not store the job")
            (child,) = children(sync_db)

        prompts = {
            f"use_text_feedback={use}": PromptSampler(use_text_feedback=use).sample_fix(
                child
            )[1]
            for use in (False, True)
        }
        prompt = prompts["use_text_feedback=False"]
        shown = [
            line for line in prompt.splitlines() if "Program evaluation failed" in line
        ]
        witness = results_dir / "witness.txt"
        metadata = child.metadata
        rejected = metadata.get("rejected_evaluation")
        return {
            **row,
            "seconds": round(seconds, 1),
            "witness": witness.read_text().splitlines() if witness.exists() else [],
            "outside": outside_view(launcher, handle, scheduler, since),
            "returncode": getattr(handle, "returncode", None),
            "correct": bool(child.correct),
            "rejected": rejected is not None,
            "exit_status": (rejected or {}).get("exit_status"),
            "stored": child.text_feedback
            if metadata.get("evaluation_failed")
            else None,
            "text_feedback": child.text_feedback,
            "prompt_lines": shown,
            "prompts": prompts,
        }
    finally:
        scheduler.shutdown()


def expected_error(case: Case, with_sentence: bool) -> Optional[str]:
    if case.problem is None:
        return None
    text = "Program evaluation failed: " + case.problem
    if with_sentence and case.sentence:
        text += f"; {SENTENCE} {case.status}"
    if case.stopped_at is not None:
        text += (
            r" \(the runner stopped the evaluator after \d+s; "
            rf"its runtime limit is {case.stopped_at}s\)"
        )
    return text


def differences(case: Case, row: dict[str, Any], with_sentence: bool) -> list[str]:
    """What is not as the tables say. Read before the results, not after."""
    if "crashed" in row:
        return [f"the case could not be run: {row['crashed']}"]
    if case.refused is not None or "refused" in row:
        if case.refused and re.search(case.refused, row.get("refused", ""), re.S):
            return []
        return [f"refused: expected {case.refused!r}, got {row.get('refused')!r}"]
    found = []

    def check(what: str, expected: Any, actual: Any) -> None:
        if expected != actual:
            found.append(f"{what}: expected {expected!r}, got {actual!r}")

    check("correct", case.correct, row["correct"])
    check("status of the launched process", case.status, row["returncode"])
    check("a rejected_evaluation is stored", case.problem is not None, row["rejected"])
    if row["rejected"]:
        check("exit_status in it", case.status, row["exit_status"])
    last = row["witness"][-1] if row["witness"] else None
    if (last is None) != (case.witness is None) or (
        last is not None and not re.fullmatch(case.witness or "", last)
    ):
        found.append(
            f"last act of the evaluator: expected {case.witness!r}, got {last!r}"
        )
    wanted = expected_error(case, with_sentence)
    if (wanted is None) != (row["stored"] is None) or (
        wanted is not None and not re.match(wanted + r"(\n\n|\Z)", row["stored"])
    ):
        found.append(f"stored message: expected {wanted!r}, got {row['stored']!r}")
    # The model reads the same words: once from stderr, once more as feedback.
    for prompt_name, times in (
        ("use_text_feedback=False", 1),
        ("use_text_feedback=True", 2),
    ):
        prompt = row["prompts"][prompt_name]
        wanted_times = times if with_sentence and case.sentence and case.problem else 0
        check(
            f"sentence in the prompt, {prompt_name}",
            wanted_times,
            prompt.count(SENTENCE),
        )
    if case.cause and not re.search(
        case.cause, row["prompts"]["use_text_feedback=False"]
    ):
        found.append(f"the prompt does not name the cause {case.cause!r}")
    if "conda_env" in case.config and row["launcher"] == "conda_env" and row["witness"]:
        if CONDA_ENV not in row["witness"][0]:
            found.append(f"ran outside the environment: {row['witness'][0]}")
    return found


def run_tree(tree: Path, group: str, label: str, out: Path, only: str) -> None:
    """Run in a process of its own, because it imports the tree's shinka."""
    sys.path[:0] = [str(tree), str(tree / "tests")]
    os.environ["PYTHONPATH"] = str(tree)
    import shinka

    if tree not in Path(shinka.__file__).resolve().parents:
        raise SystemExit(f"{shinka.__file__} is not in {tree}")
    logging.basicConfig(filename=out / f"{label}.log", level=logging.INFO, force=True)
    rows = []
    # Real path: macOS hands out /var/..., which is a link.
    with tempfile.TemporaryDirectory(prefix="try-") as made:
        root = Path(made).resolve()
        for launcher in GROUPS[group]:
            for number, case in enumerate(cases_of(launcher, root)):
                if only not in f"{launcher}: {case.name}":
                    continue
                work = root / f"{launcher}-{number}"
                work.mkdir()
                try:
                    row = asyncio.run(evaluate(tree, launcher, case, work))
                except Exception as error:
                    traceback.print_exc()
                    row = {
                        "launcher": launcher,
                        "case": case.name,
                        "crashed": f"{type(error).__name__}: {error}",
                    }
                row["differences"] = differences(case, row, label == "head")
                row["never_started"] = case.witness is None and case.refused is None
                rows.append(json.loads(json.dumps(row).replace(str(work), "DIR")))
                print(
                    f"{label}  {launcher}: {case.name}"
                    f"{'  DIFFERS' if row['differences'] else ''}",
                    flush=True,
                )
    (out / f"{label}.json").write_text(json.dumps(rows, indent=1))


def happened(row: dict[str, Any]) -> str:
    if "crashed" in row:
        return "could not be run"
    if "refused" in row:
        return "nothing was started, no row is stored"
    text = " > ".join(row["witness"][-2:]) or "the evaluator never started"
    return text + (f"  [{row['outside']}]" if row["outside"] else "")


def stored_end(row: dict[str, Any]) -> str:
    if "crashed" in row:
        return row["crashed"]
    if "refused" in row:
        return " ".join(row["refused"].split())[:200]
    if row["stored"] is None:
        return "no error stored" + (", correct" if row["correct"] else ", not correct")
    return "..." + row["stored"].split("\n\n")[0][-110:]


def print_report(base: list[dict[str, Any]], head: list[dict[str, Any]]) -> int:
    for old, new in zip(base, head, strict=True):
        print(f"\n{new['launcher']} | {new['case']}")
        print(f"  really happened      {happened(new)}")
        print(
            f"  rejected_evaluation  base {old.get('exit_status')}, head {new.get('exit_status')}"
            + ("" if new.get("rejected") else "  (none stored)")
        )
        print(f"  stored, base         {stored_end(old)}")
        print(f"  stored, head         {stored_end(new)}")
        for line in new.get("prompt_lines", []):
            print(f"  prompt, head         {line}")
        if new.get("never_started") and "prompts" in new:
            prompt = new["prompts"]["use_text_feedback=False"]
            errors = prompt.partition("### Standard Error (stderr):")[2].split("```")[
                1:2
            ]
            for line in "".join(errors).strip().splitlines()[-6:-1]:
                print(f"    before it          {line}")
    differing = [
        (label, row)
        for label, rows in (("base", base), ("head", head))
        for row in rows
        if row["differences"]
    ]
    print(f"\n{len(head)} cases on each tree, {len(differing)} not as expected")
    for label, row in differing:
        print(f"  {label}  {row['launcher']} | {row['case']}")
        for line in row["differences"]:
            print(f"      {line}")
    return 1 if differing or not head else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="", help="part of 'launcher: case'")
    parser.add_argument("--tree", choices=("base", "head"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.tree:
        tree = getattr(args, args.tree).resolve()
        run_tree(tree, args.group, args.tree, args.out, args.only)
        return 0
    rows = {}
    for label in ("base", "head"):
        subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--tree", label], check=True
        )
        rows[label] = json.loads((args.out / f"{label}.json").read_text())
    return print_report(rows["base"], rows["head"])


if __name__ == "__main__":
    raise SystemExit(main())
