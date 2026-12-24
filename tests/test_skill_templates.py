import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = """
import argparse, json, pathlib
parser = argparse.ArgumentParser()
parser.add_argument("--program_path")
parser.add_argument("--results_dir")
results = pathlib.Path(parser.parse_args().results_dir)
(results / "metrics.json").write_text(json.dumps({"combined_score": 3.0}))
(results / "correct.json").write_text(json.dumps({"correct": True}))
"""

INITIAL_PROGRAM_ONLY = {
    "num_generations": 1,
    "results_dir": "results",
    "llm_models": ["local/unused@http://localhost:1/v1"],
    "meta_llm_models": None,
    "novelty_llm_models": None,
    "embedding_model": None,
}


@pytest.mark.parametrize("skill", ["shinka-setup", "shinka-convert"])
def test_run_evo_template_evaluates_the_initial_program(
    tmp_path: Path, skill: str
) -> None:
    scripts = ROOT / "skills" / skill / "scripts"
    shutil.copy(scripts / "run_evo.py", tmp_path)
    (tmp_path / "evaluate.py").write_text(EVALUATOR, encoding="utf-8")
    (tmp_path / "initial.py").write_text(
        "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n", encoding="utf-8"
    )
    config = yaml.safe_load((scripts / "shinka.yaml").read_text(encoding="utf-8"))
    config["evo_config"] |= INITIAL_PROGRAM_ONLY
    (tmp_path / "shinka.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    run = subprocess.run(
        [sys.executable, "run_evo.py"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "SHINKA_PRICING_MODE": "offline",
            "SHINKA_CACHE_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert run.returncode == 0, run.stderr[-2000:]
    with sqlite3.connect(tmp_path / "results" / "programs.sqlite") as db:
        scores = db.execute("SELECT DISTINCT combined_score FROM programs")
        assert scores.fetchall() == [(3.0,)]
