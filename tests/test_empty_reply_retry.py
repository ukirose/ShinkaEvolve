import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from shinka.core import async_runner
from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.database import Program
from shinka.llm.providers.result import QueryResult

NO_REPLY = None
BLANK_REPLY = ""
UNUSABLE_REPLY = "I cannot improve this program."


class _ScriptedLLM:
    def __init__(self, replies: list[str | None]) -> None:
        self.replies = replies
        self.requests: list[tuple[str, list]] = []

    def get_kwargs(self, model_sample_probs: Any = None) -> dict[str, Any]:
        return {"model_name": "model"}

    async def query(
        self, msg: str, system_msg: str, msg_history: Any = None, **_kwargs: Any
    ) -> QueryResult | None:
        history = list(msg_history or [])
        content = self.replies[len(self.requests)]
        self.requests.append((msg, history))
        if content is NO_REPLY:
            return None
        return QueryResult(
            content=content,
            msg=msg,
            system_msg=system_msg,
            new_msg_history=[*history, msg, content],
            model_name="model",
            kwargs={},
            input_tokens=1,
            output_tokens=1,
        )


async def _reject_patch(**_kwargs: Any) -> tuple:
    return "x = 1", 0, None, "SEARCH text not found", None, None


async def _save_nothing(**_kwargs: Any) -> None:
    return None


def _runner(monkeypatch: pytest.MonkeyPatch, llm: _ScriptedLLM) -> Any:
    monkeypatch.setattr(async_runner, "apply_patch_async", _reject_patch)
    runner: Any = object.__new__(ShinkaEvolveRunner)
    runner.llm = llm
    runner.llm_selection = None
    runner.verbose = False
    runner.total_api_cost = 0.0
    runner.results_dir = "results"
    runner.evo_config = SimpleNamespace(
        max_patch_attempts=len(llm.replies), language="python"
    )
    runner.prompt_sampler = SimpleNamespace(
        task_sys_msg=None,
        sample=lambda **_kwargs: ("system", "request", "diff"),
        sample_fix=lambda **_kwargs: ("system", "request", "full"),
        initial_program_prompt=lambda: ("system", "request"),
    )
    runner._get_current_system_prompt = lambda: (None, None)
    runner._save_patch_attempt_async = _save_nothing
    return runner


PROGRAM = Program(id="parent", code="x = 1", generation=0)
STEPS = {
    "patch": lambda runner: runner._run_patch_async(
        parent_program=PROGRAM, archive_programs=[], top_k_programs=[], generation=1
    ),
    "fix": lambda runner: runner._run_fix_patch_async(
        incorrect_program=PROGRAM, ancestor_inspirations=[], generation=1
    ),
}


@pytest.mark.parametrize("empty_reply", [NO_REPLY, BLANK_REPLY])
@pytest.mark.parametrize("step", ["patch", "fix"])
def test_a_proposal_is_requested_again(
    monkeypatch: pytest.MonkeyPatch, step: str, empty_reply: str | None
) -> None:
    llm = _ScriptedLLM([empty_reply, empty_reply])

    asyncio.run(STEPS[step](_runner(monkeypatch, llm)))

    assert llm.requests == [("request", []), ("request", [])]


@pytest.mark.parametrize("empty_reply", [NO_REPLY, BLANK_REPLY])
def test_an_initial_program_is_requested_again(
    monkeypatch: pytest.MonkeyPatch, empty_reply: str | None
) -> None:
    llm = _ScriptedLLM([empty_reply, empty_reply])

    with pytest.raises(RuntimeError, match="after 2 attempts"):
        asyncio.run(_runner(monkeypatch, llm)._generate_initial_program())

    assert llm.requests == [("request", []), ("request", [])]


@pytest.mark.parametrize("step", ["patch", "fix"])
def test_an_error_report_is_sent_again(
    monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    llm = _ScriptedLLM([UNUSABLE_REPLY, NO_REPLY, UNUSABLE_REPLY])

    asyncio.run(STEPS[step](_runner(monkeypatch, llm)))

    _, report, repeated = llm.requests
    assert "SEARCH text not found" in report[0]
    assert repeated == report
