import pytest

from shinka.core import sampler
from shinka.database import Program


def _system_prompt(patch_type: str) -> str:
    program = Program(id="a", code="fn main() {}", correct=True, combined_score=1.0)
    prompt_sampler = sampler.PromptSampler(
        language="rust", patch_types=[patch_type], patch_type_probs=[1.0]
    )
    system_prompt, _, _ = prompt_sampler.sample(
        parent=program, archive_inspirations=[program], top_k_inspirations=[]
    )
    return system_prompt


@pytest.mark.parametrize("variant", sampler.FULL_SYS_FORMATS)
def test_full_rewrite_format_names_the_language(
    monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    monkeypatch.setattr(sampler, "FULL_SYS_FORMATS", [variant])

    assert "<CODE>\n```rust\n" in _system_prompt("full")


def test_crossover_format_names_the_language() -> None:
    assert "<CODE>\n```rust\n" in _system_prompt("cross")
