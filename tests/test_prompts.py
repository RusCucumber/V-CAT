from pathlib import Path

import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    OllamaCorrectionConfig,
    OllamaLLMErrorCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    OllamaDetectionConfig,
    OllamaLLMErrorDetector,
)
from vsf_freq_counter.prompts import (
    ANNOTATION_SYSTEM_PROMPT,
    ERROR_CORRECTION_SYSTEM_PROMPT,
    ERROR_DETECTION_SYSTEM_PROMPT,
    load_prompt,
)


@pytest.mark.parametrize(
    "name", [ANNOTATION_SYSTEM_PROMPT, ERROR_DETECTION_SYSTEM_PROMPT, ERROR_CORRECTION_SYSTEM_PROMPT]
)
def test_load_prompt(name: str) -> None:
    assert load_prompt(name).strip()


@pytest.mark.parametrize("name", ["unknown.md", "__init__.py", "../__init__.py", ""])
def test_load_prompt_unknown_name(name: str) -> None:
    with pytest.raises(FileNotFoundError, match="Unknown prompt"):
        load_prompt(name)


def test_default_detector_prompt_outside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    detector = OllamaLLMErrorDetector(OllamaDetectionConfig())
    assert detector._system_prompt == load_prompt(ERROR_DETECTION_SYSTEM_PROMPT)


def test_default_corrector_prompt_outside_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    corrector = OllamaLLMErrorCorrector(OllamaCorrectionConfig())
    assert corrector._system_prompt == load_prompt(ERROR_CORRECTION_SYSTEM_PROMPT)
