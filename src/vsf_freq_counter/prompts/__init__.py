"""パッケージに同梱した LLM システムプロンプトを読み込む。"""

from importlib.resources import files

ANNOTATION_SYSTEM_PROMPT = "annotation_system_prompt.md"
ERROR_DETECTION_SYSTEM_PROMPT = "error_detection_system_prompt.md"
ERROR_CORRECTION_SYSTEM_PROMPT = "error_correction_system_prompt.md"


_PROMPT_NAMES = frozenset({ANNOTATION_SYSTEM_PROMPT, ERROR_DETECTION_SYSTEM_PROMPT, ERROR_CORRECTION_SYSTEM_PROMPT})


def load_prompt(name: str) -> str:
    """既知のプロンプト名に対応する UTF-8 テキストを返す。"""
    if name not in _PROMPT_NAMES:
        raise FileNotFoundError(f"Unknown prompt: {name!r}")
    return files("vsf_freq_counter.prompts").joinpath(name).read_text(encoding="utf-8")
