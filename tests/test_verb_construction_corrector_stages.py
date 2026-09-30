"""preprocess_token_table / postprocess_token_table と遅延 parse（requires_indexed_columns=False）のテスト"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from vsf_freq_counter.pipeline import verb_construction_corrector as vcc
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import LLMErrorCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    LLMErrorDetector,
    OllamaLLMErrorDetector,
    PseudoLLMErrorDetector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistOblRuleBasedDetector,
)
from vsf_freq_counter.pipeline.verb_construction_corrector import (
    BasicVerbConstructionCorrector,
    postprocess_token_table,
    preprocess_token_table,
)


class _EagerPseudoDetector(PseudoLLMErrorDetector):
    requires_indexed_columns = True


class _FakeSrlCorrector(LLMErrorCorrector):
    """is_correct==0 の行の indexed_token 末尾要素を落とす（BERT を使わない SRL の代役）。"""

    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_fixed"] = 0
        for idx in df.index[df["is_correct"] == 0]:
            tok = dict(df.at[idx, "indexed_token"])
            if len(tok) > 1:
                tok.pop(max(tok))
                df.at[idx, "indexed_token"] = tok
                df.at[idx, "is_fixed"] = 1
        return df


def _row(construction: str, tokens: list[str], token_ids: list[int], sentence_tokens: list[str]) -> dict:
    return {
        "verb": tokens[0],
        "construction": construction,
        "tokens": str(tokens),
        "token_ids": str(token_ids),
        "sentence": " ".join(sentence_tokens),
        "sentence_tokens": str(sentence_tokens),
        "sentence_token_ids": str(list(range(len(sentence_tokens)))),
        "txt_file": "a.txt",
    }


def _rows() -> list[dict]:
    return [
        _row("v-obj", ["see", "him"], [1, 2], ["I", "see", "him"]),  # 正しい行
        _row("v-obl[in]", ["do", "in"], [1, 3], ["I", "do", "it", "in", "'"]),  # rule error
        _row("v-obj", ["don't", '"'], [1, 2], ["I", "don't", '"', "it"]),  # 引用符・アポストロフィ
        _row("v-obj-obj-obj", ["give", "a", "b", "c"], [1, 2, 3, 4], ["give", "a", "b", "c"]),  # rule error
        _row("v", ["run"], [0], ["run", "it's"]),
    ]


def _legacy_correct(df: pd.DataFrame) -> pd.DataFrame:
    """変更前の correct() と同じ処理（全行を eager に parse する）。"""
    df = vcc._build_indexed_columns(df)
    df = WhitelistOblRuleBasedDetector().detect(df)
    df = PseudoLLMErrorDetector().detect(df)
    df = _FakeSrlCorrector().correct(df)
    df = OvertaggedElementRemover().correct(df)
    df = vcc._restore_columns(df)
    return df[vcc._OUTPUT_COLUMNS]


def _run_stages(df: pd.DataFrame, detector: LLMErrorDetector) -> pd.DataFrame:
    pre = preprocess_token_table(df, WhitelistOblRuleBasedDetector(), detector)
    return postprocess_token_table(pre, _FakeSrlCorrector(), OvertaggedElementRemover())


def test_requires_indexed_columns_flags() -> None:
    assert LLMErrorDetector.requires_indexed_columns is True
    assert OllamaLLMErrorDetector.requires_indexed_columns is True
    assert PseudoLLMErrorDetector.requires_indexed_columns is False


def test_stages_match_legacy_csv_text() -> None:
    df = pd.DataFrame(_rows())
    expected = _legacy_correct(df).to_csv(index=False)
    assert _run_stages(df, PseudoLLMErrorDetector()).to_csv(index=False) == expected
    assert _run_stages(df, _EagerPseudoDetector()).to_csv(index=False) == expected


def test_lazy_path_only_parses_error_rows() -> None:
    df = pd.DataFrame(_rows())
    pre = preprocess_token_table(df, WhitelistOblRuleBasedDetector(), PseudoLLMErrorDetector())
    correct_mask = pre["is_correct"] == 1
    assert correct_mask.any() and (~correct_mask).any()
    assert pre.loc[correct_mask, "indexed_token"].isna().all()
    assert pre.loc[correct_mask, "indexed_sentence_token"].isna().all()
    assert all(isinstance(d, dict) for d in pre.loc[~correct_mask, "indexed_token"])


def test_lazy_path_builds_indexed_only_for_error_rows() -> None:
    df = pd.DataFrame(_rows())
    seen: list[int] = []
    orig = vcc._build_indexed_columns

    def spy(d: pd.DataFrame) -> pd.DataFrame:
        seen.append(len(d))
        return orig(d)

    with patch.object(vcc, "_build_indexed_columns", spy):
        preprocess_token_table(df, WhitelistOblRuleBasedDetector(), PseudoLLMErrorDetector())
    assert seen == [2]


def test_lazy_path_without_errors() -> None:
    df = pd.DataFrame([_rows()[0], _rows()[4]])
    out = _run_stages(df, PseudoLLMErrorDetector())
    assert out.to_csv(index=False) == _legacy_correct(df).to_csv(index=False)


def test_eager_path_parses_all_rows() -> None:
    df = pd.DataFrame(_rows())
    pre = preprocess_token_table(df, WhitelistOblRuleBasedDetector(), _EagerPseudoDetector())
    assert all(isinstance(d, dict) for d in pre["indexed_token"])


def test_missing_columns_raises() -> None:
    import pytest

    with pytest.raises(ValueError, match="missing required columns"):
        preprocess_token_table(
            pd.DataFrame([{"verb": "x"}]), WhitelistOblRuleBasedDetector(), PseudoLLMErrorDetector()
        )


def test_correct_matches_stage_api(tmp_path) -> None:  # type: ignore[no-untyped-def]
    df = pd.DataFrame(_rows())
    src = tmp_path / "in.csv"
    dst = tmp_path / "out.csv"
    df.to_csv(src, index=False)
    corrector = BasicVerbConstructionCorrector(
        rule_based_detector=WhitelistOblRuleBasedDetector(),
        rule_based_corrector=OvertaggedElementRemover(),
        llm_error_detector=PseudoLLMErrorDetector(),
        llm_error_corrector=_FakeSrlCorrector(),
    )
    corrector.correct(src, dst)
    read_back = pd.read_csv(src)
    assert dst.read_text() == _legacy_correct(read_back).to_csv(index=False)
    assert dst.read_text() == corrector.postprocess(corrector.preprocess(read_back)).to_csv(index=False)
