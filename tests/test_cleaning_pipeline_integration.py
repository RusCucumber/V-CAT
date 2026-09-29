"""compare_cleaning_methods の4手法（pmi/verbnet/srl/llm）を、
`vsf_freq_counter.evaluation.build_pipeline()` が組み立てる実際の
`BasicVerbConstructionCorrector` に通すエンドツーエンド統合テスト。

pmi と verbnet は完全に実物のコンポーネント（PmiOblCorrector /
VerbNetFrameNetOblCorrector）を使い、小規模な CSV を `.correct(input_path,
output_path)` に通して行順・行数・非 obl 要素の不変性、および obl の除去/保持を
検証する。verbnet はコーパス未依存にするため、`tests/test_verbnet_framenet_obl_corrector.py`
と同じ方式で nltk の VerbNet/FrameNet リーダーをモックする。

srl と llm は重いコンポーネント（BERT SRL モデルのロード、Ollama への HTTP 通信）を
モックしたうえで、`OvertaggedElementRemover`（過剰タグ除去）が各手法固有の訂正の
「後段」に適用されることを、コンポーネントの型検査と実際の削減結果の両方で確認する。

これらは `tests/test_cleaning_pipeline_factory.py`（`build_pipeline` の配線の
ユニットテスト）や `tests/test_obl_filter_corrector.py` / `tests/test_pmi_obl_corrector.py`
/ `tests/test_verbnet_framenet_obl_corrector.py`（各 corrector 単体のユニットテスト）を
重複させない。ここでは `.correct()` を実際の CSV 入出力ごと end-to-end に実行する。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import nltk
import nltk.corpus
import pandas as pd
import pytest

from vsf_freq_counter.evaluation.cleaning_pipeline_factory import PipelineOptions, build_pipeline
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    _build_token_char_spans,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
)

_LLM_CORRECTOR_MODULE = "vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector"

_INPUT_COLUMNS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]


# --------------------------------------------------------------------------- #
# 共通フィクスチャヘルパー
# --------------------------------------------------------------------------- #


def _row(
    verb: str,
    construction: str,
    tokens: list[str],
    token_ids: list[int],
    sentence: str,
    sentence_tokens: list[str],
    sentence_token_ids: list[int],
    txt_file: str = "sample.txt",
) -> dict:
    return {
        "verb": verb,
        "construction": construction,
        "tokens": str(tokens),
        "token_ids": str(token_ids),
        "sentence": sentence,
        "sentence_tokens": str(sentence_tokens),
        "sentence_token_ids": str(sentence_token_ids),
        "txt_file": txt_file,
    }


def _write_input_csv(path: Path, rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=_INPUT_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# --------------------------------------------------------------------------- #
# pmi: 実物の PmiOblCorrector を使ったエンドツーエンド
# --------------------------------------------------------------------------- #


def _pmi_rows() -> list[dict]:
    """4行: PMI 未満で除去される obl、閾値と等しく保持される obl、PMI テーブルに無く
    保持される obl、obl を含まない行（不変）。"""
    return [
        _row(
            "rely",
            "v-obl[on]",
            ["rely", "on"],
            [1, 2],
            "They rely on him.",
            ["They", "rely", "on", "him", "."],
            [0, 1, 2, 3, 4],
        ),
        _row(
            "depend",
            "v-obl[on]",
            ["depend", "on"],
            [1, 2],
            "It depends on luck.",
            ["It", "depends", "on", "luck", "."],
            [0, 1, 2, 3, 4],
        ),
        _row(
            "agree",
            "v-obl[with]",
            ["agree", "with"],
            [1, 2],
            "I agree with you.",
            ["I", "agree", "with", "you", "."],
            [0, 1, 2, 3, 4],
        ),
        _row(
            "suppose",
            "v-comp[to-inf]",
            ["supposed", "begin"],
            [2, 4],
            "It was supposed to begin.",
            ["It", "was", "supposed", "to", "begin", "."],
            [0, 1, 2, 3, 4, 5],
        ),
    ]


def _build_pmi_pipeline():
    # rely-on は閾値 3.0 未満(1.0) -> 除去。depend-on は閾値と同値(3.0) -> 保持(strict less-than)。
    # agree-with はテーブルに無い -> 保持。
    pmi_table = {("rely", "on"): 1.0, ("depend", "on"): 3.0}
    return build_pipeline("pmi", PipelineOptions(pmi_table=pmi_table, pmi_threshold=3.0))


class TestPmiPipelineEndToEnd:
    def test_row_order_and_count_preserved(self, tmp_path: Path) -> None:
        input_df = _write_input_csv(tmp_path / "input.csv", _pmi_rows())
        pipeline = _build_pmi_pipeline()

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        assert len(result) == len(input_df)
        assert result["sentence"].tolist() == input_df["sentence"].tolist()
        assert result["verb"].tolist() == input_df["verb"].tolist()
        assert (tmp_path / "output.csv").is_file()

    def test_below_threshold_obl_removed(self, tmp_path: Path) -> None:
        _write_input_csv(tmp_path / "input.csv", _pmi_rows())
        pipeline = _build_pmi_pipeline()

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        row = result[result["verb"] == "rely"].iloc[0]
        assert row["construction"] == "v"
        assert row["tokens"] == ["rely"]
        assert row["token_ids"] == [1]

    def test_at_threshold_obl_kept(self, tmp_path: Path) -> None:
        _write_input_csv(tmp_path / "input.csv", _pmi_rows())
        pipeline = _build_pmi_pipeline()

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        row = result[result["verb"] == "depend"].iloc[0]
        assert row["construction"] == "v-obl[on]"
        assert row["tokens"] == ["depend", "on"]
        assert row["token_ids"] == [1, 2]

    def test_missing_pmi_pair_kept(self, tmp_path: Path) -> None:
        _write_input_csv(tmp_path / "input.csv", _pmi_rows())
        pipeline = _build_pmi_pipeline()

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        row = result[result["verb"] == "agree"].iloc[0]
        assert row["construction"] == "v-obl[with]"
        assert row["tokens"] == ["agree", "with"]

    def test_non_obl_row_unchanged(self, tmp_path: Path) -> None:
        _write_input_csv(tmp_path / "input.csv", _pmi_rows())
        pipeline = _build_pmi_pipeline()

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        row = result[result["verb"] == "suppose"].iloc[0]
        assert row["construction"] == "v-comp[to-inf]"
        assert row["tokens"] == ["supposed", "begin"]
        assert row["token_ids"] == [2, 4]
        assert row["is_correct"] == 1


# --------------------------------------------------------------------------- #
# verbnet: VerbNet/FrameNet をモックしたエンドツーエンド
# （tests/test_verbnet_framenet_obl_corrector.py と同じ方式でコーパスをモックする）
# --------------------------------------------------------------------------- #


class _FakeVerbNetElement:
    def __init__(self, children: dict[str, list["_FakeVerbNetElement"]], attrib: dict[str, str] | None = None) -> None:
        self._children = children
        self.attrib = attrib or {}

    def findall(self, path: str) -> list["_FakeVerbNetElement"]:
        return self._children.get(path, [])


def _make_prep_element(value: str) -> _FakeVerbNetElement:
    return _FakeVerbNetElement(children={}, attrib={"value": value})


def _make_frame(preps: list[str]) -> _FakeVerbNetElement:
    return _FakeVerbNetElement(children={"SYNTAX/PREP": [_make_prep_element(v) for v in preps]})


def _make_vnclass(frames: list[_FakeVerbNetElement]) -> _FakeVerbNetElement:
    return _FakeVerbNetElement(children={"FRAMES/FRAME": frames})


class _FakeVerbNetReader:
    """`classids` / `vnclass` のみを提供する最小限のモック VerbNet リーダー。"""

    def __init__(self, classes_by_lemma: dict[str, list[_FakeVerbNetElement]]) -> None:
        self._classes_by_lemma = classes_by_lemma

    def classids(self, lemma: str) -> list[str]:
        if lemma not in self._classes_by_lemma:
            return []
        return [f"{lemma}-{i}" for i in range(len(self._classes_by_lemma[lemma]))]

    def vnclass(self, cid: str) -> _FakeVerbNetElement:
        lemma, idx_str = cid.rsplit("-", 1)
        return self._classes_by_lemma[lemma][int(idx_str)]


class _FakeFrameNetReader:
    """どの動詞にも LU が無いモック FrameNet リーダー（常に core 判定なし）。"""

    def lus(self, pattern: str) -> list[object]:
        return []


def _verbnet_rows() -> list[dict]:
    """3行: VerbNet で core と判定され保持される obl、VerbNet/FrameNet どちらにも
    根拠が無く除去される obl、obl を含まない行（不変）。"""
    return [
        _row(
            "rely",
            "v-obl[on]",
            ["rely", "on"],
            [1, 2],
            "They rely on him.",
            ["They", "rely", "on", "him", "."],
            [0, 1, 2, 3, 4],
        ),
        _row(
            "talk",
            "v-obl[about]",
            ["talk", "about"],
            [1, 2],
            "They talk about it.",
            ["They", "talk", "about", "it", "."],
            [0, 1, 2, 3, 4],
        ),
        _row(
            "see",
            "v-obj",
            ["see", "it"],
            [1, 2],
            "They see it.",
            ["They", "see", "it", "."],
            [0, 1, 2, 3],
        ),
    ]


def _build_verbnet_pipeline(monkeypatch: pytest.MonkeyPatch):
    vn_reader = _FakeVerbNetReader(classes_by_lemma={"rely": [_make_vnclass([_make_frame(["on"])])]})
    fn_reader = _FakeFrameNetReader()
    monkeypatch.setattr(nltk.data, "find", lambda name: None)
    monkeypatch.setattr(nltk.corpus, "verbnet", vn_reader)
    monkeypatch.setattr(nltk.corpus, "framenet", fn_reader)
    return build_pipeline("verbnet", PipelineOptions())


class TestVerbNetFrameNetPipelineEndToEnd:
    def test_row_order_and_count_preserved(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        input_df = _write_input_csv(tmp_path / "input.csv", _verbnet_rows())
        pipeline = _build_verbnet_pipeline(monkeypatch)

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        assert len(result) == len(input_df)
        assert result["sentence"].tolist() == input_df["sentence"].tolist()
        assert result["verb"].tolist() == input_df["verb"].tolist()

    def test_verbnet_match_kept(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_input_csv(tmp_path / "input.csv", _verbnet_rows())
        pipeline = _build_verbnet_pipeline(monkeypatch)

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        row = result[result["verb"] == "rely"].iloc[0]
        assert row["construction"] == "v-obl[on]"
        assert row["tokens"] == ["rely", "on"]
        assert row["token_ids"] == [1, 2]

    def test_no_match_removed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_input_csv(tmp_path / "input.csv", _verbnet_rows())
        pipeline = _build_verbnet_pipeline(monkeypatch)

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        row = result[result["verb"] == "talk"].iloc[0]
        assert row["construction"] == "v"
        assert row["tokens"] == ["talk"]
        assert row["token_ids"] == [1]

    def test_non_obl_row_unchanged(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_input_csv(tmp_path / "input.csv", _verbnet_rows())
        pipeline = _build_verbnet_pipeline(monkeypatch)

        result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        row = result[result["verb"] == "see"].iloc[0]
        assert row["construction"] == "v-obj"
        assert row["tokens"] == ["see", "it"]
        assert row["token_ids"] == [1, 2]


# --------------------------------------------------------------------------- #
# srl: BertSrlCorrector の重いモデルロードをモックし、OvertaggedElementRemover が
# 後段に適用されることを実際の削減結果で確認する。
# --------------------------------------------------------------------------- #


def _three_obl_row() -> list[dict]:
    """obl を3つ持つ行。SRL/LLM 側の訂正がすべて保持と判定しても、
    後段の OvertaggedElementRemover により2つに削減されるはず。"""
    return [
        _row(
            "put",
            "v-obl[in]-obl[on]-obl[at]",
            ["put", "in", "on", "at"],
            [1, 2, 3, 4],
            "She put in on at.",
            ["She", "put", "in", "on", "at"],
            [0, 1, 2, 3, 4],
        )
    ]


class TestSrlPipelineOvertaggedAppliedLast:
    def test_overtagged_remover_reduces_after_srl_keeps_all(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_input_csv(tmp_path / "input.csv", _three_obl_row())

        # SRL がすべてのトークンを core 引数（ARGn）と判定するモック応答を、実際のトークン
        # 文字スパン計算関数 `_build_token_char_spans` を使って組み立てる（オフセットの手計算
        # による誤りを避けるため）。
        indexed_sentence_token = {0: "She", 1: "put", 2: "in", 3: "on", 4: "at"}
        spans = {idx: (start, end) for idx, start, end in _build_token_char_spans(indexed_sentence_token, verb_idx=1)}
        entities = [
            {"entity_group": "ARG0", "word": "put", "start": spans[1][0], "end": spans[1][1]},
            {"entity_group": "ARG1", "word": "in", "start": spans[2][0], "end": spans[2][1]},
            {"entity_group": "ARG2", "word": "on", "start": spans[3][0], "end": spans[3][1]},
            {"entity_group": "ARG3", "word": "at", "start": spans[4][0], "end": spans[4][1]},
        ]
        pipe = MagicMock(return_value=[entities])

        with patch(f"{_LLM_CORRECTOR_MODULE}._build_pipeline", return_value=pipe):
            pipeline = build_pipeline("srl", PipelineOptions(srl_config=BertSrlConfig(model="fake-model", device=-1)))
            result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)
        row = result.iloc[0]
        # SRL 単独ではすべて core 引数として保持されるため変化しないはずだが、それでも
        # 最終的に obl が2つに削減されているのは OvertaggedElementRemover が SRL の後段で
        # 適用されているため。
        assert row["construction"] == "v-obl[in]-obl[on]"
        assert row["tokens"] == ["put", "in", "on"]
        assert row["token_ids"] == [1, 2, 3]


# --------------------------------------------------------------------------- #
# llm: Ollama への HTTP 通信をモックし、OvertaggedElementRemover が後段に
# 適用されることを実際の削減結果で確認する。
# --------------------------------------------------------------------------- #


class TestLlmPipelineOvertaggedAppliedLast:
    def test_overtagged_remover_reduces_after_llm_keeps_all(self, tmp_path: Path) -> None:
        _write_input_csv(tmp_path / "input.csv", _three_obl_row())

        # Ollama 訂正の応答は construction / indexed_token を変更せずそのまま返す
        # （= LLM 単独では何も削減しない）。
        correction_csv = (
            "row_id,construction,indexed_token\n"
            "0,v-obl[in]-obl[on]-obl[at],\"{1: 'put', 2: 'in', 3: 'on', 4: 'at'}\"\n"
        )
        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.json.return_value = {"message": {"content": correction_csv}}

        with patch("httpx.post", return_value=fake_response) as mock_post:
            pipeline = build_pipeline("llm", PipelineOptions())
            result = pipeline.correct(tmp_path / "input.csv", tmp_path / "output.csv")

        # obl を含む行は WhitelistOblRuleBasedDetector によりルールエラーと判定されるため、
        # Ollama 検出（is_correct 判定）は呼ばれず、Ollama 訂正のみ1回呼ばれる。
        assert mock_post.call_count == 1
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)
        row = result.iloc[0]
        assert row["construction"] == "v-obl[in]-obl[on]"
        assert row["tokens"] == ["put", "in", "on"]
        assert row["token_ids"] == [1, 2, 3]


# --------------------------------------------------------------------------- #
# 4手法すべてでコンポーネント順序（過剰タグ除去が最後段）を型で確認する
# --------------------------------------------------------------------------- #


class TestComponentOrderAcrossAllMethods:
    def test_pmi_overtagged_element_remover_is_last_stage(self) -> None:
        pipeline = build_pipeline("pmi", PipelineOptions(pmi_table={("go", "to"): 1.0}, pmi_threshold=0.5))
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)

    def test_verbnet_overtagged_element_remover_is_last_stage(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(nltk.data, "find", lambda name: None)
        monkeypatch.setattr(nltk.corpus, "verbnet", _FakeVerbNetReader(classes_by_lemma={}))
        monkeypatch.setattr(nltk.corpus, "framenet", _FakeFrameNetReader())
        pipeline = build_pipeline("verbnet", PipelineOptions())
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)

    def test_srl_overtagged_element_remover_is_last_stage(self) -> None:
        with patch(f"{_LLM_CORRECTOR_MODULE}._build_pipeline", return_value=MagicMock()):
            pipeline = build_pipeline("srl", PipelineOptions())
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)

    def test_llm_overtagged_element_remover_is_last_stage(self) -> None:
        pipeline = build_pipeline("llm", PipelineOptions())
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)
