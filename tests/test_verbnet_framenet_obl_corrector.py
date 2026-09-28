"""VerbNetFrameNetOblCorrector のユニットテスト"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.obl_filter_corrector import (
    OblFilterCorrector,
    VerbNetFrameNetOblCorrector,
)

# ---------------------------------------------------------------------------
# テスト用ヘルパー: VerbNet / FrameNet コーパスリーダーのモック
# ---------------------------------------------------------------------------


class FakeVerbNetElement:
    """`ElementTree` の `findall` / `attrib` を模した最小限のフェイク。"""

    def __init__(self, children: dict[str, list["FakeVerbNetElement"]], attrib: dict[str, str] | None = None) -> None:
        self._children = children
        self.attrib = attrib or {}

    def findall(self, path: str) -> list["FakeVerbNetElement"]:
        return self._children.get(path, [])


def _make_prep_element(value: str) -> FakeVerbNetElement:
    return FakeVerbNetElement(children={}, attrib={"value": value})


def _make_frame(preps: list[str]) -> FakeVerbNetElement:
    prep_elements = [_make_prep_element(v) for v in preps]
    return FakeVerbNetElement(children={"SYNTAX/PREP": prep_elements})


def _make_vnclass(frames: list[FakeVerbNetElement]) -> FakeVerbNetElement:
    return FakeVerbNetElement(children={"FRAMES/FRAME": frames})


class FakeVerbNetReader:
    """`classids` / `vnclass` を提供するモック VerbNet リーダー。

    call_log は (verb,) の呼び出し回数計測に使う。
    """

    def __init__(self, classes_by_lemma: dict[str, list[FakeVerbNetElement]]) -> None:
        self._classes_by_lemma = classes_by_lemma
        self.classids_calls: list[str] = []
        self.vnclass_calls: list[str] = []

    def classids(self, lemma: str) -> list[str]:
        self.classids_calls.append(lemma)
        if lemma not in self._classes_by_lemma:
            return []
        return [f"{lemma}-{i}" for i in range(len(self._classes_by_lemma[lemma]))]

    def vnclass(self, cid: str) -> FakeVerbNetElement:
        self.vnclass_calls.append(cid)
        lemma, idx_str = cid.rsplit("-", 1)
        return self._classes_by_lemma[lemma][int(idx_str)]


class FakeFrame:
    def __init__(self, fe: dict[str, str]) -> None:
        # fe: {label: coreType}
        self.FE = {label: SimpleNamespace(coreType=core_type) for label, core_type in fe.items()}


class FakeFrameNetReader:
    """`lus` / `frame` を提供するモック FrameNet リーダー。"""

    def __init__(self, lus_by_lemma: dict[str, list[Any]], frames_by_id: dict[int, FakeFrame]) -> None:
        self._lus_by_lemma = lus_by_lemma
        self._frames_by_id = frames_by_id
        self.lus_calls: list[str] = []

    def lus(self, pattern: str) -> list[Any]:
        self.lus_calls.append(pattern)
        # pattern は r"(?i)^" + re.escape(lemma) + r"\.v$" の形式
        for lemma, lus in self._lus_by_lemma.items():
            if pattern == r"(?i)^" + lemma + r"\.v$":
                return lus
        return []

    def frame(self, frame_id: int) -> FakeFrame:
        return self._frames_by_id[frame_id]


def _make_lu(frame_id: int, sentences: list[SimpleNamespace]) -> SimpleNamespace:
    subcorpus = SimpleNamespace(sentence=sentences)
    return SimpleNamespace(frame=SimpleNamespace(ID=frame_id), subCorpus=[subcorpus])


def _make_sentence(text: str, fe_annotations: list[list[tuple[int, int, str]]]) -> SimpleNamespace:
    return SimpleNamespace(text=text, FE=fe_annotations)


def _empty_verbnet() -> FakeVerbNetReader:
    return FakeVerbNetReader(classes_by_lemma={})


def _empty_framenet() -> FakeFrameNetReader:
    return FakeFrameNetReader(lus_by_lemma={}, frames_by_id={})


def _make_df(
    verbs: list[str],
    constructions: list[str],
    indexed_tokens: list[dict],
    is_correct: list[int],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "verb": verbs,
            "construction": constructions,
            "indexed_token": indexed_tokens,
            "is_correct": is_correct,
        }
    )


# ---------------------------------------------------------------------------
# 契約テスト
# ---------------------------------------------------------------------------


class TestVerbNetFrameNetOblCorrectorContract:
    def test_is_subclass_of_obl_filter_corrector(self) -> None:
        assert issubclass(VerbNetFrameNetOblCorrector, OblFilterCorrector)

    def test_default_construction_works_with_real_corpora_or_raises_lookup_error(self) -> None:
        """コーパスが利用可能な環境ではデフォルト引数で構築できる。"""
        try:
            corrector = VerbNetFrameNetOblCorrector()
        except LookupError:
            pytest.skip("verbnet/framenet_v17 コーパスが未ダウンロードのためスキップ")
        else:
            assert corrector is not None


# ---------------------------------------------------------------------------
# _keeps 判定ロジック
# ---------------------------------------------------------------------------


class TestVerbNetFrameNetOblCorrectorKeeps:
    def test_verbnet_match_keeps(self) -> None:
        """VerbNet の SYNTAX/PREP に前置詞が含まれていれば core として保持する。"""
        vn_reader = FakeVerbNetReader(
            classes_by_lemma={"rely": [_make_vnclass([_make_frame(["on"])])]},
        )
        fn_reader = _empty_framenet()
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)
        assert corrector._keeps("rely", "on") is True
        # VerbNet で core と判定できたため FrameNet へは問い合わせない
        assert fn_reader.lus_calls == []

    def test_verbnet_no_match_framenet_core_fe_keeps(self) -> None:
        """VerbNet に該当なしでも、FrameNet の Core FE が前置詞から始まっていれば保持する。"""
        vn_reader = FakeVerbNetReader(classes_by_lemma={"rely": [_make_vnclass([_make_frame(["upon"])])]})
        sentence = _make_sentence(
            text="They rely on him completely.",
            fe_annotations=[[(10, 20, "Evidence")]],
        )
        # span = "on him comp"[:] -> check span text below
        lu = _make_lu(frame_id=1, sentences=[sentence])
        fn_reader = FakeFrameNetReader(
            lus_by_lemma={"rely": [lu]},
            frames_by_id={1: FakeFrame(fe={"Evidence": "Core"})},
        )
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)
        assert corrector._keeps("rely", "on") is True

    def test_neither_matches_removes(self) -> None:
        """VerbNet にも FrameNet にも根拠がなければ non-core として除去する。

        FrameNet 側は、例文テキストに前置詞 "on" が独立した単語として一度も現れないため
        （"upon" のような部分文字列は対象にしない）、クイックチェックで annotation の走査自体が
        スキップされ Core FE も見つからない。
        """
        vn_reader = FakeVerbNetReader(classes_by_lemma={"rely": [_make_vnclass([_make_frame(["upon"])])]})
        sentence = _make_sentence(
            text="They depend heavily upon results.",
            fe_annotations=[[(0, 4, "Dependent")]],
        )
        lu = _make_lu(frame_id=1, sentences=[sentence])
        fn_reader = FakeFrameNetReader(
            lus_by_lemma={"rely": [lu]},
            frames_by_id={1: FakeFrame(fe={"Dependent": "Core"})},
        )
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)
        assert corrector._keeps("rely", "on") is False

    def test_framenet_non_core_fe_removes(self) -> None:
        """FrameNet の該当 FE が Core でなければ除去する。"""
        vn_reader = _empty_verbnet()
        sentence = _make_sentence(
            text="They rely on him completely.",
            fe_annotations=[[(10, 20, "Manner")]],
        )
        lu = _make_lu(frame_id=1, sentences=[sentence])
        fn_reader = FakeFrameNetReader(
            lus_by_lemma={"rely": [lu]},
            frames_by_id={1: FakeFrame(fe={"Manner": "Peripheral"})},
        )
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)
        assert corrector._keeps("rely", "on") is False

    def test_no_verbnet_classes_falls_back_to_framenet(self) -> None:
        """VerbNet にクラスが無い動詞でも FrameNet 判定にフォールバックする。"""
        vn_reader = _empty_verbnet()
        fn_reader = _empty_framenet()
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)
        assert corrector._keeps("zzznonexistent", "on") is False


# ---------------------------------------------------------------------------
# キャッシュ
# ---------------------------------------------------------------------------


class TestVerbNetFrameNetOblCorrectorCaching:
    def test_repeated_pair_only_queries_corpora_once(self) -> None:
        vn_reader = FakeVerbNetReader(classes_by_lemma={"rely": [_make_vnclass([_make_frame(["on"])])]})
        fn_reader = _empty_framenet()
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)

        assert corrector._keeps("rely", "on") is True
        assert corrector._keeps("rely", "on") is True
        assert corrector._keeps("rely", "on") is True

        assert vn_reader.classids_calls == ["rely"]

    def test_repeated_pair_framenet_scan_only_once(self) -> None:
        vn_reader = _empty_verbnet()
        sentence = _make_sentence(text="They rely deeply on faith.", fe_annotations=[[(10, 25, "Evidence")]])
        lu = _make_lu(frame_id=1, sentences=[sentence])
        fn_reader = FakeFrameNetReader(
            lus_by_lemma={"rely": [lu]},
            frames_by_id={1: FakeFrame(fe={"Evidence": "Core"})},
        )
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)

        corrector._keeps("rely", "on")
        corrector._keeps("rely", "on")

        assert fn_reader.lus_calls == [r"(?i)^rely\.v$"]

    def test_different_pairs_not_conflated(self) -> None:
        vn_reader = FakeVerbNetReader(
            classes_by_lemma={
                "rely": [_make_vnclass([_make_frame(["on"])])],
                "wait": [_make_vnclass([_make_frame(["for"])])],
            },
        )
        fn_reader = _empty_framenet()
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)

        assert corrector._keeps("rely", "on") is True
        assert corrector._keeps("rely", "for") is False
        assert corrector._keeps("wait", "for") is True


# ---------------------------------------------------------------------------
# correct() 経由の統合的な動作
# ---------------------------------------------------------------------------


class TestVerbNetFrameNetOblCorrectorCorrect:
    def test_correct_removes_non_core_obl_and_marks_is_fixed(self) -> None:
        vn_reader = _empty_verbnet()
        fn_reader = _empty_framenet()
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)

        df = _make_df(
            verbs=["rely"],
            constructions=["v-obl[on]"],
            indexed_tokens=[{1: "rely", 2: "on"}],
            is_correct=[0],
        )
        result = corrector.correct(df)
        assert result.iloc[0]["construction"] == "v"
        assert result.iloc[0]["indexed_token"] == {1: "rely"}
        assert result.iloc[0]["is_fixed"] == 1

    def test_correct_keeps_core_obl(self) -> None:
        vn_reader = FakeVerbNetReader(classes_by_lemma={"rely": [_make_vnclass([_make_frame(["on"])])]})
        fn_reader = _empty_framenet()
        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=vn_reader, framenet_reader=fn_reader)

        df = _make_df(
            verbs=["rely"],
            constructions=["v-obl[on]"],
            indexed_tokens=[{1: "rely", 2: "on"}],
            is_correct=[0],
        )
        result = corrector.correct(df)
        assert result.iloc[0]["construction"] == "v-obl[on]"
        assert result.iloc[0]["indexed_token"] == {1: "rely", 2: "on"}
        assert result.iloc[0]["is_fixed"] == 0


# ---------------------------------------------------------------------------
# コーパス未取得時のエラー
# ---------------------------------------------------------------------------


class TestVerbNetFrameNetOblCorrectorMissingCorpora:
    def test_missing_verbnet_raises_lookup_error_with_download_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import nltk

        def _raise_for_verbnet(name: str) -> None:
            if "verbnet" in name:
                raise LookupError("verbnet not found")
            return None

        monkeypatch.setattr(nltk.data, "find", _raise_for_verbnet)

        with pytest.raises(LookupError) as exc_info:
            VerbNetFrameNetOblCorrector()

        message = str(exc_info.value)
        assert "nltk.download" in message
        assert "verbnet" in message

    def test_missing_framenet_raises_lookup_error_with_download_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import nltk

        def _raise_for_framenet(name: str) -> None:
            if "framenet" in name:
                raise LookupError("framenet_v17 not found")
            return None

        monkeypatch.setattr(nltk.data, "find", _raise_for_framenet)

        with pytest.raises(LookupError) as exc_info:
            VerbNetFrameNetOblCorrector()

        message = str(exc_info.value)
        assert "nltk.download" in message
        assert "framenet_v17" in message

    def test_injected_readers_skip_corpora_availability_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """リーダーを注入した場合は nltk.data.find を呼ばず、モックのみで構築できる。"""
        import nltk

        def _always_raise(name: str) -> None:
            raise LookupError(f"{name} not found")

        monkeypatch.setattr(nltk.data, "find", _always_raise)

        corrector = VerbNetFrameNetOblCorrector(verbnet_reader=_empty_verbnet(), framenet_reader=_empty_framenet())
        assert corrector is not None


# ---------------------------------------------------------------------------
# 実コーパスを使うオプションテスト
# ---------------------------------------------------------------------------


def _real_corpora_available() -> bool:
    try:
        import nltk

        nltk.data.find("corpora/verbnet")
        nltk.data.find("corpora/framenet_v17")
    except LookupError:
        return False
    return True


class TestVerbNetFrameNetOblCorrectorRealCorpora:
    @pytest.mark.skipif(not _real_corpora_available(), reason="実コーパス (verbnet/framenet_v17) が未ダウンロード")
    def test_rely_on_is_kept_with_real_corpora(self) -> None:
        corrector = VerbNetFrameNetOblCorrector()
        assert corrector._keeps("rely", "on") is True
