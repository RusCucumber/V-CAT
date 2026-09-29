from __future__ import annotations

import re
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import LLMErrorCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    _split_syntax_elements,
)

_OBL_ELEMENT_PATTERN: re.Pattern[str] = re.compile(r"obl\[([a-z]+)\]")

_REQUIRED_COLUMNS: frozenset[str] = frozenset({"verb", "construction", "indexed_token", "is_correct"})


class OblFilterCorrector(LLMErrorCorrector):
    """`_keeps()` の判定結果に基づき obl[前置詞] 要素とトークンを同期削除する corrector の共通基盤。

    is_correct==0 の行のみを対象とし、construction を要素分割したうえで、小文字前置詞の
    obl[prep] 要素（`re.fullmatch` で完全一致するもの）だけを `_keeps(verb, prep)` の判定に
    かける。それ以外の要素（v, obj, comp[...], 大文字前置詞の obl[WITH] など）は判定にかけず
    常に保持する。`_keeps` が False を返した要素は construction および対応する indexed_token
    のトークンから同期して除去する。
    """

    @abstractmethod
    def _keeps(self, verb: str, preposition: str) -> bool:
        """verb に対する obl[preposition] を保持する場合 True を返す。"""
        ...

    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = _REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        df = df.copy()
        df["is_fixed"] = 0

        error_mask = df["is_correct"] == 0
        if not error_mask.any():
            return df

        for orig_idx, row in df.loc[error_mask].iterrows():
            elements = _split_syntax_elements(str(row["construction"]))
            sorted_keys = sorted(dict(row["indexed_token"]).keys())

            keep_positions: list[int] = []
            for i, element in enumerate(elements):
                m = _OBL_ELEMENT_PATTERN.fullmatch(element)
                if m is not None and not self._keeps(str(row["verb"]), m.group(1)):
                    continue
                keep_positions.append(i)

            if len(keep_positions) == len(elements):
                continue

            df.at[orig_idx, "construction"] = "-".join(elements[i] for i in keep_positions)
            df.at[orig_idx, "indexed_token"] = {
                sorted_keys[i]: row["indexed_token"][sorted_keys[i]] for i in keep_positions if i < len(sorted_keys)
            }
            df.at[orig_idx, "is_fixed"] = 1

        return df


@dataclass(frozen=True)
class PmiCoverage:
    """PMI による obl 参照可能性の集計結果。

    `PmiOblCorrector.summarize_coverage()` の戻り値。obl 要素を含む行のみを対象とし、
    is_correct 列の値に関わらず全行を対象とする（補正対象行に限らないデータ全体に対する
    PMI の参照可能性を表す統計量であるため）。
    """

    n_obl_rows: int
    n_rows_all_resolved: int
    n_rows_with_unresolved: int


class PmiOblCorrector(OblFilterCorrector):
    """(verb, 前置詞) の PMI が閾値未満の obl[前置詞] を除去する corrector。

    PMI テーブルに存在しない組、PMI が欠損値（NaN）の組、および小文字前置詞のパターンに
    一致しない obl 要素（大文字前置詞の obl[WITH] など）は `_keeps` の判定にかけられず常に
    保持される（`OblFilterCorrector.correct()` 側の仕様）。閾値と同値の PMI も除去しない
    （strict less-than。rule_based_corrector.py の `_remove_low_pmi_obls` と同じ境界）。

    Args:
        pmi_table: (verb, 前置詞) をキー、PMI を値とするマッピング。コンストラクタで
            コピーを保持するため、渡した後に呼び出し側でこのマッピングを変更しても
            corrector の判定には影響しない。
        threshold: この値 **未満** の PMI を持つ obl[前置詞] を除去する。
    """

    def __init__(self, pmi_table: Mapping[tuple[str, str], float], threshold: float) -> None:
        self._pmi_table: dict[tuple[str, str], float] = dict(pmi_table)
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        return self._threshold

    def _keeps(self, verb: str, preposition: str) -> bool:
        pmi = self._pmi_table.get((verb, preposition), float("nan"))
        if pd.isna(pmi):
            return True
        return not (float(pmi) < self._threshold)

    def summarize_coverage(self, df: pd.DataFrame) -> PmiCoverage:
        """obl 要素を含む行について、全 obl の PMI を参照できた行数とできなかった行数を集計する。

        「obl 要素」は `_split_syntax_elements` で分割した要素のうち "obl[" で始まるものと定義し、
        大文字前置詞の obl[WITH] のような要素も obl 要素としてカウントする（obl を含む行として
        数えるが、パターン不一致のため未解決扱いになる）。ある行が「全解決」と判定されるのは、
        その行の全ての obl 要素が小文字前置詞パターン（`_OBL_ELEMENT_PATTERN`）に完全一致し、
        かつ対応する (verb, 前置詞) の組が pmi_table に存在し PMI が欠損値でない場合のみである。
        それ以外は「未解決」としてカウントする。obl 要素を1つも含まない行は集計対象外とする。

        is_correct 列の値に関わらず df の全行を対象とする点に注意（`correct()` が is_correct==0
        の行のみを補正対象とするのに対し、本メソッドはデータ全体に対する PMI の参照可能性を表す
        統計量を算出するため）。

        Raises:
            ValueError: df に verb または construction 列が無い場合。
        """
        missing = {"verb", "construction"} - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        n_all_resolved = 0
        n_with_unresolved = 0

        for _, row in df.iterrows():
            elements = _split_syntax_elements(str(row["construction"]))
            obl_elements = [element for element in elements if element.startswith("obl[")]
            if not obl_elements:
                continue

            all_resolved = True
            for element in obl_elements:
                m = _OBL_ELEMENT_PATTERN.fullmatch(element)
                if m is None:
                    all_resolved = False
                    continue
                pmi = self._pmi_table.get((str(row["verb"]), m.group(1)), float("nan"))
                if pd.isna(pmi):
                    all_resolved = False

            if all_resolved:
                n_all_resolved += 1
            else:
                n_with_unresolved += 1

        return PmiCoverage(
            n_obl_rows=n_all_resolved + n_with_unresolved,
            n_rows_all_resolved=n_all_resolved,
            n_rows_with_unresolved=n_with_unresolved,
        )


_VERBNET_FRAMENET_DOWNLOAD_HINT = "python -c \"import nltk; nltk.download('verbnet'); nltk.download('framenet_v17')\""


class VerbNetFrameNetOblCorrector(OblFilterCorrector):
    """VerbNet と FrameNet の情報に基づき、obl[前置詞] が core（必須項）か non-core（付加詞）かを
    判定して除去する corrector。

    判定規則は予備探索スクリプト（commit a42f7dd:
    scripts/evaluate_rule_based_obl_removing/evaluate_verbnet_framenet_obl_removing.py の
    `verbnet_allows_prep` / `framenet_marks_prep_core` / `is_prep_core`）をそのまま移植したもので、
    以下の手順で判定する。

    1. VerbNet: 動詞の全クラス（`classids`）について、各クラスの FRAMES/FRAME/SYNTAX/PREP 要素の
       `value` 属性を空白・カンマ・パイプで分割したトークンと前置詞が完全一致すれば core とする
       （1つでも一致すれば即座に core 確定）。
    2. VerbNet で core と判定できなかった場合のみ、FrameNet で `{lemma}.v` という名前の LU
       （大文字小文字を無視）の例文を走査し、前置詞から始まる、または前置詞の前後に空白を伴う
       FE スパンが Core であれば core とする。
    3. いずれにも該当しなければ non-core（除去対象）とする。

    既知の制限（予備探索のまま保持）:
        - VerbNet の PREP が selectional restriction のみを持ち `value` 属性を持たない場合、
          その PREP は判定に使われないため core を見逃す可能性がある。
        - FrameNet 側の判定は例文中の前置詞の文字列一致（スパンが前置詞で始まる、または
          スパン内に前置詞が空白区切りで単独に現れる）に依存するため、対象の前置詞を含む例文が
          少ない・存在しない LU では core と判定されない可能性がある。
        - 予備探索と同様、VerbNet 側・FrameNet 側それぞれの内部関数がコーパス参照の例外を
          自前で握りつぶした上で、呼び出し側の `_keeps` でも同じ呼び出しを再度 try/except で
          包む二重の例外処理になっている。冗長だが、予備探索の挙動をそのまま保持する。

    判定結果は (動詞, 前置詞) をキーにインスタンス内でキャッシュされ、同じ組み合わせに対して
    VerbNet/FrameNet への問い合わせが繰り返されることはない。

    Args:
        verbnet_reader: VerbNet コーパスリーダー。省略時は `nltk.corpus.verbnet` を遅延 import
            して使用する（テストではモックを注入できる）。
        framenet_reader: FrameNet コーパスリーダー。省略時は `nltk.corpus.framenet` を遅延 import
            して使用する（テストではモックを注入できる）。

    Raises:
        LookupError: verbnet_reader / framenet_reader を省略した場合に、対応するコーパス
            （verbnet または framenet_v17）が未ダウンロードのとき。
    """

    def __init__(self, verbnet_reader: Any = None, framenet_reader: Any = None) -> None:
        if verbnet_reader is None or framenet_reader is None:
            import nltk  # nltk はヘビーな依存のため、コーパス未使用時に import しないよう遅延 import する

            if verbnet_reader is None:
                try:
                    nltk.data.find("corpora/verbnet")
                except LookupError as e:
                    raise LookupError(
                        "VerbNet コーパスが見つかりません。次のコマンドでダウンロードしてください: "
                        f"{_VERBNET_FRAMENET_DOWNLOAD_HINT}"
                    ) from e
                from nltk.corpus import verbnet as verbnet_reader  # type: ignore[no-redef]

            if framenet_reader is None:
                try:
                    nltk.data.find("corpora/framenet_v17")
                except LookupError as e:
                    raise LookupError(
                        "FrameNet コーパスが見つかりません。次のコマンドでダウンロードしてください: "
                        f"{_VERBNET_FRAMENET_DOWNLOAD_HINT}"
                    ) from e
                from nltk.corpus import framenet as framenet_reader  # type: ignore[no-redef]

        self._verbnet = verbnet_reader
        self._framenet = framenet_reader
        self._cache: dict[tuple[str, str], bool] = {}

    def _verbnet_allows_prep(self, lemma: str, prep: str) -> bool:
        """予備探索の `verbnet_allows_prep` をそのまま移植。"""
        try:
            class_ids = self._verbnet.classids(lemma)
        except Exception:
            return False

        prep = prep.lower()
        for cid in class_ids:
            try:
                vn_class = self._verbnet.vnclass(cid)
            except Exception:
                continue
            for frame in vn_class.findall("FRAMES/FRAME"):
                for p in frame.findall("SYNTAX/PREP"):
                    allowed = p.attrib.get("value", "").lower()
                    # 予備探索のまま: 空白・カンマ・パイプで分割したトークンと完全一致するか比較する
                    for token in re.split(r"[,|\s]+", allowed):
                        if token and token == prep:
                            return True
        return False

    def _framenet_marks_prep_core(self, lemma: str, prep: str) -> bool:
        """予備探索の `framenet_marks_prep_core` をそのまま移植。

        1文分の判定は `_sentence_has_core_fe_starting_with_prep` に切り出しているが、これは
        ruff (mccabe C90) の複雑度制約を満たすための構造上の分割であり、判定ロジック自体は
        予備探索のまま変更していない。
        """
        try:
            lus = self._framenet.lus(r"(?i)^" + re.escape(lemma) + r"\.v$")
        except Exception:
            return False

        prep = prep.lower()
        for lu in lus:
            for subcorpus in getattr(lu, "subCorpus", []):
                for sentence in getattr(subcorpus, "sentence", []):
                    if self._sentence_has_core_fe_starting_with_prep(lu, sentence, prep):
                        return True
        return False

    def _sentence_has_core_fe_starting_with_prep(self, lu: Any, sentence: Any, prep: str) -> bool:
        """1つの例文中に、前置詞から始まる（またはスパン内に空白区切りで現れる）Core FE スパンが
        あるかどうかを判定する（予備探索の `framenet_marks_prep_core` の内側ループをそのまま移植）。
        """
        text = getattr(sentence, "text", "")
        if not text:
            return False
        stext = text.lower()
        # 予備探索のまま: 前置詞が空白区切りで文中に現れるかの簡易チェック
        if f" {prep} " not in stext and not stext.startswith(prep + " "):
            return False
        for annotation in getattr(sentence, "FE", []):
            if not isinstance(annotation, list):
                continue
            for start, end, label in annotation:
                span = stext[start:end].lower()
                # 予備探索のまま: スパンが前置詞で始まる、またはスパン内に前置詞が
                # 空白区切りで現れれば core 候補とみなす
                if span.startswith(prep + " ") or f" {prep} " in span:
                    fe = self._framenet.frame(lu.frame.ID).FE[label]
                    if getattr(fe, "coreType", "") == "Core":
                        return True
        return False

    def _keeps(self, verb: str, preposition: str) -> bool:
        key = (verb.lower(), preposition)
        if key in self._cache:
            return self._cache[key]

        # 予備探索の is_prep_core をそのまま移植: 内部関数側で握りつぶした例外を、
        # 呼び出し側でも再度 try/except で包む（冗長だが予備探索のまま保持）
        core = False
        try:
            core = self._verbnet_allows_prep(verb, preposition)
        except Exception:
            core = False
        if not core:
            try:
                core = self._framenet_marks_prep_core(verb, preposition)
            except Exception:
                core = core

        self._cache[key] = core
        return core
