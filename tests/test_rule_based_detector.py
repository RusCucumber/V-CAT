import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistOblRuleBasedDetector,
    WhitelistRuleBasedDetector,
    _split_syntax_elements,
)


class TestSplitSyntaxElements:
    """_split_syntax_elements() のユニットテスト"""

    # 正常系
    @pytest.mark.parametrize(
        ("construction", "expected"),
        [
            pytest.param("v", ["v"], id="single_v"),
            pytest.param("vcop", ["vcop"], id="single_vcop"),
            pytest.param("v-obj", ["v", "obj"], id="v_obj"),
            pytest.param("v-obj-comp[bare-inf]", ["v", "obj", "comp[bare-inf]"], id="v_obj_comp_bare_inf"),
            pytest.param("v-compound:prt[up]", ["v", "compound:prt[up]"], id="v_compound_prt"),
            pytest.param("v-obl[to]-obl[for]", ["v", "obl[to]", "obl[for]"], id="v_obl_to_obl_for"),
            pytest.param("v-obj-obl[to]", ["v", "obj", "obl[to]"], id="v_obj_obl"),
            pytest.param("v-comp[-ing]", ["v", "comp[-ing]"], id="v_comp_ing"),
            pytest.param("v-comp[-ed]", ["v", "comp[-ed]"], id="v_comp_ed"),
            pytest.param("v-comp[to-inf]", ["v", "comp[to-inf]"], id="v_comp_to_inf"),
            pytest.param("v-comp[that]", ["v", "comp[that]"], id="v_comp_that"),
            pytest.param("v-obl[for]-comp[bare-inf]", ["v", "obl[for]", "comp[bare-inf]"], id="v_obl_comp"),
            pytest.param(
                "v-obj-compound:prt[up]",
                ["v", "obj", "compound:prt[up]"],
                id="v_obj_compound_prt",
            ),
        ],
    )
    def test_normal_cases(self, construction: str, expected: list[str]) -> None:
        assert _split_syntax_elements(construction) == expected

    # エッジケース: ハイフン区切りで補助タグ内のハイフンを分割しない
    def test_hyphen_inside_brackets_not_split(self) -> None:
        # bare-inf は補助タグ内なので分割しない
        result = _split_syntax_elements("comp[bare-inf]")
        assert result == ["comp[bare-inf]"]

    def test_to_inf_inside_brackets_not_split(self) -> None:
        result = _split_syntax_elements("comp[to-inf]")
        assert result == ["comp[to-inf]"]

    # エッジケース: 空文字列
    def test_empty_string(self) -> None:
        result = _split_syntax_elements("")
        assert result == [""]

    # エッジケース: ブラケット不正（未閉じ）でも分割ロジックが壊れない
    def test_unclosed_bracket_handled(self) -> None:
        # 未閉じブラケットの場合、深度トラッキングにより内部のハイフンは分割されない
        result = _split_syntax_elements("v-comp[bare-inf")
        assert result == ["v", "comp[bare-inf"]


@pytest.fixture
def detector() -> WhitelistRuleBasedDetector:
    return WhitelistRuleBasedDetector()


class TestWhitelistRuleBasedDetectorIsInvalid:
    """WhitelistRuleBasedDetector._is_invalid() のユニットテスト"""

    # ホワイトリスト検証 (Requirement 3.1) — 有効ケース
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v", id="v_only"),
            pytest.param("vcop", id="vcop_only"),
            pytest.param("v-obj", id="v_obj"),
            pytest.param("vcop-obj", id="vcop_obj"),
            pytest.param("v-comp[bare-inf]", id="v_comp_bare_inf"),
            pytest.param("v-obl[to]", id="v_obl_to"),
            pytest.param("v-obj-obl[for]", id="v_obj_obl_for"),
            pytest.param("v-compound:prt[up]", id="v_compound_prt_up"),
        ],
    )
    def test_whitelist_valid(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is False

    # ホワイトリスト検証 (Requirement 3.1) — 無効ケース: 未知の base_element
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-subject", id="unknown_subject"),
            pytest.param("v-nsubj", id="unknown_nsubj"),
            pytest.param("v-dobj", id="unknown_dobj"),
            pytest.param("v-xcomp", id="unknown_xcomp"),
        ],
    )
    def test_whitelist_invalid_unknown_base(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is True

    # ホワイトリスト検証 (Requirement 3.1) — 無効ケース: 先頭要素が動詞型でない
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("obj-v", id="obj_first"),
            pytest.param("comp[bare-inf]-v", id="comp_first"),
            pytest.param("obl[to]-v", id="obl_first"),
        ],
    )
    def test_whitelist_invalid_non_verb_first(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is True

    # 引数カウント検証 (Requirement 3.2) — 有効ケース: compound:prt 除外で 2 以下
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-obj-obl[to]", id="two_args_obj_obl"),
            pytest.param("v-obj-comp[bare-inf]", id="two_args_obj_comp"),
            pytest.param("v-obl[to]-comp[bare-inf]", id="two_args_obl_comp"),
            pytest.param("v-obj-obl[to]-compound:prt[up]", id="two_args_plus_compound_prt"),
        ],
    )
    def test_arg_count_valid(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is False

    # 引数カウント検証 (Requirement 3.2) — 無効ケース: 3 以上
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-obj-obl[to]-comp[bare-inf]", id="three_args_obj_obl_comp"),
            pytest.param("v-obj-obl[to]-obl[for]", id="three_args_obj_obl_obl"),
        ],
    )
    def test_arg_count_invalid(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is True

    # comp 補助タグ検証 (Requirement 3.5) — 有効ケース
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-comp[bare-inf]", id="comp_bare_inf"),
            pytest.param("v-comp[-ing]", id="comp_ing"),
            pytest.param("v-comp[-ed]", id="comp_ed"),
            pytest.param("v-comp[to-inf]", id="comp_to_inf"),
            pytest.param("v-comp[that]", id="comp_that"),
        ],
    )
    def test_comp_aux_tag_valid(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is False

    # comp 補助タグ検証 (Requirement 3.5) — 無効ケース: COMP_AUX_TAGS 以外
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-comp[about]", id="comp_about"),
            pytest.param("v-comp[up]", id="comp_up"),
            pytest.param("v-comp[for]", id="comp_for"),
            pytest.param("v-comp[as]", id="comp_as"),
        ],
    )
    def test_comp_aux_tag_invalid(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is True

    # obl/compound:prt 補助タグ検証 (Requirement 3.5) — 有効ケース: 英小文字前置詞
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-obl[to]", id="obl_to"),
            pytest.param("v-obl[for]", id="obl_for"),
            pytest.param("v-obl[about]", id="obl_about"),
            pytest.param("v-obl[with]", id="obl_with"),
            pytest.param("v-compound:prt[up]", id="compound_prt_up"),
            pytest.param("v-compound:prt[out]", id="compound_prt_out"),
        ],
    )
    def test_obl_compound_prt_aux_tag_valid(self, detector: WhitelistRuleBasedDetector, construction: str) -> None:
        assert detector._is_invalid(construction) is False

    # obl/compound:prt 補助タグ検証 (Requirement 3.5) — 無効ケース: COMP 補助タグ
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-obl[bare-inf]", id="obl_bare_inf"),
            pytest.param("v-obl[-ing]", id="obl_ing"),
            pytest.param("v-obl[-ed]", id="obl_ed"),
            pytest.param("v-obl[to-inf]", id="obl_to_inf"),
            pytest.param("v-obl[that]", id="obl_that"),
            pytest.param("v-compound:prt[-ing]", id="compound_prt_ing"),
            pytest.param("v-compound:prt[bare-inf]", id="compound_prt_bare_inf"),
        ],
    )
    def test_obl_compound_prt_aux_tag_invalid_comp_tag(
        self, detector: WhitelistRuleBasedDetector, construction: str
    ) -> None:
        assert detector._is_invalid(construction) is True

    # obl/compound:prt 補助タグ検証 (Requirement 3.5) — 無効ケース: 英小文字以外
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-obl[TO]", id="obl_uppercase"),
            pytest.param("v-obl[To]", id="obl_mixed_case"),
            pytest.param("v-obl[1]", id="obl_number"),
            pytest.param("v-obl[to-for]", id="obl_hyphenated"),
            pytest.param("v-compound:prt[UP]", id="compound_prt_uppercase"),
        ],
    )
    def test_obl_compound_prt_aux_tag_invalid_non_lowercase(
        self, detector: WhitelistRuleBasedDetector, construction: str
    ) -> None:
        assert detector._is_invalid(construction) is True


class TestWhitelistRuleBasedDetectorIntegration:
    """WhitelistRuleBasedDetector.detect() インテグレーションテスト"""

    SAMPLE_CONSTRUCTIONS = [
        ("v-obj", False),                      # 有効: 標準的な他動詞
        ("v-compound:prt[up]", False),         # 有効: 句動詞
        ("v-obl[to]-obl[for]", False),         # 有効: 2 obl 要素
        ("v-comp[bare-inf]", False),           # 有効: comp + bare-inf
        ("v-obj-obl[to]-comp[bare-inf]", True),# 無効: 引数 3 個
        ("v-nsubj", True),                     # 無効: ホワイトリスト外
        ("v-comp[about]", True),               # 無効: comp の aux_tag 不正
        ("v-obl[bare-inf]", True),             # 無効: obl に COMP 補助タグ
        ("obj-v", True),                       # 無効: 先頭が動詞型でない
    ]

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        constructions, _ = zip(*self.SAMPLE_CONSTRUCTIONS)
        return pd.DataFrame({"construction": list(constructions)})

    @pytest.fixture
    def expected_flags(self) -> list[bool]:
        _, flags = zip(*self.SAMPLE_CONSTRUCTIONS)
        return list(flags)

    def test_detect_adds_is_rule_error_column(self, sample_df: pd.DataFrame) -> None:
        result = WhitelistRuleBasedDetector().detect(sample_df)
        assert "_is_rule_error" in result.columns

    def test_detect_is_rule_error_values(
        self, sample_df: pd.DataFrame, expected_flags: list[bool]
    ) -> None:
        result = WhitelistRuleBasedDetector().detect(sample_df)
        assert list(result["_is_rule_error"]) == expected_flags

    def test_detect_preserves_row_count(self, sample_df: pd.DataFrame) -> None:
        result = WhitelistRuleBasedDetector().detect(sample_df)
        assert len(result) == len(sample_df)

    def test_detect_preserves_row_order(self, sample_df: pd.DataFrame) -> None:
        result = WhitelistRuleBasedDetector().detect(sample_df)
        assert list(result["construction"]) == list(sample_df["construction"])

    def test_detect_does_not_modify_input(self, sample_df: pd.DataFrame) -> None:
        original_columns = list(sample_df.columns)
        WhitelistRuleBasedDetector().detect(sample_df)
        assert list(sample_df.columns) == original_columns

    def test_call_alias_equals_detect(self, sample_df: pd.DataFrame) -> None:
        detector = WhitelistRuleBasedDetector()
        result_detect = detector.detect(sample_df)
        result_call = detector(sample_df)
        pd.testing.assert_frame_equal(result_detect, result_call)


@pytest.fixture
def obl_detector() -> WhitelistOblRuleBasedDetector:
    return WhitelistOblRuleBasedDetector()


class TestWhitelistOblRuleBasedDetectorIsInvalid:
    """WhitelistOblRuleBasedDetector._is_invalid() のユニットテスト"""

    # obl なし — 有効ケース
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v", id="v_only"),
            pytest.param("vcop", id="vcop_only"),
            pytest.param("v-obj", id="v_obj"),
            pytest.param("v-comp[bare-inf]", id="v_comp_bare_inf"),
            pytest.param("v-compound:prt[up]", id="v_compound_prt_up"),
        ],
    )
    def test_valid_no_obl(self, obl_detector: WhitelistOblRuleBasedDetector, construction: str) -> None:
        assert obl_detector._is_invalid(construction) is False

    # obl 含む — 無効ケース
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-obl[to]", id="obl_to"),
            pytest.param("v-obl[for]", id="obl_for"),
            pytest.param("v-obj-obl[to]", id="v_obj_obl_to"),
            pytest.param("v-obl[to]-comp[bare-inf]", id="obl_comp"),
        ],
    )
    def test_invalid_has_obl(self, obl_detector: WhitelistOblRuleBasedDetector, construction: str) -> None:
        assert obl_detector._is_invalid(construction) is True

    # 親クラスの whitelist 違反も引き続き無効
    @pytest.mark.parametrize(
        "construction",
        [
            pytest.param("v-nsubj", id="unknown_nsubj"),
            pytest.param("v-comp[about]", id="comp_invalid_tag"),
        ],
    )
    def test_invalid_parent_whitelist(self, obl_detector: WhitelistOblRuleBasedDetector, construction: str) -> None:
        assert obl_detector._is_invalid(construction) is True


class TestWhitelistOblRuleBasedDetectorIntegration:
    """WhitelistOblRuleBasedDetector.detect() インテグレーションテスト"""

    SAMPLE_CONSTRUCTIONS = [
        ("v-obj", False),             # 有効: obl なし
        ("v-comp[bare-inf]", False),  # 有効: obl なし
        ("v-compound:prt[up]", False),# 有効: compound:prt は obl を含まない
        ("v-obl[to]", True),          # 無効: obl 含む
        ("v-obj-obl[to]", True),      # 無効: obl 含む
        ("v-nsubj", True),            # 無効: 親クラス whitelist 違反
    ]

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        constructions, _ = zip(*self.SAMPLE_CONSTRUCTIONS)
        return pd.DataFrame({"construction": list(constructions)})

    @pytest.fixture
    def expected_flags(self) -> list[bool]:
        _, flags = zip(*self.SAMPLE_CONSTRUCTIONS)
        return list(flags)

    def test_detect_adds_is_rule_error_column(self, sample_df: pd.DataFrame) -> None:
        result = WhitelistOblRuleBasedDetector().detect(sample_df)
        assert "_is_rule_error" in result.columns

    def test_detect_is_rule_error_values(
        self, sample_df: pd.DataFrame, expected_flags: list[bool]
    ) -> None:
        result = WhitelistOblRuleBasedDetector().detect(sample_df)
        assert list(result["_is_rule_error"]) == expected_flags

    def test_detect_preserves_row_count(self, sample_df: pd.DataFrame) -> None:
        result = WhitelistOblRuleBasedDetector().detect(sample_df)
        assert len(result) == len(sample_df)

    def test_detect_does_not_modify_input(self, sample_df: pd.DataFrame) -> None:
        original_columns = list(sample_df.columns)
        WhitelistOblRuleBasedDetector().detect(sample_df)
        assert list(sample_df.columns) == original_columns

    def test_call_alias_equals_detect(self, sample_df: pd.DataFrame) -> None:
        detector = WhitelistOblRuleBasedDetector()
        pd.testing.assert_frame_equal(detector.detect(sample_df), detector(sample_df))
