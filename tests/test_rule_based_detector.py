import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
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
