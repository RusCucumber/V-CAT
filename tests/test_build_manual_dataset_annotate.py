import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_manual_dataset" / "01_annotate.py"
_spec = importlib.util.spec_from_file_location("build_manual_dataset_annotate", _MODULE_PATH)
_annotate = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_annotate)

split_construction = _annotate.split_construction
verb_only_fields = _annotate.verb_only_fields
sentence_token_pairs = _annotate.sentence_token_pairs
verb_position = _annotate.verb_position
derive_annotation = _annotate.derive_annotation
find_next_unannotated = _annotate.find_next_unannotated
validate_annotation = _annotate.validate_annotation
resolve_default_dir = _annotate.resolve_default_dir


class TestSplitConstruction:
    def test_simple_slots(self):
        assert split_construction("v-obj") == ["v", "obj"]

    def test_bracketed_hyphen_is_not_a_split_point(self):
        assert split_construction("v-compound:prt[take-off]") == ["v", "compound:prt[take-off]"]

    def test_single_slot(self):
        assert split_construction("v") == ["v"]


class TestVerbOnlyFields:
    def test_v_slot(self):
        role, tokens, ids = verb_only_fields("obj-v", "['it', 'go']", "[1, 2]")
        assert role == "v"
        assert tokens == "['go']"
        assert ids == "[2]"

    def test_vcop_slot(self):
        role, tokens, ids = verb_only_fields("vcop-comp", "['am', 'happy']", "[1, 2]")
        assert role == "vcop"
        assert tokens == "['am']"
        assert ids == "[1]"

    def test_missing_verb_slot_raises(self):
        with pytest.raises(ValueError):
            verb_only_fields("obj-comp", "['it', 'happy']", "[1, 2]")

    def test_both_v_and_vcop_present_raises(self):
        with pytest.raises(ValueError):
            verb_only_fields("v-vcop", "['go', 'am']", "[1, 2]")


class TestVerbPosition:
    def test_finds_vcop_position(self):
        pairs = [("She", 0), ("is", 1), ("happy", 2)]
        assert verb_position("vcop-comp", "['is', 'happy']", "[1, 2]", pairs) == 1

    def test_verb_id_not_in_sentence_raises(self):
        pairs = [("She", 0), ("is", 1)]
        with pytest.raises(ValueError):
            verb_position("vcop", "['is']", "[99]", pairs)


class TestDeriveAnnotation:
    def test_role_to_field_derivation(self):
        pairs = [("She", 0), ("smiled", 1)]
        construction, tokens, token_ids = derive_annotation(pairs, [None, "v"])
        assert construction == "v"
        assert tokens == "['smiled']"
        assert token_ids == "[1]"

    def test_compound_prt_fills_bracket_from_surface_form(self):
        pairs = [("took", 0), ("off", 1)]
        construction, tokens, token_ids = derive_annotation(pairs, ["v", "compound:prt"])
        assert construction == "v-compound:prt[off]"
        assert tokens == "['took', 'off']"
        assert token_ids == "[0, 1]"

    def test_no_roles_selected(self):
        pairs = [("She", 0), ("smiled", 1)]
        construction, tokens, token_ids = derive_annotation(pairs, [None, None])
        assert construction == ""
        assert tokens == "[]"
        assert token_ids == "[]"


class TestFindNextUnannotated:
    def test_finds_next_row_after_start(self):
        assert find_next_unannotated(0, 5, {1}) == 2

    def test_wraps_around_to_earlier_unfinished_row(self):
        # start=3 の後ろ(4)は完了済み、前(0,1)に未完了が残っている
        assert find_next_unannotated(3, 5, {2, 3, 4}) == 0

    def test_all_done_returns_start(self):
        assert find_next_unannotated(2, 3, {0, 1, 2}) == 2


class TestValidateAnnotation:
    def test_valid_v_annotation_passes(self):
        validate_annotation("v-obj", "['go', 'it']", "[1, 2]")

    def test_valid_vcop_annotation_passes(self):
        validate_annotation("vcop-comp", "['is', 'happy']", "[1, 2]")

    def test_empty_construction_raises(self):
        with pytest.raises(ValueError):
            validate_annotation("", "[]", "[]")

    def test_no_verb_slot_raises(self):
        with pytest.raises(ValueError):
            validate_annotation("obj-comp", "['it', 'happy']", "[1, 2]")

    def test_multiple_verb_slots_raises(self):
        with pytest.raises(ValueError):
            validate_annotation("v-vcop", "['go', 'am']", "[1, 2]")

    def test_field_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            validate_annotation("v-obj", "['go']", "[1, 2]")


class TestSentenceTokenPairs:
    def test_pairs_tokens_with_ids(self):
        assert sentence_token_pairs("['a', 'b']", "[0, 1]") == [("a", 0), ("b", 1)]

    def test_duplicate_ids_raise(self):
        with pytest.raises(ValueError):
            sentence_token_pairs("['a', 'b']", "[0, 0]")


class TestResolveDefaultDir:
    def test_frozen_env_returns_executable_parent(self, tmp_path: Path) -> None:
        """frozen 環境では sys.executable の親ディレクトリを返す"""
        fake_exe = tmp_path / "vsf-annotator.exe"
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(fake_exe)):
            result = resolve_default_dir(str(tmp_path / "unused" / "01_annotate.py"))
        assert result == tmp_path

    def test_dev_env_returns_module_file_parent(self, tmp_path: Path) -> None:
        """開発環境では渡されたファイルパスの親ディレクトリを返す"""
        frozen_existed = hasattr(sys, "frozen")
        if frozen_existed:
            original = sys.frozen  # type: ignore[attr-defined]
            delattr(sys, "frozen")
        try:
            module_file = tmp_path / "01_annotate.py"
            result = resolve_default_dir(str(module_file))
            assert result == tmp_path
        finally:
            if frozen_existed:
                sys.frozen = original  # type: ignore[attr-defined]
