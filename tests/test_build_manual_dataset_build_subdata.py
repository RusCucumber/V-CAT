import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_manual_dataset" / "02_build_subdata.py"
_spec = importlib.util.spec_from_file_location("build_manual_dataset_build_subdata", _MODULE_PATH)
_build_subdata = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_build_subdata)

REQUIRED_COLUMNS = _build_subdata.REQUIRED_COLUMNS
validate_input_columns = _build_subdata.validate_input_columns
select_reliability_sample = _build_subdata.select_reliability_sample
build_output_frame = _build_subdata.build_output_frame
summarize_selection = _build_subdata.summarize_selection
main = _build_subdata.main


def _base_columns(n: int) -> dict:
    """Filler values shared by every synthetic row, keyed by the non-verb/construction columns."""
    return {
        "tokens": ["['x']"] * n,
        "token_ids": ["[0]"] * n,
        "sentence": ["a sentence"] * n,
        "sentence_tokens": ["['a', 'sentence']"] * n,
        "sentence_token_ids": ["[0, 1]"] * n,
        "txt_file": ["file.txt"] * n,
    }


class TestValidateInputColumns:
    def test_all_required_columns_present_passes(self):
        df = pd.DataFrame({column: [] for column in REQUIRED_COLUMNS})
        validate_input_columns(df)  # should not raise

    def test_missing_column_raises_with_name(self):
        columns = [c for c in REQUIRED_COLUMNS if c != "token_ids"]
        df = pd.DataFrame({column: [] for column in columns})
        with pytest.raises(ValueError, match="token_ids"):
            validate_input_columns(df)


class TestSelectReliabilitySample:
    def test_selects_exactly_one_row_per_verb(self):
        df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "eat", "eat"],
                "construction": ["obj", "obl", "obj", "obl", "comp"],
                **_base_columns(5),
            }
        )
        sample = select_reliability_sample(df, seed=42)
        assert sample["verb"].value_counts().to_dict() == {"run": 1, "eat": 1}

    def test_output_row_count_equals_verb_count(self):
        df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "look", "look", "look"],
                "construction": ["obj", "obl", "obj", "obj", "obl", "comp"],
                **_base_columns(6),
            }
        )
        sample = select_reliability_sample(df, seed=42)
        assert len(sample) == df["verb"].nunique()

    def test_preserves_original_row_order(self):
        df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "eat", "look"],
                "construction": ["obj", "obl", "obj", "obl", "comp"],
                **_base_columns(5),
            }
        )
        sample = select_reliability_sample(df, seed=42)
        assert list(sample.index) == sorted(sample.index)

    def test_rare_construction_is_favoured_over_naive_first_row(self):
        # "run" has a single distinct construction ("obj"), so it is processed
        # first and its row is chosen from an all-tied field, consuming one
        # "obj" slot. "eat" is processed next: its first row is "obj" (which a
        # naive "take the first row per verb" implementation would pick), but
        # "obl" has not been used yet, so the balanced algorithm must pick it.
        df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "eat"],
                "construction": ["obj", "obj", "obj", "obl"],
                **_base_columns(4),
            }
        )
        sample = select_reliability_sample(df, seed=42)
        eat_row = sample[sample["verb"] == "eat"].iloc[0]
        assert eat_row["construction"] == "obl"

    def test_same_seed_is_reproducible(self):
        df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "eat", "look", "look"],
                "construction": ["obj", "obl", "obj", "obl", "obj", "obl"],
                **_base_columns(6),
            }
        )
        first = select_reliability_sample(df, seed=42)
        second = select_reliability_sample(df, seed=42)
        assert list(first.index) == list(second.index)

    def test_different_seed_still_selects_one_row_per_verb(self):
        df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "eat", "look", "look"],
                "construction": ["obj", "obl", "obj", "obl", "obj", "obl"],
                **_base_columns(6),
            }
        )
        sample = select_reliability_sample(df, seed=7)
        assert sample["verb"].value_counts().to_dict() == {"run": 1, "eat": 1, "look": 1}


class TestBuildOutputFrame:
    def _sample_df(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "verb": ["run", "eat"],
                "construction": ["obj", "obl"],
                "is_correct": [1, 0],
                "is_fixed": [0, 1],
                "note": ["old note", "another old note"],
                **_base_columns(2),
            },
            index=[2, 5],
        )
        return df

    def test_column_order(self):
        output = build_output_frame(self._sample_df())
        assert list(output.columns) == [
            "source_row_idx",
            "verb",
            "construction",
            "tokens",
            "token_ids",
            "sentence",
            "sentence_tokens",
            "sentence_token_ids",
            "txt_file",
            "note",
        ]

    def test_note_is_blank(self):
        output = build_output_frame(self._sample_df())
        assert (output["note"] == "").all()

    def test_source_row_idx_matches_original_row_position(self):
        output = build_output_frame(self._sample_df())
        assert output["source_row_idx"].tolist() == [2, 5]

    def test_excludes_first_annotator_judgement_columns(self):
        output = build_output_frame(self._sample_df())
        assert "is_correct" not in output.columns
        assert "is_fixed" not in output.columns


class TestSummarizeSelection:
    def test_summary_mentions_key_figures(self):
        source_df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "eat"],
                "construction": ["obj", "obl", "obj", "obl"],
                **_base_columns(4),
            }
        )
        sample_df = source_df.iloc[[0, 2]]
        summary = summarize_selection(sample_df, source_df)
        assert "2" in summary
        assert "50.0%" in summary


class TestMain:
    def test_end_to_end_creates_expected_output(self, tmp_path: Path):
        input_csv = tmp_path / "input.csv"
        df = pd.DataFrame(
            {
                "verb": ["run", "run", "eat", "eat", "look", "look"],
                "construction": ["obj", "obl", "obj", "obl", "obj", "obl"],
                "is_correct": [1, 1, 1, 0, 1, 1],
                "is_fixed": [0, 0, 0, 1, 0, 0],
                "note": [""] * 6,
                **_base_columns(6),
            }
        )
        df.to_csv(input_csv, index=False)

        output_csv = tmp_path / "output.csv"
        main([str(input_csv), "-o", str(output_csv), "--seed", "42"])

        assert output_csv.is_file()
        output_df = pd.read_csv(output_csv)
        assert len(output_df) == 3
        assert list(output_df.columns) == [
            "source_row_idx",
            "verb",
            "construction",
            "tokens",
            "token_ids",
            "sentence",
            "sentence_tokens",
            "sentence_token_ids",
            "txt_file",
            "note",
        ]

    def test_creates_missing_output_parent_directory(self, tmp_path: Path):
        input_csv = tmp_path / "input.csv"
        df = pd.DataFrame(
            {
                "verb": ["run", "eat"],
                "construction": ["obj", "obl"],
                **_base_columns(2),
            }
        )
        df.to_csv(input_csv, index=False)

        output_csv = tmp_path / "nested" / "dir" / "output.csv"
        main([str(input_csv), "-o", str(output_csv)])

        assert output_csv.is_file()
