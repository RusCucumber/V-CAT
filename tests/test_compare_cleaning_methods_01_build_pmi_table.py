import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "compare_cleaning_methods" / "01_build_pmi_table.py"
_spec = importlib.util.spec_from_file_location("compare_cleaning_methods_build_pmi_table", _MODULE_PATH)
_build_pmi_table_module = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_build_pmi_table_module)

REQUIRED_COLUMNS = _build_pmi_table_module.REQUIRED_COLUMNS
OUTPUT_COLUMNS = _build_pmi_table_module.OUTPUT_COLUMNS
build_pmi_table = _build_pmi_table_module.build_pmi_table
main = _build_pmi_table_module.main


def _write_fixture_token_table(path: Path) -> None:
    """6 token rows: rely/v-obl[on] x3, rely/v-obj x1, depend/v-obl[on] x2.

    Extra columns (tokens, sentence) are included to confirm they are ignored
    by usecols=["verb", "construction"].

    Hand-computed PMI:
        N = 6
        f(rely) = 4, f(depend) = 2
        f(on) = f(rely,on) + f(depend,on) = 3 + 2 = 5
        f(rely,on) = 3  -> PMI(rely,on) = log2(3*6 / (4*5)) = log2(0.9)
        f(depend,on) = 2 -> PMI(depend,on) = log2(2*6 / (2*5)) = log2(1.2)
    """
    df = pd.DataFrame(
        {
            "verb": ["rely", "rely", "rely", "rely", "depend", "depend"],
            "construction": [
                "v-obl[on]",
                "v-obl[on]",
                "v-obl[on]",
                "v-obj",
                "v-obl[on]",
                "v-obl[on]",
            ],
            "tokens": ["['x']"] * 6,
            "sentence": ["a sentence"] * 6,
        }
    )
    df.to_csv(path, index=False)


class TestBuildPmiTable:
    def test_output_columns(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        _write_fixture_token_table(token_table_path)

        result = build_pmi_table(token_table_path)

        assert list(result.columns) == OUTPUT_COLUMNS

    def test_hand_computed_pmi_value(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        _write_fixture_token_table(token_table_path)

        result = build_pmi_table(token_table_path)
        row = result[(result["verb"] == "rely") & (result["preposition"] == "on")].iloc[0]

        assert row["verb_preposition_frequency"] == 3
        assert row["verb_frequency"] == 4
        assert row["preposition_frequency"] == 5
        assert row["n_tokens"] == 6
        assert math.isclose(row["pmi"], math.log2(0.9), rel_tol=1e-9)

    def test_depend_on_pmi_value(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        _write_fixture_token_table(token_table_path)

        result = build_pmi_table(token_table_path)
        row = result[(result["verb"] == "depend") & (result["preposition"] == "on")].iloc[0]

        assert row["verb_preposition_frequency"] == 2
        assert row["verb_frequency"] == 2
        assert row["preposition_frequency"] == 5
        assert row["n_tokens"] == 6
        assert math.isclose(row["pmi"], math.log2(1.2), rel_tol=1e-9)

    def test_extra_columns_are_ignored(self, tmp_path):
        """Extra columns (tokens, sentence) with garbage values should not break the read."""
        token_table_path = tmp_path / "token_table.csv"
        df = pd.DataFrame(
            {
                "verb": ["rely", "rely"],
                "construction": ["v-obl[on]", "v-obl[on]"],
                "tokens": [None, "not,valid,csv,,,"],
                "sentence": ["a, b, c", None],
            }
        )
        df.to_csv(token_table_path, index=False)

        result = build_pmi_table(token_table_path)

        assert len(result) == 1
        assert result.iloc[0]["verb"] == "rely"
        assert result.iloc[0]["preposition"] == "on"

    def test_missing_file_raises_file_not_found_error_naming_file(self, tmp_path):
        missing_path = tmp_path / "does_not_exist.csv"

        with pytest.raises(FileNotFoundError, match="does_not_exist.csv"):
            build_pmi_table(missing_path)

    def test_missing_column_raises_value_error_naming_column(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        df = pd.DataFrame({"verb": ["rely", "depend"]})
        df.to_csv(token_table_path, index=False)

        with pytest.raises(ValueError, match="construction"):
            build_pmi_table(token_table_path)

    def test_missing_verb_column_raises_value_error_naming_column(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        df = pd.DataFrame({"construction": ["v-obl[on]", "v-obj"]})
        df.to_csv(token_table_path, index=False)

        with pytest.raises(ValueError, match="verb"):
            build_pmi_table(token_table_path)


class TestMain:
    def test_main_writes_output_csv(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        _write_fixture_token_table(token_table_path)
        output_path = tmp_path / "out" / "verb_preposition_pmi.csv"

        main(["--token-table", str(token_table_path), "--output", str(output_path)])

        assert output_path.is_file()
        result = pd.read_csv(output_path)
        assert list(result.columns) == OUTPUT_COLUMNS
        assert len(result) == 2

    def test_main_creates_parent_directories(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        _write_fixture_token_table(token_table_path)
        output_path = tmp_path / "a" / "b" / "c" / "verb_preposition_pmi.csv"

        main(["--token-table", str(token_table_path), "--output", str(output_path)])

        assert output_path.is_file()

    def test_main_writes_nothing_on_missing_file(self, tmp_path):
        missing_path = tmp_path / "does_not_exist.csv"
        output_path = tmp_path / "out" / "verb_preposition_pmi.csv"

        with pytest.raises(FileNotFoundError):
            main(["--token-table", str(missing_path), "--output", str(output_path)])

        assert not output_path.exists()
        assert not output_path.parent.exists()

    def test_main_writes_nothing_on_missing_column(self, tmp_path):
        token_table_path = tmp_path / "token_table.csv"
        df = pd.DataFrame({"verb": ["rely", "depend"]})
        df.to_csv(token_table_path, index=False)
        output_path = tmp_path / "out" / "verb_preposition_pmi.csv"

        with pytest.raises(ValueError):
            main(["--token-table", str(token_table_path), "--output", str(output_path)])

        assert not output_path.exists()
        assert not output_path.parent.exists()
