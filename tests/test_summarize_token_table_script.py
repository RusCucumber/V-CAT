"""scripts/extract_verb_construction_from_coca/03_summarize_token_table.py のテスト"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vsf_freq_counter.pipeline.vsf_frequency_table_maker import BasicVSFFrequencyTableMaker

_SCRIPT_DIR = Path(__file__).parent.parent / "scripts" / "extract_verb_construction_from_coca"
sys.path.insert(0, str(_SCRIPT_DIR))
script = importlib.import_module("03_summarize_token_table")

_OUTPUT_COLUMNS = ["verb_construction", "normalized_verb_construction_frequency"]


def _make_df(rows: list[tuple[object, object, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["verb", "construction", "txt_file"])


class TestCountChunk:
    def test_counts_by_genre_and_verb_construction(self) -> None:
        df = _make_df(
            [
                ("run", "v-obj", "text_acad_1990.txt"),
                ("run", "v-obj", "text_acad_1991.txt"),
                ("run", "v-obj", "text_fic_1990.txt"),
                ("go", "v", "text_blog_01.txt"),
                ("go", "v", "text_blog.txt"),
            ]
        )
        counts = script.count_chunk(df)
        assert counts.to_dict() == {("acad", "run_v-obj"): 2, ("fic", "run_v-obj"): 1, ("blog", "go_v"): 2}

    def test_drops_nan_and_non_alphabetic_verbs(self) -> None:
        df = _make_df(
            [
                (np.nan, "v-obj", "text_acad_1990.txt"),
                ("run", np.nan, "text_acad_1990.txt"),
                ("re-run", "v-obj", "text_acad_1990.txt"),
                ("run2", "v-obj", "text_acad_1990.txt"),
                ("run", "v-obj", "text_acad_1990.txt"),
            ]
        )
        counts = script.count_chunk(df)
        assert counts.to_dict() == {("acad", "run_v-obj"): 1}

    def test_lowercases_verb_and_construction_before_counting(self) -> None:
        df = _make_df(
            [
                ("Run", "v-obl[To]", "text_news_1990.txt"),
                ("run", "v-obl[to]", "text_news_1990.txt"),
            ]
        )
        counts = script.count_chunk(df)
        assert counts.to_dict() == {("news", "run_v-obl[to]"): 2}

    def test_raises_on_unknown_txt_file_format(self) -> None:
        df = _make_df([("run", "v-obj", "unknown.txt")])
        with pytest.raises(ValueError, match="unknown.txt"):
            script.count_chunk(df)

    def test_empty_after_filtering(self) -> None:
        df = _make_df([("re-run", "v-obj", "text_acad_1990.txt")])
        assert script.count_chunk(df).empty


class TestMakeFrequencyList:
    def test_normalizes_by_list_total_and_sorts(self) -> None:
        counts = pd.Series({"b_v": 1, "a_v": 1, "c_v": 2})
        result = script.make_frequency_list(counts)
        assert list(result.columns) == _OUTPUT_COLUMNS
        assert result["verb_construction"].tolist() == ["c_v", "a_v", "b_v"]
        assert result["normalized_verb_construction_frequency"].tolist() == [500_000.0, 250_000.0, 250_000.0]


class TestMain:
    @pytest.fixture
    def token_table(self, tmp_path: Path) -> Path:
        rows = [
            ("run", "v-obj", "text_acad_1990.txt"),
            ("run", "v-obj", "text_acad_2001.txt"),
            ("go", "v-obl[to]", "text_acad_1990.txt"),
            ("go", "v", "text_fic_1990.txt"),
            ("run", "v-obj", "text_fic_1995.txt"),
            ("re-run", "v", "text_fic_1995.txt"),
            ("say", "v-comp", "text_spok_1990.txt"),
            ("say", np.nan, "text_spok_1990.txt"),
            ("run", "v-obj", "text_web_01.txt"),
        ]
        df = _make_df(rows)
        df.insert(2, "sentence", 'A sentence , with "quotes"\nand a newline.')
        path = tmp_path / "cleaned.csv"
        df.to_csv(path, index=False)
        return path

    @pytest.mark.parametrize("fold_every", [1, 16])
    def test_writes_total_and_genre_lists(
        self, token_table: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fold_every: int
    ) -> None:
        monkeypatch.setattr(script, "_FOLD_EVERY", fold_every)  # 1: chunk ごとに累積値へ畳み込む経路も通す
        output_dir = tmp_path / "lists"
        script.main(["--input", str(token_table), "--output-dir", str(output_dir), "--chunksize", "2"])

        written = sorted(p.name for p in output_dir.iterdir())
        assert written == [
            "coca_acad_verb_construction_list.csv",
            "coca_fic_verb_construction_list.csv",
            "coca_full_verb_construction_list.csv",
            "coca_spok_verb_construction_list.csv",
            "coca_web_verb_construction_list.csv",
        ]

        df_in = pd.read_csv(token_table)
        maker = BasicVSFFrequencyTableMaker(min_frequency=None, normalization_unit=1_000_000)
        expected_inputs = {"full": df_in}
        for genre in ["acad", "fic", "spok", "web"]:
            expected_inputs[genre] = df_in[df_in["txt_file"].str.startswith(f"text_{genre}_")]

        for name, df_part in expected_inputs.items():
            result = pd.read_csv(output_dir / f"coca_{name}_verb_construction_list.csv")
            assert list(result.columns) == _OUTPUT_COLUMNS

            expected = (
                maker.make_vsf_frequency_table(df_part["verb"].tolist(), df_part["construction"].tolist())
                .reset_index()
                .set_index("verb_construction")["normalized_verb_construction_frequency"]
            )
            actual = result.set_index("verb_construction")["normalized_verb_construction_frequency"]
            assert actual.index.tolist() == expected.index.tolist()
            np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())
