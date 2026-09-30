"""scripts/evaluate_list_representativeness/01_calc_correlation.py のテスト"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SCRIPT_DIR = Path(__file__).parent.parent / "scripts" / "evaluate_list_representativeness"
sys.path.insert(0, str(_SCRIPT_DIR))
script = importlib.import_module("01_calc_correlation")

_FREQ_COL = "normalized_verb_construction_frequency"


def _series(values: dict[str, float]) -> pd.Series:
    return pd.Series(values, dtype=float)


class TestLoadFrequencyList:
    def test_reads_list_with_extra_columns(self, tmp_path: Path) -> None:
        path = tmp_path / "sample.csv"
        pd.DataFrame(
            {
                "verb": ["have", "be"],
                "construction": ["v-obj", "v"],
                "verb_construction": ["have_v-obj", "be_v"],
                _FREQ_COL: [600_000.0, 400_000.0],
                "delta_p": [0.3, 0.1],
                "frequency_band": [1000.0, 1000.0],
            }
        ).to_csv(path, index=False)

        result = script.load_frequency_list(path)

        assert result.to_dict() == {"have_v-obj": 600_000.0, "be_v": 400_000.0}

    def test_reads_two_column_list(self, tmp_path: Path) -> None:
        path = tmp_path / "full.csv"
        pd.DataFrame({"verb_construction": ["have_v-obj"], _FREQ_COL: [1_000_000.0]}).to_csv(path, index=False)

        result = script.load_frequency_list(path)

        assert result.to_dict() == {"have_v-obj": 1_000_000.0}

    def test_lowercases_and_merges(self, tmp_path: Path) -> None:
        path = tmp_path / "sample.csv"
        pd.DataFrame(
            {"verb_construction": ["give_v-obj-PP", "give_v-obj-pp", "be_v"], _FREQ_COL: [100.0, 200.0, 700.0]}
        ).to_csv(path, index=False)

        result = script.load_frequency_list(path)

        assert result.to_dict() == {"give_v-obj-pp": 300.0, "be_v": 700.0}


class TestCorrelate:
    def test_matches_corrcoef_on_log1p(self) -> None:
        sample = _series({"a": 10.0, "b": 200.0, "c": 3.0, "d": 50.0})
        full = _series({"a": 12.0, "b": 150.0, "c": 5.0, "d": 70.0})

        stats, merged = script.correlate(sample, full)

        expected = np.corrcoef(np.log1p([10, 200, 3, 50]), np.log1p([12, 150, 5, 70]))[0, 1]
        assert stats["pearson_r"] == pytest.approx(expected)
        assert stats["spearman_rho"] == pytest.approx(1.0)
        assert len(merged) == 4

    def test_uses_only_common_types(self) -> None:
        sample = _series({"a": 10.0, "b": 200.0, "c": 3.0, "only_sample": 1.0})
        full = _series({"a": 12.0, "b": 150.0, "c": 5.0, "only_full": 9.0})
        sample_changed = _series({"a": 10.0, "b": 200.0, "c": 3.0, "only_sample": 99_999.0})
        full_changed = _series({"a": 12.0, "b": 150.0, "c": 5.0, "only_full": 0.5, "x": 1.0})

        stats, _ = script.correlate(sample, full)
        stats_changed, _ = script.correlate(sample_changed, full_changed)

        assert stats["pearson_r"] == pytest.approx(stats_changed["pearson_r"])
        assert stats["n_common"] == 3

    def test_counts_and_coverage(self) -> None:
        sample = _series({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
        full = _series({"a": 1.0, "b": 2.0, "c": 4.0, "e": 5.0, "f": 6.0})

        stats, _ = script.correlate(sample, full)

        assert stats["n_sample"] == 4
        assert stats["n_full"] == 5
        assert stats["n_common"] == 3
        assert stats["sample_coverage"] == pytest.approx(0.75)

    def test_aligns_common_types_regardless_of_order(self) -> None:
        sample = _series({"a": 10.0, "b": 200.0, "c": 3.0, "d": 50.0})
        full = _series({"d": 70.0, "only_full": 1.0, "c": 5.0, "a": 12.0, "b": 150.0})

        stats, merged = script.correlate(sample, full)

        expected = np.corrcoef(np.log1p([10, 200, 3, 50]), np.log1p([12, 150, 5, 70]))[0, 1]
        assert stats["pearson_r"] == pytest.approx(expected)
        row = merged.set_index("verb_construction").loc["c"]
        assert row["log_sample"] == pytest.approx(np.log1p(3.0))
        assert row["log_full"] == pytest.approx(np.log1p(5.0))

    def test_raises_on_too_few_common_types(self) -> None:
        with pytest.raises(ValueError):
            script.correlate(_series({"a": 1.0, "b": 2.0}), _series({"a": 1.0, "b": 3.0}))


class TestMain:
    def test_end_to_end(self, tmp_path: Path) -> None:
        sample_dir = tmp_path / "sample"
        full_dir = tmp_path / "full"
        output_dir = tmp_path / "out"
        sample_dir.mkdir()
        full_dir.mkdir()

        # ペアごとに型数を変え (3 + i 種)、full にだけ 1 種多く入れて、ペアの取り違えや sample/full の逆転を検出する
        labels = ["full", *script.GENRES]
        vcs = [f"verb{i}_v-obj" for i in range(len(labels) + 3)]
        sample_names = ["coca_sample"] + [f"text_{g}" for g in script.GENRES]
        full_names = ["coca_full"] + [f"coca_{g}" for g in script.GENRES]
        for i, (sample_name, full_name) in enumerate(zip(sample_names, full_names, strict=True)):
            n = 3 + i
            pd.DataFrame(
                {
                    "verb_construction": vcs[:n],
                    _FREQ_COL: [100.0 * (k + 1) for k in range(n)],
                    "delta_p": 0.0,
                    "frequency_band": 1000.0,
                }
            ).to_csv(sample_dir / f"{sample_name}_verb_construction_list.csv", index=False)
            pd.DataFrame(
                {"verb_construction": vcs[: n + 1], _FREQ_COL: [90.0 * (k + 1) + 5 * (k % 2) for k in range(n + 1)]}
            ).to_csv(full_dir / f"{full_name}_verb_construction_list.csv", index=False)

        script.main(["--sample-dir", str(sample_dir), "--full-dir", str(full_dir), "--output-dir", str(output_dir)])

        result = pd.read_csv(output_dir / "correlation.csv")
        assert list(result.columns) == script.RESULT_COLUMNS
        assert result["label"].tolist() == labels
        expected_n = [3 + i for i in range(len(labels))]
        assert result["n_sample"].tolist() == expected_n
        assert result["n_common"].tolist() == expected_n
        assert result["n_full"].tolist() == [n + 1 for n in expected_n]
        assert (result["sample_coverage"] == 1.0).all()
        assert result["pearson_r"].between(0.9, 1).all()
        scatter_files = sorted(p.name for p in (output_dir / "scatter").glob("*.html"))
        assert scatter_files == sorted(f"{label}.html" for label in labels)
        assert "Pearson r" in (output_dir / "scatter" / "full.html").read_text()

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        (tmp_path / "sample").mkdir()
        (tmp_path / "full").mkdir()

        with pytest.raises(FileNotFoundError):
            script.main(
                [
                    "--sample-dir",
                    str(tmp_path / "sample"),
                    "--full-dir",
                    str(tmp_path / "full"),
                    "--output-dir",
                    str(tmp_path / "out"),
                ]
            )
