"""scripts/extract_verb_construction_from_coca/02_clean_token_table.py のテスト（BERT 不使用）"""

from __future__ import annotations

import concurrent.futures
import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import LLMErrorCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
)
from vsf_freq_counter.pipeline.verb_construction_corrector import postprocess_token_table

_SCRIPT_DIR = Path(__file__).parent.parent / "scripts" / "extract_verb_construction_from_coca"
sys.path.insert(0, str(_SCRIPT_DIR))
script = importlib.import_module("02_clean_token_table")

_N_ROWS = 10
_CHUNKSIZE = 3  # 10 行 -> 4 chunks


class _FakeSrl(LLMErrorCorrector):
    def correct(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["is_fixed"] = 0
        for idx in df.index[df["is_correct"] == 0]:
            tok = dict(df.at[idx, "indexed_token"])
            if len(tok) > 1:
                tok.pop(max(tok))
                df.at[idx, "indexed_token"] = tok
                df.at[idx, "is_fixed"] = 1
        return df


def _fake_postprocess(df: pd.DataFrame) -> pd.DataFrame:
    return postprocess_token_table(df, _FakeSrl(), OvertaggedElementRemover())


def _thread_pool() -> concurrent.futures.Executor:
    return concurrent.futures.ThreadPoolExecutor(max_workers=1, initializer=script._init_worker)


@pytest.fixture
def input_csv(tmp_path: Path) -> Path:
    rows = []
    for i in range(_N_ROWS):
        construction = ["v-obj", "v-obl[in]", "v-obj-obj-obj"][i % 3]
        tokens = ["see", "don't", '"quoted"'][: 2 + i % 2]
        rows.append(
            {
                "verb": "see",
                "construction": construction,
                "tokens": str(tokens),
                "token_ids": str(list(range(1, len(tokens) + 1))),
                "sentence": f'I see "it" {i}',
                "sentence_tokens": str(["I", *tokens]),
                "sentence_token_ids": str(list(range(len(tokens) + 1))),
                "txt_file": "a.txt",
            }
        )
    path = tmp_path / "in.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _run(input_csv: Path, out: Path, ckpt: Path, chunksize: int = _CHUNKSIZE, **kw) -> dict:  # type: ignore[no-untyped-def]
    return script.run(
        input_path=input_csv,
        output_path=out,
        checkpoint_path=ckpt,
        chunksize=chunksize,
        num_workers=1,
        postprocess_fn=_fake_postprocess,
        executor_factory=_thread_pool,
        **kw,
    )


def test_full_run(tmp_path: Path, input_csv: Path) -> None:
    out, ckpt = tmp_path / "out.csv", tmp_path / "ckpt.json"
    state = _run(input_csv, out, ckpt)
    assert state["n_done_chunks"] == 4
    assert state["n_rows_out"] == _N_ROWS
    assert state["output_bytes"] == out.stat().st_size
    assert len(pd.read_csv(out)) == _N_ROWS
    assert script._load_checkpoint(ckpt) == state


def test_resume_after_crash_is_byte_identical(
    tmp_path: Path, input_csv: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_out = tmp_path / "expected.csv"
    _run(input_csv, expected_out, tmp_path / "expected_ckpt.json")

    out, ckpt = tmp_path / "out.csv", tmp_path / "ckpt.json"
    real_save = script._save_checkpoint
    calls = {"n": 0}

    def crashing_save(path: Path, state: dict) -> None:
        calls["n"] += 1
        if calls["n"] == 4:  # 初期保存 + 3 chunk 目: 出力を書いた後、チェックポイント更新前に落ちる
            raise RuntimeError("simulated crash")
        real_save(path, state)

    monkeypatch.setattr(script, "_save_checkpoint", crashing_save)
    with pytest.raises(RuntimeError, match="simulated crash"):
        _run(input_csv, out, ckpt)
    assert script._load_checkpoint(ckpt)["n_done_chunks"] == 2
    assert out.stat().st_size > script._load_checkpoint(ckpt)["output_bytes"]  # 未チェックポイントの余剰出力

    monkeypatch.setattr(script, "_save_checkpoint", real_save)
    _run(input_csv, out, ckpt)
    assert out.read_bytes() == expected_out.read_bytes()


def test_chunk_boundary_independent_output(tmp_path: Path, input_csv: Path) -> None:
    _run(input_csv, tmp_path / "a.csv", tmp_path / "a.json", chunksize=3)
    _run(input_csv, tmp_path / "b.csv", tmp_path / "b.json", chunksize=100)
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


def test_resume_chunksize_mismatch_raises(tmp_path: Path, input_csv: Path) -> None:
    out, ckpt = tmp_path / "out.csv", tmp_path / "ckpt.json"
    _run(input_csv, out, ckpt)
    with pytest.raises(RuntimeError, match="chunksize"):
        _run(input_csv, out, ckpt, chunksize=5)


def test_resume_input_size_mismatch_raises(tmp_path: Path, input_csv: Path) -> None:
    out, ckpt = tmp_path / "out.csv", tmp_path / "ckpt.json"
    _run(input_csv, out, ckpt)
    with input_csv.open("a") as f:
        f.write("\n")
    with pytest.raises(RuntimeError, match="input_size"):
        _run(input_csv, out, ckpt)


def test_output_without_checkpoint_raises(tmp_path: Path, input_csv: Path) -> None:
    out = tmp_path / "out.csv"
    out.write_text("stale\n")
    with pytest.raises(RuntimeError, match="without a checkpoint"):
        _run(input_csv, out, tmp_path / "ckpt.json")
    assert out.read_text() == "stale\n"


def test_in_flight_is_bounded(tmp_path: Path, input_csv: Path) -> None:
    """reader を先読みしきらないこと（num_workers * 2 + 1 chunk まで）。"""
    consumed = {"n": 0}
    real_read_csv = pd.read_csv

    def counting_read_csv(*args, **kwargs):  # type: ignore[no-untyped-def]
        for chunk in real_read_csv(*args, **kwargs):
            consumed["n"] += 1
            yield chunk

    max_ahead = {"v": 0}
    processed = {"n": 0}

    def post(df: pd.DataFrame) -> pd.DataFrame:
        processed["n"] += 1
        max_ahead["v"] = max(max_ahead["v"], consumed["n"] - processed["n"])
        return _fake_postprocess(df)

    import unittest.mock as um

    with um.patch.object(script.pd, "read_csv", counting_read_csv):
        script.run(
            input_path=input_csv,
            output_path=tmp_path / "o.csv",
            checkpoint_path=tmp_path / "c.json",
            chunksize=1,  # 10 chunks
            num_workers=1,
            postprocess_fn=post,
            executor_factory=_thread_pool,
        )
    assert max_ahead["v"] <= 2  # 処理中の chunk より先に読まれるのは in-flight 最大 num_workers * 2 個


def test_spawn_process_pool(tmp_path: Path, input_csv: Path) -> None:
    out, ckpt = tmp_path / "out.csv", tmp_path / "ckpt.json"
    script.run(
        input_path=input_csv,
        output_path=out,
        checkpoint_path=ckpt,
        chunksize=_CHUNKSIZE,
        num_workers=2,
        postprocess_fn=_fake_postprocess,
    )
    _run(input_csv, tmp_path / "ref.csv", tmp_path / "ref.json")
    assert out.read_bytes() == (tmp_path / "ref.csv").read_bytes()


def test_fresh_run_crash_in_first_chunk_is_resumable(tmp_path: Path, input_csv: Path) -> None:
    expected_out = tmp_path / "expected.csv"
    _run(input_csv, expected_out, tmp_path / "expected_ckpt.json")

    out, ckpt = tmp_path / "out.csv", tmp_path / "ckpt.json"

    def failing_post(df: pd.DataFrame) -> pd.DataFrame:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        script.run(
            input_path=input_csv,
            output_path=out,
            checkpoint_path=ckpt,
            chunksize=_CHUNKSIZE,
            num_workers=1,
            postprocess_fn=failing_post,
            executor_factory=_thread_pool,
        )
    assert script._load_checkpoint(ckpt)["n_done_chunks"] == 0

    _run(input_csv, out, ckpt)
    assert out.read_bytes() == expected_out.read_bytes()


def test_failure_shuts_executor_down(tmp_path: Path, input_csv: Path) -> None:
    calls: list[dict] = []

    class _RecordingPool(concurrent.futures.ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            calls.append({"wait": wait, "cancel_futures": cancel_futures})
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    def failing_post(df: pd.DataFrame) -> pd.DataFrame:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        script.run(
            input_path=input_csv,
            output_path=tmp_path / "o.csv",
            checkpoint_path=tmp_path / "c.json",
            chunksize=1,
            num_workers=1,
            postprocess_fn=failing_post,
            executor_factory=lambda: _RecordingPool(max_workers=1, initializer=script._init_worker),
        )
    assert {"wait": False, "cancel_futures": True} in calls


def test_resume_accepts_relative_input_path(tmp_path: Path, input_csv: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, ckpt = tmp_path / "out.csv", tmp_path / "ckpt.json"
    _run(input_csv, out, ckpt)
    monkeypatch.chdir(tmp_path)
    state = _run(Path(input_csv.name), out, ckpt)
    assert state["input_path"] == str(input_csv.resolve())
    assert state["n_done_chunks"] == 4


def test_script_import_does_not_load_torch() -> None:
    import subprocess

    code = (
        "import sys, importlib; sys.path.insert(0, r'%s'); importlib.import_module('02_clean_token_table'); "
        "assert 'torch' not in sys.modules and 'spacy' not in sys.modules" % _SCRIPT_DIR
    )
    subprocess.run([sys.executable, "-c", code], check=True)
