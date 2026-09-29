"""scripts/compare_cleaning_methods/ の番号付きスクリプト群（01〜05）の smoke テスト。

小規模なフィクスチャで実際のスクリプトチェーンを順に実行し
(``02_prepare_splits`` → ``04_tune_pmi_threshold`` → ``03_run_method``（pmi/verbnet/srl/llm を
eval に適用）→ ``05_evaluate``）、各成果物が生成され、比較表に4手法の指標が並ぶことを確認する。
``01_build_pmi_table`` もチェーンの一部として実行する（フィクスチャが軽量なため）。

SRL と LLM は重い/ネットワーク依存のコンポーネントをモックする:
- SRL: ``llm_error_corrector._build_pipeline``（HuggingFace の token-classification パイプライン
  構築）を patch し、実モデルをロードしない（`tests/test_cleaning_pipeline_integration.py` と同じ
  方式）。
- LLM: ``03_run_method`` の ``check_ollama``（疎通確認）を no-op に monkeypatch し、``httpx.post``
  （Ollama 検出・訂正の HTTP 呼び出し）を偽レスポンスに patch する（`tests/test_cleaning_pipeline_integration.py`
  と同じ方式）。
- VerbNet: `nltk.data.find` / `nltk.corpus.verbnet` / `nltk.corpus.framenet` をモックする
  （`tests/test_verbnet_framenet_obl_corrector.py` と同じ方式）。

いずれも `build_pipeline()` 自体は実物を使い、スクリプト（03/04/05）の配線・成果物出力を
実際のパイプライン実行を通して検証する。パイプライン内部コンポーネントの詳細なユニット
テストは他のテストファイルが担うため、ここでは重複させない。
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
from json import dumps as _json_dumps
from json import loads as _json_loads
from pathlib import Path
from unittest.mock import MagicMock

import nltk
import nltk.corpus
import pandas as pd
import pytest

import vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector as llm_error_corrector_module
from vsf_freq_counter.evaluation.construction_metrics import compute_report
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import _build_token_char_spans

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "compare_cleaning_methods"


def _load_module(name: str, filename: str):  # type: ignore[no-untyped-def]
    path = _SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_build_pmi_table_module = _load_module("compare_cleaning_methods_smoke_01", "01_build_pmi_table.py")
_prepare_splits_module = _load_module("compare_cleaning_methods_smoke_02", "02_prepare_splits.py")
_run_method_module = _load_module("compare_cleaning_methods_smoke_03", "03_run_method.py")
_tune_threshold_module = _load_module("compare_cleaning_methods_smoke_04", "04_tune_pmi_threshold.py")
_evaluate_module = _load_module("compare_cleaning_methods_smoke_05", "05_evaluate.py")


# --------------------------------------------------------------------------- #
# 共通フィクスチャ
# --------------------------------------------------------------------------- #

_SPLIT_INPUT_COLUMNS = [
    "verb",
    "construction",
    "tokens",
    "token_ids",
    "sentence",
    "sentence_tokens",
    "sentence_token_ids",
    "txt_file",
]


def _row(
    verb: str,
    construction: str,
    tokens: str,
    token_ids: str,
    sentence: str,
    sentence_tokens: str,
    sentence_token_ids: str,
    txt_file: str,
) -> dict:
    return {
        "verb": verb,
        "construction": construction,
        "tokens": tokens,
        "token_ids": token_ids,
        "sentence": sentence,
        "sentence_tokens": sentence_tokens,
        "sentence_token_ids": sentence_token_ids,
        "txt_file": txt_file,
    }


def _make_input_sample() -> pd.DataFrame:
    """6行の全サンプル。行0-1が val、行2-5が eval に割り当てられる。

    - 行0 (rely/v-obl[on]) と行1 (depend/v-obl[on]) は val: PMI 閾値探索用。
      GT は行0が obl 除去 (rely-on は疑わしい)、行1が obl 保持 (depend-on は正当)。
    - 行2 (rely/v-obl[on]) は行0 と同じ (verb, construction) だが文が異なる eval 行:
      PMI テーブルは (verb, preposition) 単位なので、行0 から学習した PMI がそのまま
      使われることを確認する。GT は obl 除去。
    - 行3 (agree/v-obl[with]) は PMI テーブルに存在しない (verb, preposition) の obl。
      GT は obl 保持 (正当な obl)。
    - 行4 (talk/v-obl[about]) も PMI テーブルに存在しない。GT は obl 除去 (疑わしい obl)。
    - 行5 (propose/v-obj) は obl を含まない行。GT は不変。
    """
    return pd.DataFrame(
        [
            _row(
                "rely",
                "v-obl[on]",
                "['rely', 'on']",
                "[1, 2]",
                "They rely on him.",
                "['They', 'rely', 'on', 'him', '.']",
                "[0, 1, 2, 3, 4]",
                "text_fic.txt",
            ),
            _row(
                "depend",
                "v-obl[on]",
                "['depend', 'on']",
                "[1, 2]",
                "It depends on luck.",
                "['It', 'depends', 'on', 'luck', '.']",
                "[0, 1, 2, 3, 4]",
                "text_web.txt",
            ),
            _row(
                "rely",
                "v-obl[on]",
                "['rely', 'on']",
                "[1, 2]",
                "She relies on cash.",
                "['She', 'relies', 'on', 'cash', '.']",
                "[0, 1, 2, 3, 4]",
                "text_news.txt",
            ),
            _row(
                "agree",
                "v-obl[with]",
                "['agree', 'with']",
                "[1, 2]",
                "I agree with you.",
                "['I', 'agree', 'with', 'you', '.']",
                "[0, 1, 2, 3, 4]",
                "text_blog.txt",
            ),
            _row(
                "talk",
                "v-obl[about]",
                "['talk', 'about']",
                "[1, 2]",
                "They talk about it.",
                "['They', 'talk', 'about', 'it', '.']",
                "[0, 1, 2, 3, 4]",
                "text_fic2.txt",
            ),
            _row(
                "propose",
                "v-obj",
                "['propose', 'plan']",
                "[1, 2]",
                "They propose a plan.",
                "['They', 'propose', 'a', 'plan', '.']",
                "[0, 1, 2, 3, 4]",
                "text_web2.txt",
            ),
        ],
        columns=_SPLIT_INPUT_COLUMNS,
    )


def _make_ground_truth() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "_row_idx": [0, 1, 2, 3, 4, 5],
            "construction": ["v", "v-obl[on]", "v", "v-obl[with]", "v", "v-obj"],
        }
    )


def _make_pmi_token_table() -> pd.DataFrame:
    """01 に通す極小トークンテーブル。手計算 PMI (test_compare_cleaning_methods_01 と同じ形):

    rely: 3x v-obl[on], 1x v-obj (verb_freq=4) / depend: 2x v-obl[on] (verb_freq=2)
    N=6, f(on)=3+2=5
    PMI(rely,on)  = log2(3*6/(4*5)) = log2(0.9)  ≈ -0.152  (< 0 -> 閾値0で除去される)
    PMI(depend,on)= log2(2*6/(2*5)) = log2(1.2)  ≈  0.263  (>= 0 -> 閾値0で保持される)

    agree/with, talk/about はこのトークンテーブルに一切登場しない
    -> PMI テーブルに参照不可 (kept) の実例として使う。
    """
    return pd.DataFrame(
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
        }
    )


def _write_fixture_files(tmp_path: Path) -> dict[str, Path]:
    sample = _make_input_sample()
    val_input = sample.iloc[[0, 1]].reset_index(drop=True)
    eval_input = sample.iloc[[2, 3, 4, 5]].reset_index(drop=True)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "val_input": raw_dir / "val_input.csv",
        "eval_input": raw_dir / "eval_input.csv",
        "input_sample": raw_dir / "input_sample.csv",
        "ground_truth": raw_dir / "manual_annotation.csv",
        "token_table": raw_dir / "coca_sample_uncleaned_token_table.csv",
    }

    val_input.to_csv(paths["val_input"], index=False)
    eval_input.to_csv(paths["eval_input"], index=False)
    sample.to_csv(paths["input_sample"], index=False)
    _make_ground_truth().to_csv(paths["ground_truth"], index=False)
    _make_pmi_token_table().to_csv(paths["token_table"], index=False)

    return paths


# --------------------------------------------------------------------------- #
# VerbNet / FrameNet モック (tests/test_verbnet_framenet_obl_corrector.py と同じ方式)
# --------------------------------------------------------------------------- #


class _FakeVerbNetElement:
    def __init__(self, children: dict[str, list["_FakeVerbNetElement"]], attrib: dict[str, str] | None = None) -> None:
        self._children = children
        self.attrib = attrib or {}

    def findall(self, path: str) -> list["_FakeVerbNetElement"]:
        return self._children.get(path, [])


def _make_prep_element(value: str) -> _FakeVerbNetElement:
    return _FakeVerbNetElement(children={}, attrib={"value": value})


def _make_frame(preps: list[str]) -> _FakeVerbNetElement:
    return _FakeVerbNetElement(children={"SYNTAX/PREP": [_make_prep_element(v) for v in preps]})


def _make_vnclass(frames: list[_FakeVerbNetElement]) -> _FakeVerbNetElement:
    return _FakeVerbNetElement(children={"FRAMES/FRAME": frames})


class _FakeVerbNetReader:
    """rely-on のみ core と判定するモック VerbNet リーダー (agree/talk は該当クラス無し)。"""

    def __init__(self, classes_by_lemma: dict[str, list[_FakeVerbNetElement]]) -> None:
        self._classes_by_lemma = classes_by_lemma

    def classids(self, lemma: str) -> list[str]:
        if lemma not in self._classes_by_lemma:
            return []
        return [f"{lemma}-{i}" for i in range(len(self._classes_by_lemma[lemma]))]

    def vnclass(self, cid: str) -> _FakeVerbNetElement:
        lemma, idx_str = cid.rsplit("-", 1)
        return self._classes_by_lemma[lemma][int(idx_str)]


class _FakeFrameNetReader:
    """どの動詞にも LU が無いモック FrameNet リーダー (常に core 判定なし)。"""

    def lus(self, pattern: str) -> list[object]:
        return []


def _patch_verbnet_corpora(monkeypatch: pytest.MonkeyPatch) -> None:
    vn_reader = _FakeVerbNetReader(classes_by_lemma={"rely": [_make_vnclass([_make_frame(["on"])])]})
    fn_reader = _FakeFrameNetReader()
    monkeypatch.setattr(nltk.data, "find", lambda name: None)
    monkeypatch.setattr(nltk.corpus, "verbnet", vn_reader)
    monkeypatch.setattr(nltk.corpus, "framenet", fn_reader)


# --------------------------------------------------------------------------- #
# SRL モック: BertSrlCorrector の実モデルロード (`_build_pipeline`) だけを置き換える。
# すべてのトークンを ARG0 として返し、SRL 単独では何も除去しない (= 変化なし) ようにする。
# --------------------------------------------------------------------------- #


def _keep_all_entities(indexed_sentence_token: dict[int, str], verb_idx: int) -> list[dict]:
    spans = _build_token_char_spans(indexed_sentence_token, verb_idx)
    return [
        {"entity_group": "ARG0", "word": indexed_sentence_token[idx], "start": start, "end": end}
        for idx, start, end in spans
    ]


def _make_srl_fake_pipe() -> MagicMock:
    # eval の obl 行は rely(idx2) -> agree(idx3) -> talk(idx4) の順で is_correct=0 になる
    # (propose(idx5) は obl を含まないため SRL には渡されない)。
    entities_rely = _keep_all_entities({0: "She", 1: "relies", 2: "on", 3: "cash", 4: "."}, verb_idx=1)
    entities_agree = _keep_all_entities({0: "I", 1: "agree", 2: "with", 3: "you", 4: "."}, verb_idx=1)
    entities_talk = _keep_all_entities({0: "They", 1: "talk", 2: "about", 3: "it", 4: "."}, verb_idx=1)
    return MagicMock(return_value=[entities_rely, entities_agree, entities_talk])


# --------------------------------------------------------------------------- #
# LLM モック: check_ollama を no-op に、httpx.post を偽の Ollama チャット応答に置き換える。
# 検出リクエスト (row_id 無し) には全行 is_correct=1、訂正リクエスト (row_id 有り) には
# construction/indexed_token をそのまま返す (= 変化なし) ようにする。
# --------------------------------------------------------------------------- #


def _fake_ollama_post(url, *, json: dict, timeout: float):  # type: ignore[no-untyped-def]
    # `json` はこの httpx.post(..., json=payload, ...) 呼び出し規約に合わせた引数名なので、
    # 標準ライブラリの json モジュールは _json_loads/_json_dumps という別名で使う。
    messages = json["messages"]
    user_payload = _json_loads(messages[1]["content"])

    if user_payload and "row_id" in user_payload[0]:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["row_id", "construction", "indexed_token"])
        for row in user_payload:
            writer.writerow([row["row_id"], row["construction"], row["indexed_token"]])
        content = buf.getvalue()
    else:
        content = _json_dumps({"results": [1] * len(user_payload)})

    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"message": {"content": content}}
    return response


# --------------------------------------------------------------------------- #
# フルチェーン smoke テスト
# --------------------------------------------------------------------------- #


class TestFullScriptChainSmoke:
    def test_full_chain_produces_all_artifacts_and_valid_comparison_table(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = _write_fixture_files(tmp_path)

        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        splits_dir = tmp_path / "splits"
        pmi_threshold_dir = tmp_path / "pmi_threshold"
        predictions_dir = tmp_path / "predictions"
        eval_output_dir = tmp_path / "eval_out"

        # --- 01: PMI テーブル作成 (軽量なので実行する) ---
        _build_pmi_table_module.main(["--token-table", str(paths["token_table"]), "--output", str(pmi_table_path)])
        assert pmi_table_path.is_file()
        pmi_table_df = pd.read_csv(pmi_table_path)
        assert set(zip(pmi_table_df["verb"], pmi_table_df["preposition"])) == {("rely", "on"), ("depend", "on")}

        # --- 02: split 作成 ---
        _prepare_splits_module.main(
            [
                "--val-input",
                str(paths["val_input"]),
                "--eval-input",
                str(paths["eval_input"]),
                "--input-sample",
                str(paths["input_sample"]),
                "--ground-truth",
                str(paths["ground_truth"]),
                "--output-dir",
                str(splits_dir),
            ]
        )
        for name in ("val_input.csv", "val_gt.csv", "eval_input.csv", "eval_gt.csv"):
            assert (splits_dir / name).is_file(), f"missing {name}"

        val_gt = pd.read_csv(splits_dir / "val_gt.csv")
        eval_gt = pd.read_csv(splits_dir / "eval_gt.csv")
        assert len(val_gt) == 2
        assert len(eval_gt) == 4
        assert eval_gt["gt_construction"].tolist() == ["v", "v-obl[with]", "v", "v-obj"]

        # --- 04: val で PMI 閾値探索 ---
        _tune_threshold_module.main(
            [
                "--min",
                "-1.0",
                "--max",
                "1.0",
                "--step",
                "0.5",
                "--pmi-table",
                str(pmi_table_path),
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(pmi_threshold_dir),
            ]
        )
        assert (pmi_threshold_dir / "val_sweep.csv").is_file()
        assert (pmi_threshold_dir / "selected_threshold.json").is_file()

        sweep = pd.read_csv(pmi_threshold_dir / "val_sweep.csv")
        assert len(sweep) == 5  # -1.0, -0.5, 0.0, 0.5, 1.0

        selected = json.loads((pmi_threshold_dir / "selected_threshold.json").read_text())
        # rely(pmi≈-0.152)/depend(pmi≈0.263) を分ける唯一の最適閾値は 0.0
        # (rely 除去 -> GT 'v' に一致、depend 保持 -> GT 'v-obl[on]' に一致で val 完全一致)。
        assert selected["threshold"] == pytest.approx(0.0)
        assert selected["weighted_f1"] == pytest.approx(1.0)
        assert selected["n_tied"] == 1

        # --- 03: 4手法を eval に適用 ---
        # pmi: --threshold を渡さず selected_threshold.json を使わせる。
        _run_method_module.main(
            [
                "--method",
                "pmi",
                "--split",
                "eval",
                "--pmi-table",
                str(pmi_table_path),
                "--splits-dir",
                str(splits_dir),
                "--selected-threshold",
                str(pmi_threshold_dir / "selected_threshold.json"),
                "--output-dir",
                str(predictions_dir),
            ]
        )

        # verbnet: nltk コーパスをモックする。
        _patch_verbnet_corpora(monkeypatch)
        _run_method_module.main(
            [
                "--method",
                "verbnet",
                "--split",
                "eval",
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(predictions_dir),
            ]
        )

        # srl: BertSrlCorrector の実モデルロードだけを置き換える。
        monkeypatch.setattr(
            llm_error_corrector_module, "_build_pipeline", MagicMock(return_value=_make_srl_fake_pipe())
        )
        _run_method_module.main(
            [
                "--method",
                "srl",
                "--split",
                "eval",
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(predictions_dir),
            ]
        )

        # llm: 疎通確認を no-op にし、Ollama への HTTP 呼び出しを偽応答に置き換える。
        monkeypatch.setattr(_run_method_module, "check_ollama", MagicMock(return_value=None))
        monkeypatch.setattr("httpx.post", _fake_ollama_post)
        _run_method_module.main(
            [
                "--method",
                "llm",
                "--split",
                "eval",
                "--splits-dir",
                str(splits_dir),
                "--output-dir",
                str(predictions_dir),
            ]
        )

        for method in ("pmi", "verbnet", "srl", "llm"):
            csv_path = predictions_dir / f"{method}_eval.csv"
            conditions_path = predictions_dir / f"{method}_eval_conditions.json"
            assert csv_path.is_file(), f"missing predictions for {method}"
            assert conditions_path.is_file(), f"missing conditions for {method}"
            pred = pd.read_csv(csv_path)
            assert len(pred) == 4
            assert pred["sentence"].tolist() == pd.read_csv(splits_dir / "eval_input.csv")["sentence"].tolist()

        # 手法ごとの実際の予測内容 (verb -> construction) を確認する。
        def _by_verb(method: str) -> dict[str, str]:
            df = pd.read_csv(predictions_dir / f"{method}_eval.csv")
            return dict(zip(df["verb"], df["construction"]))

        pmi_preds = _by_verb("pmi")
        # rely-on: pmi≈-0.152 < 閾値0.0 -> 除去。agree-with/talk-about: テーブルに無い -> 保持。
        assert pmi_preds == {
            "rely": "v",
            "agree": "v-obl[with]",
            "talk": "v-obl[about]",
            "propose": "v-obj",
        }

        verbnet_preds = _by_verb("verbnet")
        # rely-on は VerbNet で core -> 保持。agree/talk は該当なし -> 除去。
        assert verbnet_preds == {
            "rely": "v-obl[on]",
            "agree": "v",
            "talk": "v",
            "propose": "v-obj",
        }

        srl_preds = _by_verb("srl")
        # 全トークンを ARG0 として返すモックのため SRL 単独では何も変化しない。
        assert srl_preds == {
            "rely": "v-obl[on]",
            "agree": "v-obl[with]",
            "talk": "v-obl[about]",
            "propose": "v-obj",
        }

        llm_preds = _by_verb("llm")
        # 訂正応答が construction/indexed_token をそのまま返すため LLM 単独では変化しない。
        assert llm_preds == {
            "rely": "v-obl[on]",
            "agree": "v-obl[with]",
            "talk": "v-obl[about]",
            "propose": "v-obj",
        }

        # pmi の coverage: obl 行3件 (rely/agree/talk) のうち rely のみテーブルに参照可能。
        pmi_conditions = json.loads((predictions_dir / "pmi_eval_conditions.json").read_text())
        assert pmi_conditions["coverage"]["n_obl_rows"] == 3
        assert pmi_conditions["coverage"]["n_rows_all_resolved"] == 1
        assert pmi_conditions["coverage"]["n_rows_with_unresolved"] == 2

        # --- 05: eval 予測を評価し比較表を作る ---
        results_dir, comparison_csv_path, comparison_md_path = _evaluate_module.evaluate(
            ["pmi", "verbnet", "srl", "llm"],
            splits_dir=splits_dir,
            predictions_dir=predictions_dir,
            output_dir=eval_output_dir,
        )

        assert results_dir.is_dir()
        assert comparison_csv_path.is_file()
        assert comparison_md_path.is_file()

        for method in ("pmi", "verbnet", "srl", "llm"):
            assert (results_dir / f"{method}_eval_results.csv").is_file()
            assert (results_dir / f"{method}_eval_metrics.json").is_file()

        comparison = pd.read_csv(comparison_csv_path)
        assert comparison["method"].tolist() == ["pmi", "verbnet", "srl", "llm"]

        metric_columns = [
            "all_accuracy",
            "all_weighted_precision",
            "all_weighted_recall",
            "all_weighted_f1",
            "obl_accuracy",
            "obl_weighted_precision",
            "obl_weighted_recall",
            "obl_weighted_f1",
        ]
        for column in metric_columns:
            assert column in comparison.columns
            values = comparison[column].tolist()
            assert len(values) == 4
            for value in values:
                assert 0.0 <= float(value) <= 1.0, f"{column}={value} out of [0, 1]"

        # 全手法で行数は同一 (eval 4行、obl 部分集合 3行) のはず。
        assert (comparison["all_n_rows"] == 4).all()
        assert (comparison["obl_n_rows"] == 3).all()

        markdown = comparison_md_path.read_text()
        for method in ("pmi", "verbnet", "srl", "llm"):
            assert method in markdown
        assert "weighted F1" in markdown or "weighted_f1" in markdown

        # pmi の指標値を、同じ実評価関数 (compute_report) を使って独立に検算する
        # (pmi_preds は上で確認済みの実際の予測なので、これは実際の出力の再検算になる)。
        eval_input_constructions = pd.Series(["v-obl[on]", "v-obl[with]", "v-obl[about]", "v-obj"])
        pmi_output_constructions = pd.Series(
            [pmi_preds["rely"], pmi_preds["agree"], pmi_preds["talk"], pmi_preds["propose"]]
        )
        gt_constructions = pd.Series(eval_gt["gt_construction"].tolist())
        expected_pmi_report = compute_report(eval_input_constructions, pmi_output_constructions, gt_constructions)

        pmi_metrics = json.loads((results_dir / "pmi_eval_metrics.json").read_text())
        assert pmi_metrics["all_rows"]["n_rows"] == 4
        assert pmi_metrics["all_rows"]["accuracy"] == pytest.approx(expected_pmi_report.all_rows.accuracy)
        assert pmi_metrics["all_rows"]["weighted_precision"] == pytest.approx(
            expected_pmi_report.all_rows.weighted_precision
        )
        assert pmi_metrics["all_rows"]["weighted_recall"] == pytest.approx(
            expected_pmi_report.all_rows.weighted_recall
        )
        assert pmi_metrics["all_rows"]["weighted_f1"] == pytest.approx(expected_pmi_report.all_rows.weighted_f1)
        # 3/4 正解 (rely, agree, propose 一致; talk 不一致) になるはず。
        assert pmi_metrics["all_rows"]["accuracy"] == pytest.approx(0.75)
        assert pmi_metrics["obl_rows"]["n_rows"] == 3
        assert pmi_metrics["obl_rows"]["accuracy"] == pytest.approx(expected_pmi_report.obl_rows.accuracy)
        assert pmi_metrics["obl_rows"]["weighted_f1"] == pytest.approx(expected_pmi_report.obl_rows.weighted_f1)

        # 行単位結果 CSV の is_match も確認する。
        pmi_results = pd.read_csv(results_dir / "pmi_eval_results.csv")
        by_verb_match = dict(zip(pmi_results["verb"], pmi_results["is_match"]))
        assert by_verb_match == {"rely": 1, "agree": 1, "talk": 0, "propose": 1}


# --------------------------------------------------------------------------- #
# 異常系: PMI の閾値が未確定のまま eval に適用しようとすると停止する
# --------------------------------------------------------------------------- #


class TestPmiWithoutThresholdStops:
    def test_pmi_on_eval_without_threshold_or_selected_threshold_stops_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        paths = _write_fixture_files(tmp_path)

        pmi_table_path = tmp_path / "pmi" / "verb_preposition_pmi.csv"
        splits_dir = tmp_path / "splits"
        predictions_dir = tmp_path / "predictions"
        # 04_tune_pmi_threshold.py を一度も実行しないため selected_threshold.json は存在しない。
        selected_threshold_path = tmp_path / "pmi_threshold" / "selected_threshold.json"

        _build_pmi_table_module.main(["--token-table", str(paths["token_table"]), "--output", str(pmi_table_path)])
        _prepare_splits_module.main(
            [
                "--val-input",
                str(paths["val_input"]),
                "--eval-input",
                str(paths["eval_input"]),
                "--input-sample",
                str(paths["input_sample"]),
                "--ground-truth",
                str(paths["ground_truth"]),
                "--output-dir",
                str(splits_dir),
            ]
        )
        assert not selected_threshold_path.exists()

        with pytest.raises((FileNotFoundError, ValueError)):
            _run_method_module.main(
                [
                    "--method",
                    "pmi",
                    "--split",
                    "eval",
                    "--pmi-table",
                    str(pmi_table_path),
                    "--splits-dir",
                    str(splits_dir),
                    "--selected-threshold",
                    str(selected_threshold_path),
                    "--output-dir",
                    str(predictions_dir),
                ]
            )

        assert not (predictions_dir / "pmi_eval.csv").exists()
        assert not (predictions_dir / "pmi_eval_conditions.json").exists()
