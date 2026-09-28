"""手法名（pmi / verbnet / srl / llm）から比較用の検証パイプラインを組み立てるファクトリ。

`build_pipeline()` は、設計で定めた構成表（ホワイトリスト検出 → エラー検出 → 各手法固有の
corrector → 過剰タグ除去）に従って `BasicVerbConstructionCorrector` を組み立てる。各手法の
コンポーネントは pmi/verbnet/srl では「obl を対象とするホワイトリスト検出 → 疑似 LLM 検出 →
各手法の corrector → 過剰タグ除去」、llm では「ホワイトリスト検出 → Ollama 検出 → Ollama
訂正 → 過剰タグ除去」という共通の順序で構成される（`BasicVerbConstructionCorrector` の
コンストラクタ引数の並びとは独立に、`main()`（`verb_construction_corrector.py`）や
`02_clean_token_table.py` と同じ組み立て方を踏襲する）。

`check_ollama()` は Ollama サーバへの疎通確認のみを行う独立したユーティリティで、
`build_pipeline()` からは呼び出されない（呼び出し側が必要に応じて事前に呼ぶ）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import httpx

from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    BertSrlCorrector,
    LLMErrorCorrector,
    OllamaCorrectionConfig,
    OllamaLLMErrorCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    LLMErrorDetector,
    OllamaDetectionConfig,
    OllamaLLMErrorDetector,
    PseudoLLMErrorDetector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.obl_filter_corrector import (
    PmiOblCorrector,
    VerbNetFrameNetOblCorrector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistOblRuleBasedDetector,
)
from vsf_freq_counter.pipeline.verb_construction_corrector import BasicVerbConstructionCorrector

#: 比較対象の手法名。
Method = Literal["pmi", "verbnet", "srl", "llm"]

_METHODS: frozenset[str] = frozenset({"pmi", "verbnet", "srl", "llm"})


@dataclass(frozen=True)
class PipelineOptions:
    """`build_pipeline()` に渡す手法固有の設定をまとめたオプション。

    各フィールドは対応する手法でのみ使用され、それ以外の手法では無視される。

    Attributes:
        pmi_table: `method="pmi"` で使用する (動詞, 前置詞) をキー、PMI を値とするマッピング。
        pmi_threshold: `method="pmi"` で使用する PMI 閾値（この値未満の obl を除去する）。
        srl_config: `method="srl"` で使用する `BertSrlCorrector` の設定。
        detection_config: `method="llm"` で使用する `OllamaLLMErrorDetector` の設定。
        correction_config: `method="llm"` で使用する `OllamaLLMErrorCorrector` の設定。
    """

    pmi_table: Mapping[tuple[str, str], float] | None = None
    pmi_threshold: float | None = None
    srl_config: BertSrlConfig = field(default_factory=BertSrlConfig)
    detection_config: OllamaDetectionConfig = field(default_factory=OllamaDetectionConfig)
    correction_config: OllamaCorrectionConfig = field(default_factory=OllamaCorrectionConfig)


def build_pipeline(method: Method, options: PipelineOptions) -> BasicVerbConstructionCorrector:
    """手法名に応じた構成の `BasicVerbConstructionCorrector` を組み立てる。

    構成表:
        - pmi / verbnet / srl: WhitelistOblRuleBasedDetector → PseudoLLMErrorDetector →
          （PmiOblCorrector / VerbNetFrameNetOblCorrector / BertSrlCorrector）→
          OvertaggedElementRemover
        - llm: WhitelistOblRuleBasedDetector → OllamaLLMErrorDetector → OllamaLLMErrorCorrector →
          OvertaggedElementRemover

    過剰タグ除去（`OvertaggedElementRemover`）はどの手法でも引数なしの同一設定で使用する。

    重いコンポーネント（`BertSrlCorrector` は SRL モデルのロード、`VerbNetFrameNetOblCorrector`
    は nltk コーパスの参照、`OllamaLLMErrorDetector`/`OllamaLLMErrorCorrector` はプロンプト
    ファイルの読み込み）は、対応する `method` が選ばれたときにのみ構築される。

    Args:
        method: 組み立てるパイプラインの手法名（"pmi" / "verbnet" / "srl" / "llm"）。
        options: 手法固有の設定をまとめた `PipelineOptions`。

    Returns:
        構成済みの `BasicVerbConstructionCorrector`。

    Raises:
        ValueError: `method` が未知の値の場合。`method="pmi"` で `pmi_table` または
            `pmi_threshold` が `None` の場合。
    """
    llm_error_detector: LLMErrorDetector
    llm_error_corrector: LLMErrorCorrector

    if method == "pmi":
        if options.pmi_table is None or options.pmi_threshold is None:
            raise ValueError("method='pmi' には pmi_table と pmi_threshold の両方の指定が必要です。")
        llm_error_detector = PseudoLLMErrorDetector()
        llm_error_corrector = PmiOblCorrector(pmi_table=options.pmi_table, threshold=options.pmi_threshold)
    elif method == "verbnet":
        llm_error_detector = PseudoLLMErrorDetector()
        llm_error_corrector = VerbNetFrameNetOblCorrector()
    elif method == "srl":
        llm_error_detector = PseudoLLMErrorDetector()
        llm_error_corrector = BertSrlCorrector(options.srl_config)
    elif method == "llm":
        llm_error_detector = OllamaLLMErrorDetector(options.detection_config)
        llm_error_corrector = OllamaLLMErrorCorrector(options.correction_config)
    else:
        raise ValueError(f"Unknown method: {method!r}. Expected one of {sorted(_METHODS)}.")

    return BasicVerbConstructionCorrector(
        rule_based_detector=WhitelistOblRuleBasedDetector(),
        rule_based_corrector=OvertaggedElementRemover(),
        llm_error_detector=llm_error_detector,
        llm_error_corrector=llm_error_corrector,
    )


def check_ollama(url: str, timeout: float = 5.0) -> None:
    """Ollama サーバへの疎通を確認する。

    `{url}/api/tags` に軽量な GET リクエストを送り、接続失敗・タイムアウト・2xx 以外の
    ステータスコードのいずれかであれば `ConnectionError` を送出する（`httpx.HTTPError` を
    捕捉する。`llm_error_detector.py`/`llm_error_corrector.py` と同じ HTTP クライアント
    ライブラリ `httpx` を使用する）。

    Args:
        url: Ollama サーバのベース URL（例: "http://localhost:11434"）。
        timeout: リクエストのタイムアウト秒数。

    Raises:
        ConnectionError: サーバに到達できない場合。メッセージに `url` を含める。
    """
    try:
        response = httpx.get(f"{url}/api/tags", timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as e:
        raise ConnectionError(f"Ollama サーバ ({url}) に接続できません: {e}") from e
