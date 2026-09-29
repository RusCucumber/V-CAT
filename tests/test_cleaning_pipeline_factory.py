"""cleaning_pipeline_factory (build_pipeline / check_ollama / PipelineOptions) のユニットテスト。

BertSrlCorrector（SRL モデルのロード）、VerbNetFrameNetOblCorrector（nltk コーパス参照）、
OllamaLLMErrorDetector/OllamaLLMErrorCorrector（プロンプトファイル読み込み）はいずれも
コンストラクタが重い、またはファイル I/O を伴うため、factory モジュールの名前空間上で
クラスそのものを patch し、モデルのダウンロード・コーパスの読み込み・ネットワーク通信を
一切発生させずに「どのクラスがどの設定で使われたか」だけを検証する。
PmiOblCorrector は軽量なため実インスタンスを使い、threshold の受け渡しを直接検証する。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from vsf_freq_counter.evaluation.cleaning_pipeline_factory import (
    PipelineOptions,
    build_pipeline,
    check_ollama,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
    BertSrlConfig,
    OllamaCorrectionConfig,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
    OllamaDetectionConfig,
    PseudoLLMErrorDetector,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.obl_filter_corrector import PmiOblCorrector
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
    OvertaggedElementRemover,
)
from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
    WhitelistOblRuleBasedDetector,
)

_MODULE = "vsf_freq_counter.evaluation.cleaning_pipeline_factory"


# --------------------------------------------------------------------------- #
# build_pipeline: method="pmi"
# --------------------------------------------------------------------------- #


class TestBuildPipelinePmi:
    def test_uses_whitelist_detector_pseudo_detector_and_pmi_corrector(self) -> None:
        options = PipelineOptions(pmi_table={("go", "to"): 1.5}, pmi_threshold=0.3)

        pipeline = build_pipeline("pmi", options)

        assert isinstance(pipeline.rule_based_detector, WhitelistOblRuleBasedDetector)
        assert isinstance(pipeline.llm_error_detector, PseudoLLMErrorDetector)
        assert isinstance(pipeline.llm_error_corrector, PmiOblCorrector)
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)

    def test_passes_threshold_through_to_pmi_corrector(self) -> None:
        options = PipelineOptions(pmi_table={("go", "to"): 1.5}, pmi_threshold=0.7)

        pipeline = build_pipeline("pmi", options)

        assert isinstance(pipeline.llm_error_corrector, PmiOblCorrector)
        assert pipeline.llm_error_corrector.threshold == 0.7

    def test_missing_pmi_table_raises_value_error(self) -> None:
        options = PipelineOptions(pmi_table=None, pmi_threshold=0.3)

        with pytest.raises(ValueError):
            build_pipeline("pmi", options)

    def test_missing_pmi_threshold_raises_value_error(self) -> None:
        options = PipelineOptions(pmi_table={("go", "to"): 1.5}, pmi_threshold=None)

        with pytest.raises(ValueError):
            build_pipeline("pmi", options)

    def test_missing_both_pmi_table_and_threshold_raises_value_error(self) -> None:
        options = PipelineOptions()

        with pytest.raises(ValueError):
            build_pipeline("pmi", options)


# --------------------------------------------------------------------------- #
# build_pipeline: method="verbnet"
# --------------------------------------------------------------------------- #


class TestBuildPipelineVerbnet:
    def test_uses_whitelist_detector_pseudo_detector_and_verbnet_framenet_corrector(self) -> None:
        options = PipelineOptions()
        mock_instance = MagicMock()

        with patch(f"{_MODULE}.VerbNetFrameNetOblCorrector", return_value=mock_instance) as mock_cls:
            pipeline = build_pipeline("verbnet", options)

        mock_cls.assert_called_once_with()
        assert isinstance(pipeline.rule_based_detector, WhitelistOblRuleBasedDetector)
        assert isinstance(pipeline.llm_error_detector, PseudoLLMErrorDetector)
        assert pipeline.llm_error_corrector is mock_instance
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)


# --------------------------------------------------------------------------- #
# build_pipeline: method="srl"
# --------------------------------------------------------------------------- #


class TestBuildPipelineSrl:
    def test_uses_whitelist_detector_pseudo_detector_and_bert_srl_corrector_with_config(self) -> None:
        srl_config = BertSrlConfig(model="test-model", device=-1, batch_size=4)
        options = PipelineOptions(srl_config=srl_config)
        mock_instance = MagicMock()

        with patch(f"{_MODULE}.BertSrlCorrector", return_value=mock_instance) as mock_cls:
            pipeline = build_pipeline("srl", options)

        mock_cls.assert_called_once_with(srl_config)
        assert isinstance(pipeline.rule_based_detector, WhitelistOblRuleBasedDetector)
        assert isinstance(pipeline.llm_error_detector, PseudoLLMErrorDetector)
        assert pipeline.llm_error_corrector is mock_instance
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)

    def test_uses_default_srl_config_when_not_specified(self) -> None:
        options = PipelineOptions()
        mock_instance = MagicMock()

        with patch(f"{_MODULE}.BertSrlCorrector", return_value=mock_instance) as mock_cls:
            build_pipeline("srl", options)

        mock_cls.assert_called_once_with(options.srl_config)


# --------------------------------------------------------------------------- #
# build_pipeline: method="llm"
# --------------------------------------------------------------------------- #


class TestBuildPipelineLlm:
    def test_uses_whitelist_detector_ollama_detector_and_ollama_corrector_with_config(self) -> None:
        detection_config = OllamaDetectionConfig(model="test-detect-model")
        correction_config = OllamaCorrectionConfig(model="test-correct-model")
        options = PipelineOptions(detection_config=detection_config, correction_config=correction_config)

        mock_detector = MagicMock()
        mock_corrector = MagicMock()
        with (
            patch(f"{_MODULE}.OllamaLLMErrorDetector", return_value=mock_detector) as mock_detector_cls,
            patch(f"{_MODULE}.OllamaLLMErrorCorrector", return_value=mock_corrector) as mock_corrector_cls,
        ):
            pipeline = build_pipeline("llm", options)

        mock_detector_cls.assert_called_once_with(detection_config)
        mock_corrector_cls.assert_called_once_with(correction_config)
        assert isinstance(pipeline.rule_based_detector, WhitelistOblRuleBasedDetector)
        assert pipeline.llm_error_detector is mock_detector
        assert pipeline.llm_error_corrector is mock_corrector
        assert isinstance(pipeline.rule_based_corrector, OvertaggedElementRemover)

    def test_uses_default_configs_when_not_specified(self) -> None:
        options = PipelineOptions()

        with (
            patch(f"{_MODULE}.OllamaLLMErrorDetector", return_value=MagicMock()) as mock_detector_cls,
            patch(f"{_MODULE}.OllamaLLMErrorCorrector", return_value=MagicMock()) as mock_corrector_cls,
        ):
            build_pipeline("llm", options)

        mock_detector_cls.assert_called_once_with(options.detection_config)
        mock_corrector_cls.assert_called_once_with(options.correction_config)


# --------------------------------------------------------------------------- #
# build_pipeline: unknown method
# --------------------------------------------------------------------------- #


class TestBuildPipelineUnknownMethod:
    def test_unknown_method_raises_value_error(self) -> None:
        options = PipelineOptions()

        with pytest.raises(ValueError):
            build_pipeline("not-a-real-method", options)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# check_ollama
# --------------------------------------------------------------------------- #


class TestCheckOllama:
    def test_success_does_not_raise(self) -> None:
        response = MagicMock()
        response.raise_for_status.return_value = None

        with patch("httpx.get", return_value=response) as mock_get:
            check_ollama("http://localhost:11434")

        mock_get.assert_called_once()
        called_url = mock_get.call_args.args[0] if mock_get.call_args.args else mock_get.call_args.kwargs.get("url")
        assert "http://localhost:11434" in called_url

    def test_connection_error_raises_connection_error_with_url(self) -> None:
        with patch("httpx.get", side_effect=httpx.ConnectError("refused")):
            with pytest.raises(ConnectionError, match="http://localhost:11434"):
                check_ollama("http://localhost:11434")

    def test_timeout_raises_connection_error_with_url(self) -> None:
        with patch("httpx.get", side_effect=httpx.TimeoutException("timed out")):
            with pytest.raises(ConnectionError, match="http://localhost:11434"):
                check_ollama("http://localhost:11434", timeout=1.0)

    def test_non_2xx_status_raises_connection_error_with_url(self) -> None:
        response = MagicMock()
        response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500 Server Error", request=MagicMock(), response=MagicMock(status_code=500)
        )

        with patch("httpx.get", return_value=response):
            with pytest.raises(ConnectionError, match="http://localhost:11434"):
                check_ollama("http://localhost:11434")

    def test_passes_timeout_through_to_httpx(self) -> None:
        response = MagicMock()
        response.raise_for_status.return_value = None

        with patch("httpx.get", return_value=response) as mock_get:
            check_ollama("http://localhost:11434", timeout=2.5)

        assert mock_get.call_args.kwargs.get("timeout") == 2.5
