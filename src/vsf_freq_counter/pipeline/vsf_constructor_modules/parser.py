from abc import ABCMeta, abstractmethod
import logging
import warnings

import spacy
from spacy.tokens import Doc

logger = logging.getLogger(__name__)

# spaCy/thinc 内部の torch.cuda.amp.autocast 非推奨警告でログが埋まるのを防ぐ
warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.autocast.*", category=FutureWarning)


def _initialize_gpu_env() -> bool:
    """Initialize GPU environment for spaCy and thinc. Returns True if GPU is successfully enabled."""
    try:
        import torch

        if not torch.cuda.is_available():
            logger.info("GPU not available, running on CPU")
            return False

        gpu_result = spacy.prefer_gpu()
        if gpu_result:
            logger.info("GPU successfully enabled via spacy.prefer_gpu()")
            return True

        # Fallback: force GPU through thinc
        try:
            import os

            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            from thinc.api import get_current_ops

            ops = get_current_ops()
            if hasattr(ops, "has_gpu") and ops.has_gpu:
                logger.info("GPU successfully enabled via thinc")
                return True

            logger.warning("spacy.prefer_gpu() returned False and thinc GPU is not available")
            logger.warning("Ensure torch is installed and compatible: pip install torch")
            return False
        except Exception as e:
            logger.warning(f"Fallback GPU initialization failed: {e}")
            return False

    except ImportError:
        logger.info("torch not available, running on CPU")
        return False
    except Exception as e:
        logger.warning(f"GPU initialization failed: {e}")
        return False


class Parser(metaclass=ABCMeta):
    @abstractmethod
    def parse(self, doc: str) -> Doc:
        raise NotImplementedError


class BatchProcessingParser(metaclass=ABCMeta):
    @abstractmethod
    def parse_batch(self, docs: list[str]) -> list[Doc]:
        raise NotImplementedError


class EnUdL1CombinedTrfParser(Parser):
    def __init__(self):
        gpu_enabled = _initialize_gpu_env()
        if gpu_enabled:
            logger.info("Parser initialized with GPU acceleration")
        else:
            logger.warning("Parser initialized on CPU (slow). To enable GPU, install torch: pip install torch")

        # NOTE: lemmatizer が実装されていないため，en_core_web_sm から取得
        #       英語の lemmatizer はルールベースのため，処理には影響を与えないだろう
        self.nlp = spacy.load("en_ud_L1_combined_trf")
        source_nlp = spacy.load("en_core_web_sm")

        self.nlp.add_pipe("attribute_ruler", source=source_nlp)
        self.nlp.add_pipe("lemmatizer", source=source_nlp)

    def parse(self, doc: str) -> Doc:
        doc_parsed = self.nlp(doc)
        return doc_parsed

    def __call__(self, doc: str) -> Doc:
        return self.parse(doc)


class BatchProcessingEnUdL1CombinedTrfParser(BatchProcessingParser):
    def __init__(self, batch_size: int = 32):
        gpu_enabled = _initialize_gpu_env()
        if gpu_enabled:
            logger.info(f"BatchProcessingEnUdL1CombinedTrfParser initialized with GPU acceleration (batch_size={batch_size})")
        else:
            logger.warning(f"BatchProcessingEnUdL1CombinedTrfParser initialized on CPU (slow). To enable GPU, install torch: pip install torch")

        # NOTE: lemmatizer が実装されていないため，en_core_web_sm から取得
        #       英語の lemmatizer はルールベースのため，処理には影響を与えないだろう
        self.nlp = spacy.load("en_ud_L1_combined_trf")
        source_nlp = spacy.load("en_core_web_sm")

        self.nlp.add_pipe("attribute_ruler", source=source_nlp)
        self.nlp.add_pipe("lemmatizer", source=source_nlp)

        self._batch_size = batch_size

    def parse_batch(self, docs: list[str]) -> list[Doc]:
        docs_parsed = list(self.nlp.pipe(docs, batch_size=self._batch_size))
        return docs_parsed

    def __call__(self, docs: list[str]) -> list[Doc]:
        return self.parse_batch(docs)
