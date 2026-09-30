"""パイプライン各クラスの再エクスポート。

重い依存（torch, spaCy）をスポーンワーカー等に読み込ませないよう、PEP 562 で遅延 import する。
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vsf_freq_counter.pipeline.document_loader import (
        COCATxtFileDocumentLoader,
        DocumentLoader,
        TxtFileDocumentLoader,
    )
    from vsf_freq_counter.pipeline.multi_file_vsf_processor import (
        BasicMultiFileVSFProcessor,
        BatchProcessingMultiFileVSFProcessor,
        MultiFileVSFProcessor,
    )
    from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
        DeltaPCalculator,
        VerbConstructionAssociationMeasureCalculator,
        VerbPrepositionMutualInformationCalculator,
    )
    from vsf_freq_counter.pipeline.verb_construction_token_table_builder import (
        BasicVerbConstructionTokenTableBuilder,
        VerbConstructionTokenTableBuilder,
    )
    from vsf_freq_counter.pipeline.vsf_constructor import (
        BatchProcessingVerbTypeTaggedVSFConstructor,
        BatchVSFConstructor,
        RefinedTAASSCVACConstructor,
        VerbTypeTaggedVSFConstructor,
        VSFConstructor,
    )
    from vsf_freq_counter.pipeline.vsf_frequency_table_maker import (
        BasicVSFFrequencyTableMaker,
        VSFFrequencyTableMaker,
    )
    from vsf_freq_counter.pipeline.vsf_frequency_table_summarizer import (
        BasicVSFFrequencyTableSummarizer,
        VSFFrequencyTableSummarizer,
    )

_LAZY_IMPORTS = {
    "COCATxtFileDocumentLoader": "vsf_freq_counter.pipeline.document_loader",
    "DocumentLoader": "vsf_freq_counter.pipeline.document_loader",
    "TxtFileDocumentLoader": "vsf_freq_counter.pipeline.document_loader",
    "BasicMultiFileVSFProcessor": "vsf_freq_counter.pipeline.multi_file_vsf_processor",
    "BatchProcessingMultiFileVSFProcessor": "vsf_freq_counter.pipeline.multi_file_vsf_processor",
    "MultiFileVSFProcessor": "vsf_freq_counter.pipeline.multi_file_vsf_processor",
    "DeltaPCalculator": "vsf_freq_counter.pipeline.verb_construction_association_calculator",
    "VerbConstructionAssociationMeasureCalculator": "vsf_freq_counter.pipeline.verb_construction_association_calculator",  # noqa: E501
    "VerbPrepositionMutualInformationCalculator": "vsf_freq_counter.pipeline.verb_construction_association_calculator",
    "BasicVerbConstructionTokenTableBuilder": "vsf_freq_counter.pipeline.verb_construction_token_table_builder",
    "VerbConstructionTokenTableBuilder": "vsf_freq_counter.pipeline.verb_construction_token_table_builder",
    "BatchProcessingVerbTypeTaggedVSFConstructor": "vsf_freq_counter.pipeline.vsf_constructor",
    "BatchVSFConstructor": "vsf_freq_counter.pipeline.vsf_constructor",
    "RefinedTAASSCVACConstructor": "vsf_freq_counter.pipeline.vsf_constructor",
    "VerbTypeTaggedVSFConstructor": "vsf_freq_counter.pipeline.vsf_constructor",
    "VSFConstructor": "vsf_freq_counter.pipeline.vsf_constructor",
    "BasicVSFFrequencyTableMaker": "vsf_freq_counter.pipeline.vsf_frequency_table_maker",
    "VSFFrequencyTableMaker": "vsf_freq_counter.pipeline.vsf_frequency_table_maker",
    "BasicVSFFrequencyTableSummarizer": "vsf_freq_counter.pipeline.vsf_frequency_table_summarizer",
    "VSFFrequencyTableSummarizer": "vsf_freq_counter.pipeline.vsf_frequency_table_summarizer",
}

__all__ = [
    "DocumentLoader",
    "TxtFileDocumentLoader",
    "COCATxtFileDocumentLoader",
    "VerbConstructionAssociationMeasureCalculator",
    "DeltaPCalculator",
    "VerbPrepositionMutualInformationCalculator",
    "VerbConstructionTokenTableBuilder",
    "BasicVerbConstructionTokenTableBuilder",
    "VSFConstructor",
    "RefinedTAASSCVACConstructor",
    "VerbTypeTaggedVSFConstructor",
    "VSFFrequencyTableMaker",
    "BasicVSFFrequencyTableMaker",
    "VSFFrequencyTableSummarizer",
    "BasicVSFFrequencyTableSummarizer",
    "MultiFileVSFProcessor",
    "BasicMultiFileVSFProcessor",
    "BatchProcessingMultiFileVSFProcessor",
    "BatchVSFConstructor",
    "BatchProcessingVerbTypeTaggedVSFConstructor",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value
