import marimo

__generated_with = "0.22.4"
app = marimo.App()


@app.cell
def imports():
    import marimo as mo

    from vsf_freq_counter.pipeline import (
        BasicMultiFileVSFProcessor,
        BasicVerbConstructionTokenTableBuilder,
        BasicVSFFrequencyTableMaker,
        BasicVSFFrequencyTableSummarizer,
        TxtFileDocumentLoader,
        VerbTypeTaggedVSFConstructor,
    )


    @mo.persistent_cache
    def load_pipeline() -> BasicMultiFileVSFProcessor:
        document_loader = TxtFileDocumentLoader()
        vsf_constructor = VerbTypeTaggedVSFConstructor()
        token_table_builder = BasicVerbConstructionTokenTableBuilder()
        freq_table_maker = BasicVSFFrequencyTableMaker()
        freq_table_summarizer = BasicVSFFrequencyTableSummarizer()
        return BasicMultiFileVSFProcessor(
            document_loader=document_loader,
            vsf_constructor=vsf_constructor,
            token_table_builder=token_table_builder,
            freq_table_maker=freq_table_maker,
            freq_table_summarizer=freq_table_summarizer,
        )


    processor = load_pipeline()
    return


if __name__ == "__main__":
    app.run()
