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
    return (mo,)


@app.cell
def folder_input(mo):
    folder_input = mo.ui.file_browser(
        selection_mode="directory",
        multiple=False,
    )
    return (folder_input,)


@app.cell
def process_button(mo):
    process_button = mo.ui.run_button(label="Run Analysis")
    return (process_button,)


@app.cell
def results_state(mo):
    token_table, set_token_table = mo.state(None)
    freq_table, set_freq_table = mo.state(None)
    current_thread, set_current_thread = mo.state(None)
    return current_thread, set_current_thread


@app.cell
def processing(
    current_thread,
    folder_input,
    mo,
    process_button,
    set_current_thread,
):
    mo.stop(not process_button.value)

    # 前回スレッドが存在する場合はキャンセル
    if current_thread is not None:
        current_thread.should_exit = True

    _folder_path = folder_input.path(0)

    def run_processing():
        pass  # Task 4.2 で処理ロジックを実装

    thread = mo.Thread(target=run_processing)
    thread.start()
    set_current_thread(thread)
    return


if __name__ == "__main__":
    app.run()
