import marimo

__generated_with = "0.22.4"
app = marimo.App()

# TODO: UI の細かな修正 (E.g., 説明文の位置, コンポーネントのレイアウト etc.)


@app.function
def highlight_sentence(
    sentence_tokens: str,
    token_ids: str,
    sentence_token_ids: str,
) -> str:
    """XSS-escape each token in sentence_tokens and return an HTML string with
    tokens in token_ids wrapped in <mark> tags.

    Args:
        sentence_tokens: String representation of list[str]
        token_ids: String representation of list[int] (IDs of tokens to highlight within the doc)
        sentence_token_ids: String representation of list[int] (IDs of all tokens in the sentence within the doc)

    Returns:
        HTML string with <mark> tags applied to highlighted tokens.

    Raises:
        ValueError: If parsing any of the arguments fails.
    """
    import html as _html

    from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval
    from vsf_freq_counter.common.value_checker import validate_all_lengths_same

    try:
        tokens: list[str] = str_safe_literal_list_eval(sentence_tokens)
        ids: list[int] = int_safe_literal_list_eval(token_ids)
        sent_ids: list[int] = int_safe_literal_list_eval(sentence_token_ids)
    except ValueError as e:
        raise ValueError(f"Failed to parse arguments: {e}") from e

    try:
        validate_all_lengths_same(tokens, sent_ids)
    except ValueError as e:
        raise ValueError(f"Lengths of tokens and sentence_token_ids do not match: {e}") from e

    highlight_set = set(ids)
    parts: list[str] = []
    for token, token_id in zip(tokens, sent_ids):
        escaped = _html.escape(token)
        if token_id in highlight_set:
            parts.append(f"<mark>{escaped}</mark>")
        else:
            parts.append(escaped)
    return " ".join(parts)


@app.function
def build_concordance_html(token_table_df, selected: str) -> str:
    """Convert rows from token_table matching the selected verb_construction to HTML.

    Args:
        token_table_df: token_table DataFrame
                        (must contain verb, construction, sentence_tokens, token_ids, sentence_token_ids columns)
        selected: The selected verb_construction string (lowercase)

    Returns:
        HTML string of highlighted example sentences. If no examples exist, returns a string
        indicating that no example sentences were found.
    """

    mask = (token_table_df["verb"] + "_" + token_table_df["construction"]).str.lower() == selected
    matched = token_table_df[mask]

    if matched.empty:
        return "<p>No example sentences found.</p>"

    parts: list[str] = []
    for _, row in matched.iterrows():
        try:
            html = highlight_sentence(row["sentence_tokens"], row["token_ids"], row["sentence_token_ids"])
            parts.append(f"<p>{html}</p>")
        except ValueError:
            continue

    if not parts:
        return "<p>No example sentences found.</p>"

    return "\n".join(parts)


@app.cell
def base_imports():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Verb Construction Analyzer

    **Verb Construction Analyzer** extracts and counts `Verb Constructions` from English texts.

    ## Workflow

    1. Configure analysis parameters below.
    2. Select one or more `.txt` corpus files.
    3. Click **Run Analysis** to process the files.
    4. Explore the frequency table and download results.
    5. Select a verb construction to view concordance lines.
    """)
    return


# TODO: min frequency が 0 以外の場合、delta p の計算値が正しくない可能性があることを説明文に明記する
# TODO: もしくは 0 以外が設定されたとき動的に、計算値が正しくない可能性があることを警告表示する
@app.cell
def _(mo):
    mo.md(r"""
    ## Analysis Parameters

    Configure the three parameters below before running the analysis.

    - **Max Document Length**: Maximum number of characters per processing chunk.
      Each `.txt` file is split into chunks of up to this size by sentence boundaries.
      Default: 1,000,000 characters.
    - **Min Frequency**: Minimum raw occurrence count for a verb construction to appear
      in the frequency table. Set to `0` to include all constructions with no filtering.
      Note: this counts *verb+construction* token occurrences across all files.
      Default: 0.
    - **Normalization Unit**: The multiplier used when computing normalized frequency.
      Frequency is normalized as `(count / total_verb_construction_tokens) × unit`,
      and the result is expressed per *N* extracted verb-construction tokens.
      Default: 1,000,000 units.
    """)
    return


@app.cell
def pipeline_setting_uis(mo):
    max_length_slider = mo.ui.slider(
        start=100_000,
        stop=1_000_000,
        step=100_000,
        value=1_000_000,
        label="Max Document Length (characters)",
        show_value=True,
    )
    min_frequency_input = mo.ui.number(
        start=0,
        stop=1_000_000,
        step=1,
        value=0,
        label="Min Frequency (0 = no filter)",
    )
    normalization_unit_input = mo.ui.number(
        start=1,
        stop=10_000_000,
        step=1,
        value=1_000_000,
        label="Normalization Unit",
    )
    return (max_length_slider, min_frequency_input, normalization_unit_input)


@app.cell
def pipeline(mo, max_length_slider, min_frequency_input, normalization_unit_input):
    from vsf_freq_counter.pipeline import (
        BasicMultiFileVSFProcessor,
        BasicVerbConstructionTokenTableBuilder,
        BasicVSFFrequencyTableMaker,
        BasicVSFFrequencyTableSummarizer,
        DeltaPCalculator,
        TxtFileDocumentLoader,
        VerbTypeTaggedVSFConstructor,
    )

    # 重いコンポーネント（spaCy モデルロード）を引数なしで独立キャッシュ。
    # max_length が変わっても再ロードされない。
    @mo.persistent_cache
    def load_vsf_constructor() -> VerbTypeTaggedVSFConstructor:
        # TODO: target_verb_list を将来ユーザが指定できるように変更。
        # 変更方法はユーザがテキスト入力で動詞リストを指定する方法と、
        # 予め定義されたリスト (e.g., .txt ファイル) から選択する方法を想定。
        return VerbTypeTaggedVSFConstructor()

    # 軽量コンポーネントは max_length・min_frequency・normalization_unit に依存して再生成。
    @mo.persistent_cache
    def load_pipeline(
        max_length: int, min_frequency: int | None, normalization_unit: int
    ) -> BasicMultiFileVSFProcessor:
        document_loader = TxtFileDocumentLoader(max_length=max_length)
        vsf_constructor = load_vsf_constructor()
        token_table_builder = BasicVerbConstructionTokenTableBuilder()
        freq_table_maker = BasicVSFFrequencyTableMaker(
            min_frequency=min_frequency, normalization_unit=normalization_unit
        )
        freq_table_summarizer = BasicVSFFrequencyTableSummarizer(normalization_unit=normalization_unit)
        return BasicMultiFileVSFProcessor(
            document_loader=document_loader,
            vsf_constructor=vsf_constructor,
            token_table_builder=token_table_builder,
            freq_table_maker=freq_table_maker,
            freq_table_summarizer=freq_table_summarizer,
            association_calculator=DeltaPCalculator(),
        )

    # min_frequency が 0 のとき None（フィルタなし）として扱う。
    _min_freq = None if min_frequency_input.value == 0 else int(min_frequency_input.value)
    _norm_unit = int(normalization_unit_input.value)
    processor = load_pipeline(max_length_slider.value, _min_freq, _norm_unit)
    return (processor,)


@app.cell
def corrector_loader(mo):
    import torch

    from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_corrector import (
        BertSrlConfig,
        BertSrlCorrector,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.llm_error_detector import (
        PseudoLLMErrorDetector,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
        OvertaggedElementRemover,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_detector import (
        WhitelistOblRuleBasedDetector,
    )
    from vsf_freq_counter.pipeline.verb_construction_corrector import BasicVerbConstructionCorrector

    @mo.persistent_cache
    def load_corrector() -> BasicVerbConstructionCorrector:
        device = 0 if torch.cuda.is_available() else -1
        return BasicVerbConstructionCorrector(
            rule_based_detector=WhitelistOblRuleBasedDetector(),
            llm_error_detector=PseudoLLMErrorDetector(),
            llm_error_corrector=BertSrlCorrector(BertSrlConfig(batch_size=32, device=device)),
            rule_based_corrector=OvertaggedElementRemover(),
        )

    return (load_corrector,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Input Files & Run

    Use the file browser to select one or more `.txt` corpus files, then press **Run Analysis**.
    You can select files from multiple directories by navigating the browser.
    """)
    return


@app.cell
def file_input(mo):
    file_input = mo.ui.file_browser(
        selection_mode="file",
        multiple=True,
        filetypes=[".txt"],
    )
    return (file_input,)


@app.cell
def process_button(mo):
    process_button = mo.ui.run_button(label="Run Analysis")
    return (process_button,)


@app.cell
def input_layout(file_input, max_length_slider, min_frequency_input, mo, normalization_unit_input, process_button):
    mo.vstack([file_input, max_length_slider, min_frequency_input, normalization_unit_input, process_button])
    return


@app.cell
def results_state(mo):
    token_table, set_token_table = mo.state(None)
    freq_table, set_freq_table = mo.state(None)
    current_thread, set_current_thread = mo.state(None)
    cleaning_current_thread, set_cleaning_current_thread = mo.state(None)
    return (
        cleaning_current_thread,
        current_thread,
        freq_table,
        set_cleaning_current_thread,
        set_current_thread,
        set_freq_table,
        set_token_table,
        token_table,
    )


@app.cell
def processing(
    current_thread,
    file_input,
    mo,
    process_button,
    processor,
    set_current_thread,
    set_freq_table,
    set_token_table,
):
    mo.stop(not process_button.value)

    # 前回スレッドが存在する場合はキャンセル
    _thread_obj = current_thread()
    if _thread_obj is not None:
        _thread_obj._exit_event.set()

    file_paths = [file_input.path(i) for i in range(len(file_input.value))]
    if not file_paths:
        mo.output.replace(mo.callout(mo.md("Select one or more .txt files"), kind="warn"))
        mo.stop(True)

    def run_processing():
        set_token_table(None)
        set_freq_table(None)
        total = len(file_paths)
        try:
            with mo.status.progress_bar(total=total) as bar:

                def progress_callback(_i: int, _total: int, filename: str) -> None:
                    if _thread.should_exit:
                        raise InterruptedError
                    bar.update(increment=1, title=filename)

                result_token_table, result_freq_table = processor.process_files(file_paths, progress_callback)

            if not _thread.should_exit:
                set_token_table(result_token_table)
                set_freq_table(result_freq_table)

        except InterruptedError:
            pass
        except (FileNotFoundError, ValueError) as e:
            set_token_table(None)
            set_freq_table(None)
            mo.output.replace(mo.callout(mo.md(str(e)), kind="danger"))

    _thread = mo.Thread(target=run_processing)
    _thread.start()
    set_current_thread(_thread)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Results

    The frequency table below shows each verb construction and its frequency statistics.
    You can sort, filter, and explore the table interactively.
    Use the download buttons to export results as CSV files.
    """)
    return


@app.cell
def freq_table_view(freq_table, mo):
    _ft = freq_table()
    mo.stop(_ft is None)
    _df_view = mo.ui.dataframe(_ft.reset_index())
    _df_view
    return


@app.cell
def freq_table_save_button(freq_table, mo):
    _ft = freq_table()
    mo.stop(_ft is None)
    try:
        _csv = _ft.to_csv(index=True).encode("utf-8")
        _btn = mo.download(
            data=_csv,
            filename="freq_table.csv",
            mimetype="text/csv",
            label="Download Frequency Table CSV",
        )
    except Exception as e:
        _btn = mo.callout(mo.md(f"Failed to save: {e}"), kind="danger")
    _btn
    return


@app.cell
def token_table_save_button(token_table, mo):
    _tt = token_table()
    mo.stop(_tt is None)
    try:
        _csv = _tt.to_csv(index=False).encode("utf-8")
        _btn = mo.download(
            data=_csv,
            filename="token_table.csv",
            mimetype="text/csv",
            label="Download Token Table CSV",
        )
    except Exception as e:
        _btn = mo.callout(mo.md(f"Failed to save: {e}"), kind="danger")
    _btn
    return


@app.cell
def clean_button(mo):
    clean_button = mo.ui.run_button(label="Clean Constructions")
    return (clean_button,)


@app.cell
def cleaning_ui_layout(mo, token_table, clean_button):
    _tt = token_table()
    mo.stop(_tt is None)
    mo.vstack([
        mo.md(r"""
## Post-Cleaning

Click **Clean Constructions** to remove invalid `obl`-tagged constructions and
over-tagged verb arguments from the current results.
Uses BERT-SRL correction (GPU accelerated if available).
Both the token table and frequency table will be updated.
        """),
        clean_button,
    ])


@app.cell
def cleaning(
    mo,
    token_table,
    clean_button,
    load_corrector,
    processor,
    set_token_table,
    set_freq_table,
    cleaning_current_thread,
    set_cleaning_current_thread,
):
    mo.stop(not clean_button.value or token_table() is None)

    _thread_obj = cleaning_current_thread()
    if _thread_obj is not None:
        _thread_obj._exit_event.set()

    def run_cleaning():
        import tempfile
        from pathlib import Path

        import pandas as pd

        corrector = load_corrector()

        df = token_table().copy()
        if "txt_file" not in df.columns:
            df["txt_file"] = "__notebook__"

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                in_path = tmp / "input.csv"
                out_path = tmp / "output.csv"
                df.to_csv(in_path, index=False)
                corrector.correct(in_path, out_path)
                df_cleaned = pd.read_csv(out_path)

            original_cols = [
                "verb", "construction", "tokens", "token_ids",
                "sentence", "sentence_tokens", "sentence_token_ids",
            ]
            df_cleaned = df_cleaned[original_cols]

            if _thread.should_exit:
                return

            set_token_table(df_cleaned)

            raw_freq = processor.freq_table_maker.make_vsf_frequency_table(
                df_cleaned["verb"].tolist(),
                df_cleaned["construction"].tolist(),
            )
            cleaned_freq = processor.freq_table_summarizer.summarize_vsf_frequency_table([raw_freq])
            cleaned_freq = processor.association_calculator.calculate(cleaned_freq)
            set_freq_table(cleaned_freq)

        except (ValueError, FileNotFoundError) as e:
            mo.output.replace(mo.callout(mo.md(str(e)), kind="danger"))

    _thread = mo.Thread(target=run_cleaning)
    _thread.start()
    set_cleaning_current_thread(_thread)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Concordance View

    Select a verb construction from the dropdown to view example sentences from the corpus.
    Matching verb tokens are highlighted in each sentence.
    """)
    return


@app.cell
def construction_selector(freq_table, mo):
    _ft = freq_table()
    mo.stop(_ft is None)
    construction_selector = mo.ui.dropdown(
        options=_ft.index.get_level_values("verb_construction").unique().tolist(),
        label="Verb Construction",
    )
    construction_selector
    return (construction_selector,)


@app.cell
def concordance_view(construction_selector, mo, token_table):
    _tt = token_table()
    mo.stop(_tt is None or construction_selector.value is None)
    _html_content = build_concordance_html(_tt, construction_selector.value)
    mo.Html(_html_content)
    return


if __name__ == "__main__":
    app.run()
