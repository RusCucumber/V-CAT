import marimo

__generated_with = "0.22.4"
app = marimo.App()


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


# TODO: 将来 markdown で英語の説明文を追加
# TODO: パラメータの説明も追加する (e.g., min frequency は何の頻度かあいまい)


@app.cell
def base_imports():
    from pathlib import Path

    import marimo as mo

    return (mo, Path)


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
def target_verb_list_uis(mo):
    verb_text_input = mo.ui.text_area(
        value="",
        placeholder="run, walk, eat",
        label="Target Verbs (comma-separated)",
    )
    verb_file_input = mo.ui.file_browser(
        selection_mode="file",
        multiple=False,
        filetypes=[".txt"],
        label="Or select a .txt file (one verb per line)",
    )
    return (verb_text_input, verb_file_input)


@app.cell
def target_verb_list_resolver(verb_text_input, verb_file_input, Path):

    _file_path = verb_file_input.path(0)
    _resolved: tuple[str, ...] | None = None

    if _file_path is not None:
        _raw = Path(_file_path).read_text(encoding="utf-8")
        _verbs = [v.strip() for v in _raw.splitlines() if v.strip()]
        _resolved = tuple(_verbs) if _verbs else None
    elif verb_text_input.value.strip():
        _verbs = [v.strip() for v in verb_text_input.value.split(",") if v.strip()]
        _resolved = tuple(_verbs) if _verbs else None

    target_verb_list = _resolved
    print(target_verb_list)
    return (target_verb_list,)


@app.cell
def target_verb_list_preview(target_verb_list, verb_file_input, mo):
    import pandas as pd

    mo.stop(target_verb_list is None)

    _source = "file" if verb_file_input.path(0) is not None else "text input"
    _df = pd.DataFrame({"verb": list(target_verb_list)})
    mo.vstack(
        [
            mo.md(f"**{len(target_verb_list)} verb(s) loaded from {_source}:**"),
            mo.ui.table(data=_df, selection=None),
        ]
    )
    return


@app.cell
def pipeline(mo, max_length_slider, min_frequency_input, normalization_unit_input, target_verb_list):
    from vsf_freq_counter.pipeline import (
        BasicMultiFileVSFProcessor,
        BasicVerbConstructionTokenTableBuilder,
        BasicVSFFrequencyTableMaker,
        BasicVSFFrequencyTableSummarizer,
        TxtFileDocumentLoader,
        VerbTypeTaggedVSFConstructor,
    )

    # 重いコンポーネント（spaCy モデルロード）を target_verb_list でキャッシュ。
    # target_verb_list が変わると再ロードされる。
    @mo.persistent_cache
    def load_vsf_constructor(tvl: tuple[str, ...] | None) -> VerbTypeTaggedVSFConstructor:
        return VerbTypeTaggedVSFConstructor(target_verb_list=tvl)

    # 軽量コンポーネントは max_length・min_frequency・normalization_unit・tvl に依存して再生成。
    @mo.persistent_cache
    def load_pipeline(
        max_length: int, min_frequency: int | None, normalization_unit: int, tvl: tuple[str, ...] | None
    ) -> BasicMultiFileVSFProcessor:
        document_loader = TxtFileDocumentLoader(max_length=max_length)
        vsf_constructor = load_vsf_constructor(tvl)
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
        )

    # min_frequency が 0 のとき None（フィルタなし）として扱う。
    _min_freq = None if min_frequency_input.value == 0 else int(min_frequency_input.value)
    _norm_unit = int(normalization_unit_input.value)
    processor = load_pipeline(max_length_slider.value, _min_freq, _norm_unit, target_verb_list)
    return (processor,)


@app.cell
def folder_input(mo):
    # TODO: UX としてフォルダ選択がやりづらい。
    # フォルダアイコンをクリックすれば、そのフォルダの選択となる。
    # しかし、フォルダに入るだけで、フォルダ選択が完了していない事例があった。
    # また、ユーザとしてもどの .txt ファイルが処理対象になるか、わかる方が望ましいだろう。
    # そのため、selection_mode="file", multiple=True, filetypes=[".txt"] として、
    # ユーザが複数の .txt ファイルを選択できるように将来変更を加える。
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
def input_layout(
    folder_input,
    max_length_slider,
    min_frequency_input,
    mo,
    normalization_unit_input,
    process_button,
    verb_file_input,
    verb_text_input,
):
    mo.vstack(
        [
            folder_input,
            max_length_slider,
            min_frequency_input,
            normalization_unit_input,
            mo.md("---"),
            mo.md("**Target Verb Filter** (optional — leave blank to include all verbs)"),
            verb_text_input,
            verb_file_input,
            process_button,
        ]
    )
    return


@app.cell
def results_state(mo):
    token_table, set_token_table = mo.state(None)
    freq_table, set_freq_table = mo.state(None)
    current_thread, set_current_thread = mo.state(None)
    return (
        current_thread,
        freq_table,
        set_current_thread,
        set_freq_table,
        set_token_table,
        token_table,
    )


@app.cell
def processing(
    current_thread,
    folder_input,
    mo,
    Path,
    process_button,
    processor,
    set_current_thread,
    set_freq_table,
    set_token_table,
):

    mo.stop(not process_button.value)

    # 前回スレッドが存在する場合はキャンセル
    thread_obj = current_thread()
    if thread_obj is not None:
        thread_obj._exit_event.set()

    folder_path = folder_input.path(0)
    if folder_path is None:
        mo.output.replace(mo.callout(mo.md("Select a folder"), kind="warn"))
        mo.stop(True)

    def run_processing():
        set_token_table(None)
        set_freq_table(None)
        total = len(list(Path(folder_path).glob("*.txt")))
        try:
            with mo.status.progress_bar(total=total) as bar:

                def progress_callback(_i: int, _total: int, filename: str) -> None:
                    if thread.should_exit:
                        raise InterruptedError
                    bar.update(increment=1, title=filename)

                result_token_table, result_freq_table = processor.process_folder(folder_path, progress_callback)

            if not thread.should_exit:
                set_token_table(result_token_table)
                set_freq_table(result_freq_table)

        except InterruptedError:
            pass
        except (FileNotFoundError, NotADirectoryError, ValueError) as e:
            set_token_table(None)
            set_freq_table(None)
            mo.output.replace(mo.callout(mo.md(str(e)), kind="danger"))

    thread = mo.Thread(target=run_processing)
    thread.start()
    set_current_thread(thread)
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
