import marimo

__generated_with = "0.22.4"
app = marimo.App()


@app.function
def highlight_sentence(
    sentence_tokens: str,
    token_ids: str,
    sentence_token_ids: str,
) -> str:
    """sentence_tokens の各トークンを XSS エスケープし、token_ids に含まれるトークンを <mark> タグで
    ハイライトした HTML 文字列を返す。

    Args:
        sentence_tokens: list[str] のリスト表現文字列
        token_ids: list[int] のリスト表現文字列（ハイライト対象トークンの doc 内 ID）
        sentence_token_ids: list[int] のリスト表現文字列（文全体トークンの doc 内 ID）

    Returns:
        <mark> タグ付き HTML 文字列

    Raises:
        ValueError: いずれかの引数のパースに失敗した場合
    """
    import html as _html

    from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval
    from vsf_freq_counter.common.value_checker import validate_all_lengths_same

    try:
        tokens: list[str] = str_safe_literal_list_eval(sentence_tokens)
        ids: list[int] = int_safe_literal_list_eval(token_ids)
        sent_ids: list[int] = int_safe_literal_list_eval(sentence_token_ids)
    except ValueError as e:
        raise ValueError(f"引数のパースに失敗しました: {e}") from e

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
    """token_table から選択された verb_construction に一致する行を HTML に変換する。

    Args:
        token_table_df: token_table DataFrame
                        （verb, construction, sentence_tokens, token_ids, sentence_token_ids 列を含む）
        selected: 選択された verb_construction 文字列（小文字）

    Returns:
        ハイライト付き例文の HTML 文字列。例文が存在しない場合は「例文が見つかりません」を含む文字列。
    """

    mask = (token_table_df["verb"] + "_" + token_table_df["construction"]).str.lower() == selected
    matched = token_table_df[mask]

    if matched.empty:
        return "<p>例文が見つかりません</p>"

    parts: list[str] = []
    for _, row in matched.iterrows():
        try:
            html = highlight_sentence(row["sentence_tokens"], row["token_ids"], row["sentence_token_ids"])
            parts.append(f"<p>{html}</p>")
        except ValueError:
            continue

    if not parts:
        return "<p>例文が見つかりません</p>"

    return "\n".join(parts)


# NOTE: 将来 markdown で英語の説明文を追加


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
        # NOTE: 将来、TxtFileDocumentLoader の引数を変更可能にする。
        document_loader = TxtFileDocumentLoader()
        # NOTE: target_verb_list を将来ユーザが指定できるように変更。
        # 変更方法はユーザがテキスト入力で動詞リストを指定する方法と、
        # 予め定義されたリスト (e.g., .txt ファイル) から選択する方法を想定。
        vsf_constructor = VerbTypeTaggedVSFConstructor()
        token_table_builder = BasicVerbConstructionTokenTableBuilder()
        # NOTE: min_frequency=None として全ての頻度を取得する。将来はユーザが指定できるように変更。
        # さらに、normalization の単位もユーザが選択できるようにする (freq_table_summarizer にも同じ値を適用)。
        freq_table_maker = BasicVSFFrequencyTableMaker(min_frequency=None)
        freq_table_summarizer = BasicVSFFrequencyTableSummarizer()
        return BasicMultiFileVSFProcessor(
            document_loader=document_loader,
            vsf_constructor=vsf_constructor,
            token_table_builder=token_table_builder,
            freq_table_maker=freq_table_maker,
            freq_table_summarizer=freq_table_summarizer,
        )

    processor = load_pipeline()
    return mo, processor


@app.cell
def folder_input(mo):
    # NOTE: UX としてフォルダ選択がやりづらい。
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
def input_layout(folder_input, mo, process_button):
    mo.vstack([folder_input, process_button])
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
    process_button,
    processor,
    set_current_thread,
    set_freq_table,
    set_token_table,
):
    from pathlib import Path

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
        except FileNotFoundError as e:
            set_token_table(None)
            set_freq_table(None)
            mo.output.replace(mo.callout(mo.md(str(e)), kind="danger"))
        except NotADirectoryError as e:
            set_token_table(None)
            set_freq_table(None)
            mo.output.replace(mo.callout(mo.md(str(e)), kind="danger"))
        except ValueError as e:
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
def save_button(freq_table, mo):
    _ft = freq_table()
    mo.stop(_ft is None)
    try:
        _csv = _ft.to_csv(index=True).encode("utf-8")
        _btn = mo.download(
            data=_csv,
            filename="freq_table.csv",
            mimetype="text/csv",
            label="Download CSV",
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
