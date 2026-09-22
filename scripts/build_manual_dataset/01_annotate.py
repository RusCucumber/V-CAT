import marimo

__generated_with = "0.22.4"
app = marimo.App()


@app.function
def highlight_sentence(
    sentence_tokens: str,
    token_ids: str,
    sentence_token_ids: str,
) -> str:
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
        raise ValueError(f"Lengths mismatch: {e}") from e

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
def split_construction(construction: str) -> list[str]:
    """Split a construction label on top-level hyphens, ignoring those inside [...]."""
    parts: list[str] = []
    buf = ""
    depth = 0
    for ch in construction:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "-" and depth == 0:
            parts.append(buf)
            buf = ""
        else:
            buf += ch
    parts.append(buf)
    return parts


@app.function
def verb_only_fields(construction: str, tokens: str, token_ids: str) -> tuple[str, str, str]:
    """Reduce a pre-annotated row to its verb slot: ("v", "['verb']", "[id]")."""
    from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval

    toks: list[str] = str_safe_literal_list_eval(tokens)
    ids: list[int] = int_safe_literal_list_eval(token_ids)

    parts = split_construction(construction)
    if "v" not in parts:
        raise ValueError(f"No verb slot in construction {construction!r}")

    idx = parts.index("v")
    if idx >= len(toks) or idx >= len(ids):
        raise ValueError(
            f"Verb slot {idx} of construction {construction!r} is out of range "
            f"for tokens {tokens!r} / token_ids {token_ids!r}"
        )

    return "v", str([toks[idx]]), str([ids[idx]])


@app.function
def find_next_unannotated(start: int, total: int, done: set[int]) -> int:
    for i in range(start + 1, total):
        if i not in done:
            return i
    return start


@app.cell
def base_imports():
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return mo, pd, Path


@app.cell
def dir_picker(mo, Path):
    DEFAULT_DIR = Path(__file__).parent

    dir_browser = mo.ui.file_browser(
        initial_path=DEFAULT_DIR if DEFAULT_DIR.is_dir() else Path.cwd(),
        selection_mode="directory",
        multiple=False,
        label="Input folder",
    )
    mo.vstack(
        [
            mo.md("### Input folder"),
            mo.md("Select the folder containing `input_sample.csv`."),
            dir_browser,
        ]
    )
    return DEFAULT_DIR, dir_browser


@app.cell
def load_data(mo, pd, Path, DEFAULT_DIR, dir_browser):
    _selected = dir_browser.value
    INPUT_DIR = Path(_selected[0].path) if _selected else DEFAULT_DIR

    INPUT_FILE = INPUT_DIR / "input_sample.csv"
    OUTPUT_FILE = INPUT_DIR / "manual_annotation.csv"

    mo.stop(
        not INPUT_FILE.is_file(),
        mo.callout(
            mo.md(f"**Missing in `{INPUT_DIR}`:** `{INPUT_FILE.name}`"),
            kind="warn",
        ),
    )

    inp_df = pd.read_csv(INPUT_FILE)

    if OUTPUT_FILE.is_file():
        _manual = pd.read_csv(OUTPUT_FILE)
        initial_done: set[int] = set(_manual["_row_idx"].tolist())
    else:
        initial_done = set()

    return inp_df, INPUT_DIR, OUTPUT_FILE, initial_done


@app.cell
def state_init(mo, inp_df, initial_done):
    done_indices, set_done_indices = mo.state(initial_done)
    _first = next((i for i in range(len(inp_df)) if i not in initial_done), 0)
    current_idx, set_current_idx = mo.state(_first)
    return current_idx, set_current_idx, done_indices, set_done_indices


@app.cell
def header(mo, current_idx, done_indices, inp_df, INPUT_DIR):
    _n = len(inp_df)
    _done = len(done_indices())
    _idx = current_idx()
    mo.md(f"""
    # Manual Annotation

    **Folder:** `{INPUT_DIR}`

    **Progress:** {_done} / {_n} annotated &nbsp;|&nbsp; remaining: {_n - _done}
    &nbsp;&nbsp; **Current row:** {_idx}
    """)
    return


@app.cell
def nav_controls(mo, current_idx, set_current_idx, done_indices, inp_df):
    _n = len(inp_df)
    _done = done_indices()
    _idx = current_idx()

    def _go_prev(_):
        i = _idx - 1
        while i >= 0 and i in _done:
            i -= 1
        if i >= 0:
            set_current_idx(i)

    def _go_next(_):
        i = _idx + 1
        while i < _n and i in _done:
            i += 1
        if i < _n:
            set_current_idx(i)

    _prev = mo.ui.button(label="← Prev", on_click=_go_prev)
    _next = mo.ui.button(label="Next →", on_click=_go_next)
    _jump = mo.ui.number(
        value=_idx,
        start=0,
        stop=_n - 1,
        step=1,
        label="Jump to row",
        on_change=set_current_idx,
    )
    mo.hstack([_prev, _next, _jump])
    return


@app.cell
def row_display(mo, current_idx, inp_df):
    _idx = current_idx()
    _inp = inp_df.iloc[_idx]

    try:
        _, _verb_tokens, _verb_ids = verb_only_fields(_inp["construction"], _inp["tokens"], _inp["token_ids"])
        _inp_html = highlight_sentence(_inp["sentence_tokens"], _verb_ids, _inp["sentence_token_ids"])
    except Exception as e:
        _verb_tokens = _verb_ids = "(unresolved)"
        _inp_html = f"(highlight error: {e})"

    mo.vstack(
        [
            mo.md(f"**Row {_idx}** &nbsp;|&nbsp; verb: `{_inp['verb']}` &nbsp;|&nbsp; `{_inp['txt_file']}`"),
            mo.md("**INPUT**"),
            mo.Html(f"<p style='line-height:1.8'>{_inp_html}</p>"),
            mo.md(f"""\
| field | value |
|---|---|
| tokens | `{_verb_tokens}` |
| token\\_ids | `{_verb_ids}` |
"""),
        ]
    )
    return


@app.cell
def annotation_form(mo, current_idx, inp_df):
    _idx = current_idx()
    _inp = inp_df.iloc[_idx]

    try:
        _construction, _tokens, _token_ids = verb_only_fields(_inp["construction"], _inp["tokens"], _inp["token_ids"])
        _error = None
    except Exception as e:
        _construction, _tokens, _token_ids = "v", "[]", "[]"
        _error = e

    form = (
        mo.md("""\
| field | edit |
|---|---|
| construction | {construction} |
| tokens | {tokens} |
| token\\_ids | {token_ids} |
""")
        .batch(
            construction=mo.ui.text(value=_construction),
            tokens=mo.ui.text(value=_tokens),
            token_ids=mo.ui.text(value=_token_ids),
        )
        .form(submit_button_label="💾 Save & Next")
    )

    if _error is None:
        _view = form
    else:
        _view = mo.vstack(
            [
                mo.callout(
                    mo.md(
                        f"**Could not resolve the verb slot** — {_error}\n\n"
                        "The fields below were left empty. Fill them in manually before saving."
                    ),
                    kind="danger",
                ),
                form,
            ]
        )
    _view
    return (form,)


@app.cell
def save_logic(
    form,
    mo,
    pd,
    current_idx,
    set_current_idx,
    done_indices,
    set_done_indices,
    inp_df,
    OUTPUT_FILE,
):
    mo.stop(form.value is None)

    _idx = current_idx()
    _inp = inp_df.iloc[_idx]
    _vals = form.value

    _row = {
        "_row_idx": _idx,
        "verb": _inp["verb"],
        "construction": _vals["construction"],
        "tokens": _vals["tokens"],
        "token_ids": _vals["token_ids"],
        "sentence": _inp["sentence"],
        "sentence_tokens": _inp["sentence_tokens"],
        "sentence_token_ids": _inp["sentence_token_ids"],
        "txt_file": _inp["txt_file"],
        "note": _inp["note"],
    }

    _new_df = pd.DataFrame([_row])
    if OUTPUT_FILE.is_file():
        _existing = pd.read_csv(OUTPUT_FILE)
        _existing = _existing[_existing["_row_idx"] != _idx]
        _out = pd.concat([_existing, _new_df], ignore_index=True).sort_values("_row_idx")
    else:
        _out = _new_df
    _out.to_csv(OUTPUT_FILE, index=False)

    _new_done = done_indices() | {_idx}
    set_done_indices(_new_done)

    _n = len(inp_df)
    set_current_idx(find_next_unannotated(_idx, _n, _new_done))

    if len(_new_done) >= _n:
        mo.callout(mo.md("🎉 **All rows annotated!**"), kind="success")
    return


if __name__ == "__main__":
    app.run()
