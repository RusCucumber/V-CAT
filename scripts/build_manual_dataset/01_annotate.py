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
            mo.md("Select the folder containing `balanced_sample.csv` and `input_sample.csv`."),
            dir_browser,
        ]
    )
    return DEFAULT_DIR, dir_browser


@app.cell
def load_data(mo, pd, Path, DEFAULT_DIR, dir_browser):
    _selected = dir_browser.value
    INPUT_DIR = Path(_selected[0].path) if _selected else DEFAULT_DIR

    BALANCED_FILE = INPUT_DIR / "balanced_sample.csv"
    INPUT_FILE = INPUT_DIR / "input_sample.csv"
    OUTPUT_FILE = INPUT_DIR / "balanced_sample_manual.csv"

    _missing = [_f.name for _f in (BALANCED_FILE, INPUT_FILE) if not _f.is_file()]
    mo.stop(
        bool(_missing),
        mo.callout(
            mo.md(f"**Missing in `{INPUT_DIR}`:** {', '.join(f'`{_m}`' for _m in _missing)}"),
            kind="warn",
        ),
    )

    bs_df = pd.read_csv(BALANCED_FILE)
    inp_df = pd.read_csv(INPUT_FILE)

    mo.stop(
        len(bs_df) != len(inp_df),
        mo.callout(
            mo.md(
                f"**Row count mismatch** — `{BALANCED_FILE.name}`: {len(bs_df)}, "
                f"`{INPUT_FILE.name}`: {len(inp_df)}. The two files must be row-aligned."
            ),
            kind="danger",
        ),
    )

    if OUTPUT_FILE.is_file():
        _manual = pd.read_csv(OUTPUT_FILE)
        initial_done: set[int] = set(_manual["_row_idx"].tolist())
    else:
        initial_done = set()

    return bs_df, inp_df, INPUT_DIR, OUTPUT_FILE, initial_done


@app.cell
def state_init(mo, bs_df, initial_done):
    done_indices, set_done_indices = mo.state(initial_done)
    _first = next((i for i in range(len(bs_df)) if i not in initial_done), 0)
    current_idx, set_current_idx = mo.state(_first)
    use_input_flag, set_use_input_flag = mo.state(False)
    return current_idx, set_current_idx, done_indices, set_done_indices, use_input_flag, set_use_input_flag


@app.cell
def header(mo, current_idx, done_indices, bs_df, INPUT_DIR):
    _n = len(bs_df)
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
def nav_controls(mo, current_idx, set_current_idx, done_indices, bs_df, set_use_input_flag):
    _n = len(bs_df)
    _done = done_indices()
    _idx = current_idx()

    def _go_prev(_):
        set_use_input_flag(False)
        i = _idx - 1
        while i >= 0 and i in _done:
            i -= 1
        if i >= 0:
            set_current_idx(i)

    def _go_next(_):
        set_use_input_flag(False)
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
def row_display(mo, current_idx, bs_df, inp_df):
    _idx = current_idx()
    _bs = bs_df.iloc[_idx]
    _inp = inp_df.iloc[_idx]

    try:
        _inp_html = highlight_sentence(_inp["sentence_tokens"], _inp["token_ids"], _inp["sentence_token_ids"])
    except Exception as e:
        _inp_html = f"(highlight error: {e})"

    try:
        _bs_html = highlight_sentence(_bs["sentence_tokens"], _bs["token_ids"], _bs["sentence_token_ids"])
    except Exception as e:
        _bs_html = f"(highlight error: {e})"

    _inp_panel = mo.vstack(
        [
            mo.md("**INPUT (original)**"),
            mo.Html(f"<p style='line-height:1.8'>{_inp_html}</p>"),
            mo.md(f"""\
| field | value |
|---|---|
| construction | `{_inp["construction"]}` |
| tokens | `{_inp["tokens"]}` |
| token\\_ids | `{_inp["token_ids"]}` |
"""),
        ]
    )

    _bs_panel = mo.vstack(
        [
            mo.md("**BALANCED (LLM annotated)**"),
            mo.Html(f"<p style='line-height:1.8'>{_bs_html}</p>"),
            mo.md(f"""\
| field | value |
|---|---|
| construction | `{_bs["construction"]}` |
| tokens | `{_bs["tokens"]}` |
| token\\_ids | `{_bs["token_ids"]}` |
| is\\_correct | `{int(_bs["is_correct"])}` |
| is\\_fixed | `{int(_bs["is_fixed"])}` |
"""),
        ]
    )

    _has_gap = int(_bs["is_correct"]) == 1 and (
        _bs["tokens"] != _inp["tokens"] or _bs["token_ids"] != _inp["token_ids"]
    )
    _gap_alert = (
        mo.callout(
            mo.md(f"""\
**⚠️ Token gap** — `is_correct=1` but tokens/token\\_ids differ from original

| | tokens | token\\_ids |
|---|---|---|
| balanced | `{_bs["tokens"]}` | `{_bs["token_ids"]}` |
| input | `{_inp["tokens"]}` | `{_inp["token_ids"]}` |
"""),
            kind="warn",
        )
        if _has_gap
        else mo.md("")
    )

    mo.vstack(
        [
            mo.md(f"**Row {_idx}** &nbsp;|&nbsp; verb: `{_bs['verb']}` &nbsp;|&nbsp; `{_bs['txt_file']}`"),
            mo.hstack([_inp_panel, _bs_panel], widths="equal"),
            _gap_alert,
        ]
    )
    return


@app.cell
def use_input_button(mo, set_use_input_flag):
    _btn = mo.ui.button(
        label="Use Input ↓",
        on_click=lambda _: set_use_input_flag(True),
    )
    _btn
    return


@app.cell
def annotation_form(mo, current_idx, bs_df, inp_df, use_input_flag):
    _idx = current_idx()
    _bs = bs_df.iloc[_idx]
    _use_input = use_input_flag()
    _src = inp_df.iloc[_idx] if _use_input else _bs
    _is_correct_val = 1 if _use_input else int(_bs["is_correct"])
    _is_fixed_val = 0 if _use_input else int(_bs["is_fixed"])

    form = (
        mo.md("""\
| field | edit |
|---|---|
| construction | {construction} |
| tokens | {tokens} |
| token\\_ids | {token_ids} |
| is\\_correct | {is_correct} |
| is\\_fixed | {is_fixed} |
""")
        .batch(
            construction=mo.ui.text(value=str(_src["construction"])),
            tokens=mo.ui.text(value=str(_src["tokens"])),
            token_ids=mo.ui.text(value=str(_src["token_ids"])),
            is_correct=mo.ui.number(value=_is_correct_val, start=0, stop=1, step=1),
            is_fixed=mo.ui.number(value=_is_fixed_val, start=0, stop=1, step=1),
        )
        .form(submit_button_label="💾 Save & Next")
    )
    form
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
    bs_df,
    OUTPUT_FILE,
    set_use_input_flag,
):
    mo.stop(form.value is None)

    _idx = current_idx()
    _bs = bs_df.iloc[_idx]
    _vals = form.value

    _row = {
        "_row_idx": _idx,
        "verb": _bs["verb"],
        "construction": _vals["construction"],
        "tokens": _vals["tokens"],
        "token_ids": _vals["token_ids"],
        "sentence": _bs["sentence"],
        "sentence_tokens": _bs["sentence_tokens"],
        "sentence_token_ids": _bs["sentence_token_ids"],
        "txt_file": _bs["txt_file"],
        "is_correct": int(_vals["is_correct"]),
        "is_fixed": int(_vals["is_fixed"]),
        "note": _bs["note"],
    }

    _new_df = pd.DataFrame([_row])
    if OUTPUT_FILE.exists():
        _existing = pd.read_csv(OUTPUT_FILE)
        _existing = _existing[_existing["_row_idx"] != _idx]
        _out = pd.concat([_existing, _new_df], ignore_index=True).sort_values("_row_idx")
    else:
        _out = _new_df
    _out.to_csv(OUTPUT_FILE, index=False)

    _new_done = done_indices() | {_idx}
    set_done_indices(_new_done)
    set_use_input_flag(False)

    _n = len(bs_df)
    set_current_idx(find_next_unannotated(_idx, _n, _new_done))

    if len(_new_done) >= _n:
        mo.callout(mo.md("🎉 **All rows annotated!**"), kind="success")
    return


if __name__ == "__main__":
    app.run()
