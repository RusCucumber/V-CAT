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
    """Reduce a pre-annotated row to its verb slot: (role, "['verb']", "[id]").

    `role` is whichever of "v" / "vcop" is present in `construction`.
    """
    from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval

    toks: list[str] = str_safe_literal_list_eval(tokens)
    ids: list[int] = int_safe_literal_list_eval(token_ids)

    parts = split_construction(construction)
    verb_roles_found = [p for p in parts if p in ("v", "vcop")]
    if len(verb_roles_found) != 1:
        raise ValueError(
            f"Expected exactly one verb slot (v/vcop) in construction {construction!r}, found {len(verb_roles_found)}"
        )

    role = verb_roles_found[0]
    idx = parts.index(role)
    if idx >= len(toks) or idx >= len(ids):
        raise ValueError(
            f"Verb slot {idx} of construction {construction!r} is out of range "
            f"for tokens {tokens!r} / token_ids {token_ids!r}"
        )

    return role, str([toks[idx]]), str([ids[idx]])


@app.function
def escape_markdown(text: str) -> str:
    """Escape a token so that a marimo widget label renders it literally.

    marimo runs widget labels through Python-Markdown, so a token such as `*` or
    `#` would otherwise be swallowed by the renderer and the annotator could no
    longer tell which token a dropdown belongs to. Only the characters
    Python-Markdown treats as escapable are escaped; anything else would show up
    as a stray backslash.
    """
    import re

    return re.sub(r"([\\`*_{}\[\]()>#+\-.!])", r"\\\1", text)


@app.function
def sentence_token_pairs(sentence_tokens: str, sentence_token_ids: str) -> list[tuple[str, int]]:
    """Pair each surface token of a sentence with its global token id."""
    from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval
    from vsf_freq_counter.common.value_checker import validate_all_lengths_same

    tokens: list[str] = str_safe_literal_list_eval(sentence_tokens)
    ids: list[int] = int_safe_literal_list_eval(sentence_token_ids)

    try:
        validate_all_lengths_same(tokens, ids)
    except ValueError as e:
        raise ValueError(f"Lengths mismatch: {e}") from e

    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate token ids in sentence_token_ids {sentence_token_ids!r}")

    return list(zip(tokens, ids))


@app.function
def verb_position(construction: str, tokens: str, token_ids: str, pairs: list[tuple[str, int]]) -> int:
    """Index into `pairs` of the token to be annotated as the verb."""
    from vsf_freq_counter.common.eval import int_safe_literal_list_eval

    verb_id = int_safe_literal_list_eval(verb_only_fields(construction, tokens, token_ids)[2])[0]
    for i, (_token, token_id) in enumerate(pairs):
        if token_id == verb_id:
            return i

    raise ValueError(f"Verb token id {verb_id} does not occur in the sentence")


@app.function
def derive_annotation(pairs: list[tuple[str, int]], roles: list[str | None]) -> tuple[str, str, str]:
    """Build (construction, tokens, token_ids) from the per-token slot choices.

    Selected tokens are taken in sentence order. `compound:prt` gets its bracket
    filled from its own surface form; every other bracket is left to the annotator.
    """
    selected = [(token, token_id, role) for (token, token_id), role in zip(pairs, roles) if role]

    slots = [f"{role}[{token}]" if role == "compound:prt" else role for token, _token_id, role in selected]
    tokens = [token for token, _token_id, _role in selected]
    token_ids = [token_id for _token, token_id, _role in selected]

    return "-".join(slots), str(tokens), str(token_ids)


@app.function
def resolve_default_dir(module_file: str):
    """Pick the folder-picker's starting directory.

    In a PyInstaller-frozen build, `__file__` points at a MEIPASS extraction
    path rather than a stable, user-relevant folder, so this falls back to
    the executable's directory instead.
    """
    import sys
    from pathlib import Path

    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(module_file).parent


@app.function
def find_next_unannotated(start: int, total: int, done: set[int]) -> int:
    for i in range(start + 1, total):
        if i not in done:
            return i
    for i in range(0, start + 1):
        if i not in done:
            return i
    return start


@app.function
def validate_annotation(construction: str, tokens: str, token_ids: str) -> None:
    """Raise ValueError if the annotation is not ready to be saved."""
    from vsf_freq_counter.common.eval import int_safe_literal_list_eval, str_safe_literal_list_eval

    if not construction:
        raise ValueError("No token selected yet.")

    slots = split_construction(construction)
    verb_slots = [s for s in slots if s in ("v", "vcop")]
    if len(verb_slots) != 1:
        raise ValueError(f"A construction needs exactly one `v`/`vcop` slot — {len(verb_slots)} selected.")

    toks = str_safe_literal_list_eval(tokens)
    ids = int_safe_literal_list_eval(token_ids)
    if not (len(slots) == len(toks) == len(ids)):
        raise ValueError(f"Slot/token/token_id count mismatch: {len(slots)} slots, {len(toks)} tokens, {len(ids)} ids")


@app.cell
def base_imports():
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return mo, pd, Path


@app.cell
def dir_picker(mo, Path):
    DEFAULT_DIR = resolve_default_dir(__file__)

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
        _verb_ids = verb_only_fields(_inp["construction"], _inp["tokens"], _inp["token_ids"])[2]
        _inp_html = highlight_sentence(_inp["sentence_tokens"], _verb_ids, _inp["sentence_token_ids"])
    except Exception as e:
        import html as _html_escape

        _inp_html = f"(highlight error: {_html_escape.escape(str(e))})"

    mo.vstack(
        [
            mo.md(f"**Row {_idx}** &nbsp;|&nbsp; verb: `{_inp['verb']}` &nbsp;|&nbsp; `{_inp['txt_file']}`"),
            mo.md("**INPUT**"),
            mo.Html(f"<p style='line-height:1.8'>{_inp_html}</p>"),
        ]
    )
    return


@app.cell
def slot_picker(mo, current_idx, inp_df):
    _idx = current_idx()
    _inp = inp_df.iloc[_idx]

    _pairs = sentence_token_pairs(_inp["sentence_tokens"], _inp["sentence_token_ids"])

    _verb_role: str | None = None
    try:
        _verb_role, _, _ = verb_only_fields(_inp["construction"], _inp["tokens"], _inp["token_ids"])
        _verb_pos = verb_position(_inp["construction"], _inp["tokens"], _inp["token_ids"], _pairs)
        _verb_note = mo.md("")
    except Exception as e:
        import html as _html_escape

        _verb_pos = None
        _verb_note = mo.callout(
            mo.md(
                f"**The verb slot could not be preselected** — {_html_escape.escape(str(e))}"
                "\n\nPick it yourself below."
            ),
            kind="danger",
        )

    slot_roles = mo.ui.array(
        [
            mo.ui.dropdown(
                options=["v", "vcop", "obj", "obl", "comp", "compound:prt"],
                value=_verb_role if _i == _verb_pos else None,
                allow_select_none=True,
                label=escape_markdown(_token),
            )
            for _i, (_token, _token_id) in enumerate(_pairs)
        ]
    )

    mo.vstack(
        [
            mo.md("### Slots"),
            mo.md("Give each token its slot in the construction. Leave every other token empty."),
            _verb_note,
            slot_roles.hstack(wrap=True, justify="start", gap=0.5),
        ]
    )
    return (slot_roles,)


@app.cell
def derive_slots(current_idx, inp_df, slot_roles):
    _idx = current_idx()
    _inp = inp_df.iloc[_idx]

    _pairs = sentence_token_pairs(_inp["sentence_tokens"], _inp["sentence_token_ids"])
    derived_construction, derived_tokens, derived_token_ids = derive_annotation(_pairs, list(slot_roles.value))

    return derived_construction, derived_tokens, derived_token_ids


@app.cell
def selection_preview(mo, current_idx, inp_df, derived_construction, derived_tokens, derived_token_ids):
    _idx = current_idx()
    _inp = inp_df.iloc[_idx]

    try:
        _html = highlight_sentence(_inp["sentence_tokens"], derived_token_ids, _inp["sentence_token_ids"])
    except Exception as e:
        import html as _html_escape

        _html = f"(highlight error: {_html_escape.escape(str(e))})"

    try:
        validate_annotation(derived_construction, derived_tokens, derived_token_ids)
        _note = mo.md("")
    except ValueError as e:
        _note = mo.callout(mo.md(str(e)), kind="warn")

    mo.vstack(
        [
            mo.md(f"**Derived construction:** `{derived_construction or '(none)'}`"),
            mo.Html(f"<p style='line-height:1.8'>{_html}</p>"),
            _note,
            mo.md("_Pick the slots first, then correct the fields below — brackets, lemmas — and save._"),
        ]
    )
    return


@app.cell
def annotation_form(mo, derived_construction, derived_tokens, derived_token_ids):
    form = (
        mo.md("""\
| field | edit |
|---|---|
| construction | {construction} |
| tokens | {tokens} |
| token\\_ids | {token_ids} |
""")
        .batch(
            construction=mo.ui.text(value=derived_construction),
            tokens=mo.ui.text(value=derived_tokens),
            token_ids=mo.ui.text(value=derived_token_ids),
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
    inp_df,
    OUTPUT_FILE,
):
    mo.stop(form.value is None)

    _idx = current_idx()
    _inp = inp_df.iloc[_idx]
    _vals = form.value

    try:
        validate_annotation(_vals["construction"], _vals["tokens"], _vals["token_ids"])
    except ValueError as e:
        mo.stop(True, mo.callout(mo.md(f"**Cannot save:** {e}"), kind="danger"))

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
