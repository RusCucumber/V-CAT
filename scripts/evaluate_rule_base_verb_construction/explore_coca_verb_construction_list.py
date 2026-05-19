import marimo

__generated_with = "0.22.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import ast
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return Path, ast, mo, pd


@app.cell
def _(Path):
    repo_root = Path(__file__).resolve().parents[2]
    DATA_DIR = repo_root / "data/processed/extract_verb_construction_from_coca/verb_construction_lists"
    return DATA_DIR, repo_root


@app.cell
def _(DATA_DIR, mo):
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    mo.stop(
        len(csv_files) == 0,
        mo.callout(mo.md(f"CSV ファイルが見つかりません: `{DATA_DIR}`"), kind="danger"),
    )
    dropdown = mo.ui.dropdown(
        options={p.stem: p for p in csv_files},
        label="verb construction リストを選択",
    )
    dropdown


@app.cell
def _(dropdown, mo, pd):
    mo.stop(
        dropdown.value is None,
        mo.callout(mo.md("CSV ファイルを選択してください。"), kind="warn"),
    )
    df = pd.read_csv(dropdown.value)
    return (df,)


@app.cell
def _(df, dropdown, mo):
    n_unique_constructions = df["construction"].nunique()
    mo.vstack(
        [
            mo.md(f"## `{dropdown.value.name}` — {len(df):,} 行"),
            mo.md(f"**N Unique Constructions**: {n_unique_constructions:,}"),
            mo.ui.dataframe(df),
        ]
    )


@app.cell
def _(repo_root, mo, pd):
    TOKEN_TABLE_PATH = (
        repo_root / "data/processed/extract_verb_construction_from_coca/coca_sample_cleaned_token_table.csv"
    )
    mo.stop(
        not TOKEN_TABLE_PATH.exists(),
        mo.callout(mo.md(f"ファイルが見つかりません: `{TOKEN_TABLE_PATH}`"), kind="danger"),
    )
    token_df = pd.read_csv(TOKEN_TABLE_PATH)
    return TOKEN_TABLE_PATH, token_df


@app.cell
def _(mo):
    verb_input = mo.ui.text(placeholder="例: run", label="Verb")
    const_input = mo.ui.text(placeholder="例: v-obj", label="Construction")
    resample_button = mo.ui.run_button(label="Sample Sentences")
    mo.hstack([verb_input, const_input, resample_button])
    return const_input, resample_button, verb_input


@app.cell
def _(ast, const_input, dropdown, mo, resample_button, token_df, verb_input):
    mo.stop(
        not verb_input.value or not const_input.value,
        mo.callout(mo.md("Verb と Construction を入力してください。"), kind="warn"),
    )

    resample_button.value

    stem = dropdown.value.stem
    genre_prefix = stem.rsplit("_verb_construction_list", 1)[0]
    is_genre_file = genre_prefix.startswith("text_")

    mask = (token_df["verb"] == verb_input.value) & (token_df["construction"] == const_input.value)
    if is_genre_file:
        mask &= token_df["txt_file"].str.startswith(genre_prefix)
    filtered = token_df[mask]

    mo.stop(
        len(filtered) == 0,
        mo.callout(mo.md("一致する例文がありません。"), kind="warn"),
    )

    n_sample = min(5, len(filtered))
    sampled = filtered.sample(n_sample)

    def _highlight(row):
        try:
            s_tokens = ast.literal_eval(row["sentence_tokens"])
            s_ids = ast.literal_eval(row["sentence_token_ids"])
            t_ids = set(ast.literal_eval(row["token_ids"]))
        except Exception:
            return row.get("sentence", "")
        parts = [
            f'<mark style="display:inline">{tok}</mark>' if sid in t_ids else tok for tok, sid in zip(s_tokens, s_ids)
        ]
        return f'<p style="line-height:1.8">{" ".join(parts)}</p>'

    items = [mo.md(f"**フィルタ件数**: {len(filtered):,} 件 | サンプル: {n_sample} 件")]
    for _, _row in sampled.iterrows():
        items.append(
            mo.vstack(
                [
                    mo.md(
                        f"**Verb**: {_row['verb']} | **Construction**: {_row['construction']}"
                        f" | **File**: {_row['txt_file']}"
                    ),
                    mo.Html(_highlight(_row)),
                ]
            )
        )
    mo.vstack(items)


if __name__ == "__main__":
    app.run()
