import marimo

__generated_with = "0.23.4"
app = marimo.App()


@app.cell
def base_imports():
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return Path, mo, pd


@app.cell
def coca_dir(Path):
    COCA_DIR = Path(__file__).parent.parent.parent / "data" / "external" / "coca-samples-text"
    coca_files = sorted(COCA_DIR.glob("*.txt"))
    return (coca_files,)


@app.cell
def count_words(coca_files, pd):
    from vsf_freq_counter.pipeline.document_loader import COCATxtFileDocumentLoader

    loader = COCATxtFileDocumentLoader(concat_sentences=False, simple_sentence_splitting=True)
    _records = []
    for path in coca_files:
        corpus = path.stem.replace("text_", "")
        sentences = loader.load_document(path)
        _records.append(
            {
                "corpus": corpus,
                "sentence_count": len(sentences),
                "word_count": len(" ".join(sentences).split()),
            }
        )

    df = pd.DataFrame(_records).sort_values("word_count", ascending=False).reset_index(drop=True)
    total = pd.DataFrame(
        [
            {
                "corpus": "Total",
                "sentence_count": df["sentence_count"].sum(),
                "word_count": df["word_count"].sum(),
            }
        ]
    )
    df_with_total = pd.concat([df, total], ignore_index=True)
    return df, df_with_total


@app.cell
def display(df, df_with_total, mo):
    import altair as alt

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("corpus:N", sort="-y", title="Corpus"),
            y=alt.Y("word_count:Q", title="Word Count"),
            tooltip=["corpus", "sentence_count", "word_count"],
        )
        .properties(title="COCA Corpus Word Count")
    )

    mo.vstack([mo.ui.table(df_with_total), mo.as_html(chart)])
    return


@app.cell
def eval_data(Path, mo, pd):
    import ast

    _csv_path = Path(__file__).parent.parent.parent / "data" / "processed" / "llm_training" / "input_sample.csv"
    df_eval_raw = pd.read_csv(_csv_path)

    df_unique = df_eval_raw.drop_duplicates(subset="sentence").reset_index(drop=True)

    sentence_count = len(df_unique)
    word_count = df_unique["sentence_tokens"].apply(lambda s: len(ast.literal_eval(s))).sum()

    df_eval_summary = pd.DataFrame(
        [
            {
                "dataset": "input_sample",
                "sentence_count": sentence_count,
                "word_count": int(word_count),
            }
        ]
    )

    mo.vstack(
        [
            mo.md("## Evaluation Data (input_sample.csv)"),
            mo.ui.table(df_eval_summary),
        ]
    )
    return


@app.cell
def verb_freq_bands(Path, mo, pd):
    import re

    _csv_path = Path(__file__).parent.parent.parent / "data" / "processed" / "llm_training" / "input_sample.csv"
    _bnc_path = Path(__file__).parent.parent.parent / "data" / "external" / "BNC_COCA_lists.xlsx"

    _df_input = pd.read_csv(_csv_path)
    _unique_verbs = sorted(_df_input["verb"].dropna().unique())

    _bnc_df = pd.read_excel(_bnc_path, sheet_name="Sheet1")

    def _search_frequency_band(verb, df_bnc):
        row = df_bnc[df_bnc["Headword "] == verb]
        if not row.empty:
            return row.iloc[0]["List "]

        pattern = rf"(?:^|,\s){re.escape(verb)}\s\(\d+\)(?:,|$)"
        mask = df_bnc["Related forms"].str.contains(pattern, regex=True, na=False)
        row_rel = df_bnc[mask]
        if not row_rel.empty:
            return row_rel.iloc[0]["List "]

        return "not found"

    _records = []
    for _verb in _unique_verbs:
        _band = _search_frequency_band(_verb, _bnc_df)
        _records.append({"verb": _verb, "frequency_band": _band})

    df_bands = pd.DataFrame(_records)

    def _band_sort_key(band):
        if band == "not found":
            return 99999
        return int(band.replace("k", "")) * 1000

    df_bands["_sort"] = df_bands["frequency_band"].map(_band_sort_key)
    df_bands = df_bands.sort_values(["_sort", "verb"]).drop(columns="_sort").reset_index(drop=True)

    mo.vstack(
        [
            mo.md("## Verb Frequency Bands (BNC/COCA Word Family List)"),
            mo.ui.table(df_bands),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
