import marimo

__generated_with = "0.23.4"
app = marimo.App()

with app.setup:
    COCA_DIR = Path(__file__).parent.parent.parent / "data" / "external" / "coca-samples-text"
    coca_files = sorted(COCA_DIR.glob("*.txt"))


@app.cell
def base_imports():
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    return Path, mo, pd


@app.cell
def count_words(pd):
    from vsf_freq_counter.pipeline.document_loader import COCATxtFileDocumentLoader

    loader = COCATxtFileDocumentLoader(concat_sentences=False)
    records = []
    for path in coca_files:
        corpus = path.stem.replace("text_", "")
        sentences = loader.load_document(path)
        records.append({
            "corpus": corpus,
            "sentence_count": len(sentences),
            "word_count": len(" ".join(sentences).split()),
        })

    df = pd.DataFrame(records).sort_values("word_count", ascending=False).reset_index(drop=True)
    total = pd.DataFrame([{
        "corpus": "Total",
        "sentence_count": df["sentence_count"].sum(),
        "word_count": df["word_count"].sum(),
    }])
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

    csv_path = Path(__file__).parent.parent.parent / "data" / "processed" / "llm_training" / "input_sample.csv"
    df_eval_raw = pd.read_csv(csv_path)

    df_unique = df_eval_raw.drop_duplicates(subset="sentence").reset_index(drop=True)

    sentence_count = len(df_unique)
    word_count = df_unique["sentence_tokens"].apply(lambda s: len(ast.literal_eval(s))).sum()

    df_eval_summary = pd.DataFrame([{
        "dataset": "input_sample",
        "sentence_count": sentence_count,
        "word_count": int(word_count),
    }])

    mo.vstack([
        mo.md("## Evaluation Data (input_sample.csv)"),
        mo.ui.table(df_eval_summary),
    ])
    return


if __name__ == "__main__":
    app.run()
