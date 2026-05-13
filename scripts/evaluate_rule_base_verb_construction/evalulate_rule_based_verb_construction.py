import marimo

__generated_with = "0.22.4"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

    return Path, accuracy_score, classification_report, mo, pd, precision_recall_fscore_support


@app.cell
def _(Path):
    repo_root = Path(__file__).resolve().parents[2]
    INPUT_PATH = repo_root / "data/processed/llm_training/input_sample.csv"
    # MEMO: 2026-05-08 時点の最新データに更新
    INPUT_PATH = repo_root / "data/processed/llm_training/input_sample_20260508.csv"
    GT_PATH = repo_root / "data/processed/llm_training/balanced_sample_manual.csv"
    return GT_PATH, INPUT_PATH


@app.cell
def _(GT_PATH, INPUT_PATH, Path, mo, pd):
    mo.stop(
        not Path(INPUT_PATH).exists(),
        mo.callout(mo.md(f"ファイルが見つかりません: `{INPUT_PATH}`"), kind="danger"),
    )
    mo.stop(
        not Path(GT_PATH).exists(),
        mo.callout(mo.md(f"ファイルが見つかりません: `{GT_PATH}`"), kind="danger"),
    )
    input_df = pd.read_csv(INPUT_PATH)
    gt_df = pd.read_csv(GT_PATH)
    return gt_df, input_df


@app.cell
def _(GT_PATH, INPUT_PATH, gt_df, input_df, mo):
    mo.md(f"""
    # ルールベース Verb Construction 抽出精度評価

    | | ファイル | 行数 |
    |---|---|---|
    | 予測値 | `{INPUT_PATH}` | {len(input_df):,} 行 |
    | 正解データ | `{GT_PATH}` | {len(gt_df):,} 行 |

    **評価方法**: `construction` 列の完全一致（多クラス分類として accuracy / macro precision / recall / F1 を算出）
    """)


@app.cell
def _(gt_df, input_df, pd, mo):
    eval_df = input_df.copy()
    eval_df["gt_construction"] = gt_df.set_index("_row_idx")["construction"].values
    eval_df["is_match"] = eval_df["construction"] == eval_df["gt_construction"]

    def _categorize(row):
        pred = "" if pd.isna(row.get("construction")) else str(row.get("construction"))
        gt = "" if pd.isna(row.get("gt_construction")) else str(row.get("gt_construction"))

        if pred == gt:
            return "exact_match"

        pred_parts = [p for p in pred.split("-") if p]
        gt_parts = [g for g in gt.split("-") if g]

        pred_set = set(pred_parts)
        gt_set = set(gt_parts)

        if pred_set.issuperset(gt_set) and pred_set != gt_set:
            return "pred_extra"
        if pred_set.issubset(gt_set) and pred_set != gt_set:
            return "pred_missing"
        return "other"

    eval_df = eval_df.copy()
    eval_df["comparison_category"] = eval_df.apply(_categorize, axis=1)

    order = ["exact_match", "pred_extra", "pred_missing", "other"]
    counts = eval_df["comparison_category"].value_counts().reindex(order, fill_value=0)

    table_df = pd.DataFrame(
        {
            "category_key": order,
            "日本語": [
                "完全一致",
                "予測に余計な要素が含まれる",
                "予測に要素が少ない",
                "それ以外",
            ],
            "count": [int(counts[k]) for k in order],
        }
    )

    mo.md("## construction 比較カテゴリ集計")
    mo.ui.dataframe(table_df)

    return eval_df, table_df


@app.cell
def _(accuracy_score, classification_report, eval_df, precision_recall_fscore_support):
    y_true = eval_df["gt_construction"]
    y_pred = eval_df["construction"]

    acc = accuracy_score(y_true, y_pred)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report_str = classification_report(y_true, y_pred, zero_division=0, digits=3)

    return acc, macro_f1, macro_precision, macro_recall, report_str


@app.cell
def _(acc, eval_df, macro_f1, macro_precision, macro_recall, mo):
    n_total = len(eval_df)
    n_match = int(eval_df["is_match"].sum())
    n_mismatch = n_total - n_match

    mo.md(f"""
    ## 評価結果サマリー

    | メトリクス | スコア |
    |---|---|
    | Accuracy | **{acc:.3f}** ({n_match} / {n_total} 件一致) |
    | Macro Precision | **{macro_precision:.3f}** |
    | Macro Recall | **{macro_recall:.3f}** |
    | Macro F1 | **{macro_f1:.3f}** |
    | 不一致件数 | {n_mismatch} 件 |
    """)


@app.cell
def _(mo, report_str):
    mo.md(f"""
    ## Per-class 詳細レポート

    ```
    {report_str}
    ```
    """)


@app.cell
def _(eval_df, mo):
    error_df = eval_df.loc[
        ~eval_df["is_match"],
        ["verb", "construction", "gt_construction", "sentence"],
    ].reset_index(drop=True)

    mo.vstack(
        [
            mo.md(f"## エラー分析（不一致行: {len(error_df)} 件）"),
            mo.ui.dataframe(error_df),
        ]
    )


if __name__ == "__main__":
    app.run()
