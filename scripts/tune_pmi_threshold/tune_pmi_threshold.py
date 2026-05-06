import marimo

__generated_with = "0.22.4"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd

    from vsf_freq_counter.pipeline.verb_construction_association_calculator import (
        VerbPrepositionMutualInformationCalculator,
    )
    from vsf_freq_counter.pipeline.verb_construction_correction_modules.rule_based_corrector import (
        _remove_low_pmi_obls,
    )

    return Path, VerbPrepositionMutualInformationCalculator, _remove_low_pmi_obls, mo, np, pd


@app.cell
def _(Path):
    repo_root = Path(__file__).resolve().parents[2]
    VAL_INPUT_PATH = repo_root / "data/processed/llm_training/input_sample.csv"
    VAL_GT_PATH = repo_root / "data/processed/llm_training/balanced_sample_manual.csv"
    return VAL_GT_PATH, VAL_INPUT_PATH


@app.cell
def _(VAL_GT_PATH, VAL_INPUT_PATH, Path, mo, pd):
    mo.stop(
        not Path(VAL_INPUT_PATH).exists(),
        mo.callout(mo.md(f"ファイルが見つかりません: `{VAL_INPUT_PATH}`"), kind="danger"),
    )
    mo.stop(
        not Path(VAL_GT_PATH).exists(),
        mo.callout(mo.md(f"ファイルが見つかりません: `{VAL_GT_PATH}`"), kind="danger"),
    )
    df_input = pd.read_csv(VAL_INPUT_PATH)
    df_gt = pd.read_csv(VAL_GT_PATH)
    mo.md(f"""
    ## データ読み込み

    | | ファイル | 行数 |
    |---|---|---|
    | input_sample.csv | `{VAL_INPUT_PATH.name}` | {len(df_input):,} 行 |
    | balanced_sample_manual    | `{VAL_GT_PATH.name}` | {len(df_gt):,} 行 |
    """)


@app.cell
def _(VerbPrepositionMutualInformationCalculator, df_input, pd):
    _df = df_input.copy()
    _df["verb_construction"] = _df["verb"] + "_" + _df["construction"]

    freq_table = (
        _df.groupby(["verb", "construction", "verb_construction"])
        .size()
        .rename("verb_construction_frequency")
        .to_frame()
    )
    freq_table["verb_frequency"] = freq_table.groupby("verb")["verb_construction_frequency"].transform("sum")
    freq_table["construction_frequency"] = freq_table.groupby("construction")["verb_construction_frequency"].transform(
        "sum"
    )

    enriched = VerbPrepositionMutualInformationCalculator().calculate(freq_table)
    pmi_map = enriched.drop(columns=["verb_construction_frequency", "verb_frequency", "construction_frequency"])

    return enriched, freq_table, pmi_map


@app.cell
def _(df_gt, df_input, pd):
    import re as _re

    _obl_pat = _re.compile(r"\bobl\[([a-z]+)\]")

    def _extract_obls(construction: str) -> set:
        return set(_obl_pat.findall(construction))

    assert len(df_input) == len(df_gt), "行数が一致しません"

    eval_base = pd.DataFrame(
        {
            "verb": df_input["verb"],
            "input_construction": df_input["construction"],
            "gt_construction": df_gt["construction"],
        }
    )
    eval_base["input_obls"] = eval_base["input_construction"].apply(_extract_obls)
    eval_base["gt_obls"] = eval_base["gt_construction"].apply(_extract_obls)
    eval_base["gt_removed_obls"] = eval_base.apply(lambda r: r["input_obls"] - r["gt_obls"], axis=1)
    eval_base["gt_kept_obls"] = eval_base.apply(lambda r: r["input_obls"] & r["gt_obls"], axis=1)

    n_rows_with_gt_removal = int((eval_base["gt_removed_obls"].apply(len) > 0).sum())

    return eval_base, n_rows_with_gt_removal


@app.cell
def _(eval_base, mo, n_rows_with_gt_removal):
    mo.md(f"""
    ## val データ概要

    - GT で obl が除去された行数: **{n_rows_with_gt_removal}** 行
    """)


@app.cell
def _(mo):
    threshold_slider = mo.ui.range_slider(
        start=-5.0,
        stop=10.0,
        step=0.5,
        value=[-2.0, 5.0],
        label="PMI 閾値の探索範囲",
    )
    threshold_slider


@app.cell
def _(_remove_low_pmi_obls, eval_base, mo, np, pmi_map, threshold_slider):
    import re as _re2

    _obl_pat2 = _re2.compile(r"\bobl\[([a-z]+)\]")

    def _extract_obls2(construction: str) -> set:
        return set(_obl_pat2.findall(construction))

    t_min, t_max = threshold_slider.value
    thresholds = np.arange(t_min, t_max + 0.01, 0.5)

    results = []
    for _t in thresholds:
        tp = 0
        fp = 0

        for _, row in eval_base.iterrows():
            verb = row["verb"]
            constr = row["input_construction"]
            key = (verb, constr, f"{verb}_{constr}")

            if key in pmi_map.index:
                pmi_row = pmi_map.loc[key]
                remover_construction = _remove_low_pmi_obls(constr, pmi_row, float(_t))
            else:
                remover_construction = constr

            remover_obls = _extract_obls2(constr) - _extract_obls2(remover_construction)
            gt_removed = row["gt_removed_obls"]
            gt_kept = row["gt_kept_obls"]

            tp += len(remover_obls & gt_removed)
            fp += len(remover_obls & gt_kept)

        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        results.append({"threshold": round(float(_t), 2), "tp": tp, "fp": fp, "precision": precision})

    import pandas as _pd2

    results_df = _pd2.DataFrame(results)
    mo.ui.dataframe(results_df)


@app.cell
def _(mo, results_df):
    best_row = results_df.loc[results_df["precision"].idxmax()]
    mo.md(f"""
    ## 結果サマリー

    | 閾値 | TP | FP | Precision |
    |---|---|---|---|
    {
        chr(10).join(
            f"| **{r['threshold']}** | {r['tp']} | {r['fp']} | {r['precision']:.4f} |"
            for _, r in results_df.iterrows()
        )
    }

    ---
    最高 Precision: **threshold = {best_row["threshold"]}**
    (precision = {best_row["precision"]:.4f}, TP={int(best_row["tp"])}, FP={int(best_row["fp"])})
    """)


if __name__ == "__main__":
    app.run()
