"""Обучение и честная оценка моделей (walk-forward), сохранение финальной модели.

Запуск:  python train.py
Результат: models/hybrid.joblib, reports/metrics*.csv, reports/backtest.parquet, reports/*.png
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.arps import add_arps_feature
from src.data import ROOT, load_clean
from src.features import H_TRAIN, MAX_H, all_features, cutoff_grid, make_examples
from src.model import BUCKETS, HybridForecaster, QuantileForecaster

MODELS_DIR = ROOT / "models"
REPORTS = ROOT / "reports"

# Walk-forward: модель учится только на прошлом и проверяется на следующем полугодии.
FOLDS = [
    ("2014-07-01", "2015-01-01"),
    ("2015-01-01", "2015-07-01"),
    ("2015-07-01", "2016-01-01"),
    ("2016-01-01", "2016-09-18"),
]
TEST_STEP = 14       # срезы в тестовом периоде раз в 2 недели
TRAIN_STEP = 7
CAL_YEARS = 3        # сколько лет перед тестом используем для подбора весов смешивания и калибровки
REPORT_BUCKETS = [(1, 7, "1–7 сут"), (8, 30, "8–30 сут"), (31, 90, "31–90 сут"), (91, 180, "91–180 сут")]
MODEL_NAMES = {"pred_naive": "Наивный (ср. 30 сут)", "pred_arps": "Арпс (DCA)",
               "ml_p50": "LightGBM", "p50": "Гибрид LightGBM + Арпс"}


def train_examples(df, feats, until):
    until = pd.Timestamp(until)
    ex = make_examples(df, feats, cutoff_grid(df, end=until, step_days=TRAIN_STEP), H_TRAIN)
    return ex[ex["target_date"] < until]  # цель тоже строго в прошлом — без утечки


def holdout_examples(df, feats, start, end, step=TEST_STEP, targets_before=None):
    cut = cutoff_grid(df, start=start, end=pd.Timestamp(end) - pd.Timedelta(days=1), step_days=step)
    ex = make_examples(df, feats, cut, range(1, MAX_H + 1))
    if targets_before is not None:
        ex = ex[ex["target_date"] < pd.Timestamp(targets_before)]
    return add_arps_feature(ex, df)


def fit_hybrid(df, feats, until):
    """Гибрид, обученный до `until`.

    Веса смешивания и conformal-поправки подбираются на CAL_YEARS годах перед `until`:
    каждый год прогнозирует модель, обученная только до его начала (expanding window).
    Так прогнозы для подбора честные (вне выборки), а модель по силе близка к итоговой.
    """
    until = pd.Timestamp(until)
    parts = []
    for k in range(CAL_YEARS, 0, -1):
        y0 = until - pd.Timedelta(days=365 * k)
        y1 = until - pd.Timedelta(days=365 * (k - 1))
        tr = train_examples(df, feats, y0)
        ex = holdout_examples(df, feats, y0, y1, targets_before=until)
        if len(tr) < 1000 or ex.empty:
            continue
        L = QuantileForecaster().fit(tr).predict_log(ex)
        parts.append(ex.assign(L_p10=L["p10"], L_p50=L["p50"], L_p90=L["p90"]))
    model = HybridForecaster(QuantileForecaster().fit(train_examples(df, feats, until)))
    if parts:
        model.tune(pd.concat(parts, ignore_index=True))
    return model


def backtest(df, feats):
    rows = []
    for k, (start, end) in enumerate(FOLDS, 1):
        t0 = time.time()
        model = fit_hybrid(df, feats, start)
        ex = holdout_examples(df, feats, start, end)
        ex = ex.join(model.predict_rate(ex))
        raw = model.predict_rate(ex, calibrated=False)
        ex["raw_p10"], ex["raw_p90"] = raw["p10"], raw["p90"]
        ex["ml_p50"] = model.ml.predict_rate(ex)["p50"]
        ex["pred_naive"] = ex["base"]
        ex["fold"] = k
        rows.append(ex)
        w = ", ".join(f"{lo}-{hi}:{model.w[(lo, hi)]:.1f}" for lo, hi in BUCKETS)
        print(f"fold {k} [{start} .. {end}): test={len(ex):>6}  вес ML по горизонтам [{w}]  {time.time() - t0:.1f}s")
    return pd.concat(rows, ignore_index=True)


def wape(b, col):
    return 100 * (b[col] - b["rate"]).abs().sum() / b["rate"].sum()


def metrics(bt: pd.DataFrame) -> pd.DataFrame:
    out = []
    for lo, hi, label in REPORT_BUCKETS + [(1, MAX_H, "все 1–180")]:
        b = bt[(bt["h"] >= lo) & (bt["h"] <= hi)]
        row = {"горизонт": label}
        for col, name in MODEL_NAMES.items():
            row[f"WAPE {name}, %"] = wape(b, col)
        for col, name in MODEL_NAMES.items():
            row[f"MAE {name}, м³/сут"] = (b[col] - b["rate"]).abs().mean()
        row["покрытие P10–P90 без калибровки, %"] = 100 * ((b["rate"] >= b["raw_p10"]) & (b["rate"] <= b["raw_p90"])).mean()
        row["покрытие P10–P90 с калибровкой, %"] = 100 * ((b["rate"] >= b["p10"]) & (b["rate"] <= b["p90"])).mean()
        out.append(row)
    return pd.DataFrame(out)


def cumulative_error(bt: pd.DataFrame, horizon: int = 90) -> pd.DataFrame:
    """Ошибка накопленной добычи за первые `horizon` суток после среза (по рабочим дням)."""
    g = bt[bt["h"] <= horizon].groupby(["well", "cutoff"])[["rate", *MODEL_NAMES]].sum()
    return pd.DataFrame({
        "модель": list(MODEL_NAMES.values()),
        f"ошибка накопленной добычи за {horizon} сут, %": [
            100 * (g[c] - g["rate"]).abs().sum() / g["rate"].sum() for c in MODEL_NAMES],
    })


def per_well(bt: pd.DataFrame) -> pd.DataFrame:
    return bt.groupby("well").apply(
        lambda b: pd.Series({name: wape(b, c) for c, name in MODEL_NAMES.items()}),
        include_groups=False).round(1)


def plots(bt, model, df):
    REPORTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bt = bt.assign(hb=((bt["h"] - 1) // 15 + 1) * 15)
    for col, name in MODEL_NAMES.items():
        w = bt.groupby("hb").apply(lambda b: wape(b, col), include_groups=False)
        ax.plot(w.index, w.values, marker="o", lw=2.5 if col == "p50" else 1.3, label=name)
    ax.set_xlabel("горизонт прогноза, сут"); ax.set_ylabel("WAPE, % (меньше — лучше)")
    ax.set_title("Ошибка прогноза дебита по горизонту, walk-forward 2014–2016")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(REPORTS / "wape_by_horizon.png", dpi=150); plt.close(fig)

    imp = model.ml.feature_importance().head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values / imp.values.sum() * 100)
    ax.set_xlabel("доля gain, %"); ax.set_title("Важность признаков (LightGBM P50)")
    fig.tight_layout(); fig.savefig(REPORTS / "feature_importance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for w, g in df.groupby("well"):
        s = g.set_index("date")["rate"].rolling(30, min_periods=5).median()
        ax.plot(s.index, s.values, label=w, lw=1.2)
    ax.set_ylabel("дебит нефти, м³/сут (медиана 30 сут)")
    ax.set_title("Volve: история дебита добывающих скважин")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(REPORTS / "history.png", dpi=150); plt.close(fig)


def main():
    df = load_clean(rebuild=True)
    feats = all_features(df)
    print(f"данные: {len(df)} суток, скважины: {', '.join(sorted(df['well'].unique()))}")

    bt = backtest(df, feats)
    REPORTS.mkdir(exist_ok=True)
    bt.to_parquet(REPORTS / "backtest.parquet", index=False)

    m, ce, pw = metrics(bt), cumulative_error(bt), per_well(bt)
    m.round(1).to_csv(REPORTS / "metrics.csv", index=False, encoding="utf-8-sig")
    ce.round(1).to_csv(REPORTS / "metrics_cumulative.csv", index=False, encoding="utf-8-sig")
    pw.to_csv(REPORTS / "metrics_per_well.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    show = ["горизонт"] + [c for c in m.columns if c.startswith("WAPE") or c.startswith("покрытие")]
    print("\n", m[show].round(1).to_string(index=False))
    print("\n", ce.round(1).to_string(index=False))
    print("\nWAPE по скважинам, %\n", pw.to_string())

    final = fit_hybrid(df, feats, df["date"].max() + pd.Timedelta(days=1))
    MODELS_DIR.mkdir(exist_ok=True)
    final.save(MODELS_DIR / "hybrid.joblib")
    (MODELS_DIR / "hybrid_params.json").write_text(json.dumps({
        "вес ML по горизонтам": {f"{lo}-{hi}": final.w[(lo, hi)] for lo, hi in BUCKETS},
        "conformal-поправки (лог)": {f"{lo}-{hi}": final.cal[(lo, hi)] for lo, hi in BUCKETS},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    plots(bt, final, df)
    print("\nготово: models/hybrid.joblib, reports/")


if __name__ == "__main__":
    main()
