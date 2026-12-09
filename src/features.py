"""Признаки "на дату среза" (cutoff) и целевая переменная для прогноза на h суток вперёд.

Все признаки на дату T считаются ТОЛЬКО по данным до T включительно — иначе утечка из будущего.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "h", "log_base", "r7_rel", "r_last_rel", "r90_rel", "r180_rel",
    "slope30", "slope90", "slope180",
    "wcut30", "wcut_trend90", "gor30", "whp30", "dhp30", "choke30", "dp_choke30",
    "prod_share30", "days_since_prod", "log_age", "log_cum_oil",
]
# Пробовали добавлять прогноз Арпса как признак (arps_rel) — на 5 скважинах это не улучшило
# точность. Гибрид сделан смешиванием прогнозов с весом по горизонту (см. model.HybridForecaster).
# Горизонты, на которых учим модель (h — признак, поэтому прогноз можно строить на любой день 1..180)
H_TRAIN = [1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 75, 90, 105, 120, 150, 180]
MAX_H = 180


def _rolling_slope(y: pd.Series, mask: pd.Series, window: int, min_n: int) -> pd.Series:
    """Наклон линейной регрессии y(t) в скользящем окне только по рабочим дням (1/сут)."""
    t = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    m = mask.astype(float)
    yv = y.fillna(0.0) * m
    tv = t * m
    r = lambda s: s.rolling(window, min_periods=1).sum()
    n, st, sy, sty, stt = r(m), r(tv), r(yv), r(tv * yv), r(tv * tv)
    den = n * stt - st ** 2
    slope = (n * sty - st * sy) / den.replace(0, np.nan)
    return slope.where(n >= min_n)


def well_features(g: pd.DataFrame) -> pd.DataFrame:
    """Признаки на каждую дату для одной скважины (g — непрерывный суточный ряд)."""
    g = g.sort_values("date").reset_index(drop=True)
    rate, prod = g["rate"], g["producing"]
    f = pd.DataFrame({"date": g["date"], "well": g["well"]})

    r7 = rate.rolling(7, min_periods=3).mean()
    r30 = rate.rolling(30, min_periods=5).mean()
    r_last = rate.ffill()
    base = r30.fillna(r7)
    f["base"] = base
    f["log_base"] = np.log1p(base)
    lb = np.log1p(base)
    f["r7_rel"] = np.log1p(r7) - lb
    f["r_last_rel"] = np.log1p(r_last) - lb
    f["r90_rel"] = np.log1p(rate.rolling(90, min_periods=10).median()) - lb
    f["r180_rel"] = np.log1p(rate.rolling(180, min_periods=20).median()) - lb

    logr = np.log(rate.clip(lower=1.0))
    f["slope30"] = _rolling_slope(logr, prod, 30, 5)
    f["slope90"] = _rolling_slope(logr, prod, 90, 15)
    f["slope180"] = _rolling_slope(logr, prod, 180, 30)

    f["wcut30"] = g["wcut"].rolling(30, min_periods=5).mean()
    f["wcut_trend90"] = _rolling_slope(g["wcut"], prod & g["wcut"].notna(), 90, 15) * 30  # за месяц
    f["gor30"] = g["gor"].rolling(30, min_periods=5).median()
    for c in ["whp", "dhp", "choke", "dp_choke"]:
        f[f"{c}30"] = g[c].where(prod).rolling(30, min_periods=5).mean()
    f["prod_share30"] = prod.astype(float).rolling(30, min_periods=1).mean()

    last_prod_idx = pd.Series(np.where(prod, np.arange(len(g)), np.nan)).ffill()
    f["days_since_prod"] = np.arange(len(g)) - last_prod_idx
    first = prod.idxmax() if prod.any() else 0
    f["age"] = np.arange(len(g)) - first
    f["log_age"] = np.log1p(f["age"].clip(lower=0))
    f["log_cum_oil"] = np.log1p(g["cum_oil"])
    # срез пригоден для прогноза: есть свежая история работы
    f["valid"] = base.notna() & (f["days_since_prod"] <= 30) & (f["age"] >= 30)
    return f


def all_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([well_features(g) for _, g in df.groupby("well")], ignore_index=True)


def make_examples(df: pd.DataFrame, feats: pd.DataFrame, cutoffs: pd.DataFrame,
                  horizons) -> pd.DataFrame:
    """Строки (скважина, срез, горизонт) с признаками на срез и фактом на T+h.

    cutoffs — DataFrame с колонками well, date (даты среза).
    Целевая y = log1p(дебит[T+h]) - log1p(base[T]); строки без работы в T+h отбрасываются.
    """
    cf = cutoffs.merge(feats, on=["well", "date"], how="inner")
    cf = cf[cf["valid"]].rename(columns={"date": "cutoff"})
    hs = pd.DataFrame({"h": list(horizons)})
    ex = cf.merge(hs, how="cross")
    ex["target_date"] = ex["cutoff"] + pd.to_timedelta(ex["h"], unit="D")
    tgt = df[["well", "date", "rate", "producing"]].rename(columns={"date": "target_date"})
    ex = ex.merge(tgt, on=["well", "target_date"], how="left")
    ex = ex[ex["producing"].fillna(False).astype(bool)].drop(columns="producing")
    ex["y"] = np.log1p(ex["rate"]) - ex["log_base"]
    return ex.reset_index(drop=True)


def cutoff_grid(df: pd.DataFrame, start=None, end=None, step_days: int = 7) -> pd.DataFrame:
    rows = []
    for well, g in df.groupby("well"):
        d0, d1 = g["date"].min(), g["date"].max()
        if start is not None:
            d0 = max(d0, pd.Timestamp(start))
        if end is not None:
            d1 = min(d1, pd.Timestamp(end))
        for d in pd.date_range(d0, d1, freq=f"{step_days}D"):
            rows.append((well, d))
    return pd.DataFrame(rows, columns=["well", "date"])
