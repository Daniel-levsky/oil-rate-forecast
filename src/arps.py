"""Физический baseline: гиперболическая кривая падения Арпса (Decline Curve Analysis).

q(t) = qi / (1 + b * Di * t) ** (1 / b),   0 < b <= 1
Кривая подбирается по рабочим дням последнего окна истории перед датой среза.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

FIT_WINDOW = 365   # сколько суток истории берём для подбора кривой
MIN_POINTS = 30


def arps_q(t, qi, di, b):
    return qi / np.power(1.0 + b * di * t, 1.0 / b)


def fit_arps(t: np.ndarray, q: np.ndarray):
    """Робастный подбор (qi, Di, b) в лог-пространстве. Возвращает dict или None."""
    ok = np.isfinite(q) & (q > 0)
    t, q = t[ok], q[ok]
    if len(q) < MIN_POINTS:
        return None
    logq = np.log(q)

    def resid(p):
        qi, di, b = np.exp(p[0]), p[1], p[2]
        return np.log(arps_q(t, qi, di, b)) - logq

    qi0 = float(np.median(q[: max(5, len(q) // 10)]))
    x0 = [np.log(max(qi0, 1.0)), 1e-3, 0.5]
    lo = [np.log(max(q.min() * 0.5, 0.1)), 0.0, 0.01]
    hi = [np.log(q.max() * 3.0), 0.05, 1.0]
    x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    try:
        r = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.3)
    except Exception:
        return None
    if not r.success:
        return None
    return {"qi": float(np.exp(r.x[0])), "di": float(r.x[1]), "b": float(r.x[2]), "t_end": float(t.max())}


_CACHE: dict = {}


def arps_forecast_cached(df: pd.DataFrame, well: str, cutoff: pd.Timestamp, horizons) -> np.ndarray:
    """То же, что arps_forecast, но кривая на (скважина, срез) подбирается один раз.

    Кэш безопасен: подбор на дату среза использует только данные до неё.
    """
    key = (well, pd.Timestamp(cutoff))
    if key not in _CACHE:
        g = df[df["well"] == well]
        _CACHE[key] = arps_forecast(g, cutoff, np.arange(1, 181))
    q = _CACHE[key]
    h = np.clip(np.asarray(horizons, dtype=int), 1, len(q))
    return q[h - 1]


def add_arps_feature(ex: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет колонку pred_arps — прогноз кривой Арпса на горизонт h каждой строки."""
    ex = ex.copy()
    ex["pred_arps"] = np.nan
    for (well, c), idx in ex.groupby(["well", "cutoff"]).groups.items():
        ex.loc[idx, "pred_arps"] = arps_forecast_cached(df, well, c, ex.loc[idx, "h"].to_numpy())
    return ex


def arps_forecast(g: pd.DataFrame, cutoff: pd.Timestamp, horizons) -> np.ndarray:
    """Прогноз дебита скважины g (суточный ряд из data.clean) от даты cutoff на горизонты h.

    Если кривую подобрать не удалось — возвращаем средний дебит за 30 суток (наивный прогноз).
    """
    hist = g[(g["date"] <= cutoff) & (g["date"] > cutoff - pd.Timedelta(days=FIT_WINDOW))]
    hist = hist[hist["producing"]]
    horizons = np.asarray(horizons, dtype=float)
    fallback = hist[hist["date"] > cutoff - pd.Timedelta(days=30)]["rate"].mean()
    if not np.isfinite(fallback):
        fallback = hist["rate"].tail(7).mean()
    if len(hist) < MIN_POINTS:
        return np.full(len(horizons), fallback)
    t0 = hist["date"].min()
    t = (hist["date"] - t0).dt.days.to_numpy(dtype=float)
    p = fit_arps(t, hist["rate"].to_numpy(dtype=float))
    if p is None:
        return np.full(len(horizons), fallback)
    t_cut = (cutoff - t0).days
    q = arps_q(t_cut + horizons, p["qi"], p["di"], p["b"])
    # страховка от нефизичных значений
    return np.clip(q, 0.0, hist["rate"].max() * 1.5)
