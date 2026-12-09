"""Модели прогноза дебита.

QuantileForecaster — глобальная LightGBM (одна на все скважины), квантили P10/P50/P90.
    Цель — относительное изменение дебита y = log1p(q[T+h]) - log1p(q_base[T]),
    поэтому модель переносится между скважинами с разным масштабом дебита.

HybridForecaster — итоговая модель MVP:
    1) центр прогноза = смесь LightGBM и кривой Арпса в лог-пространстве с весом w(h):
       на коротком горизонте точнее ML, на длинном — физика. Веса подбираются на
       отложенном прошлом годе, а не на тесте.
    2) интервал P10–P90 берётся из квантилей LightGBM и калибруется conformal-методом (CQR)
       на том же отложенном годе — иначе он слишком узкий.
"""
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURES, MAX_H

QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
PARAMS = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
)
BUCKETS = [(1, 7), (8, 30), (31, 90), (91, MAX_H)]
W_GRID = np.linspace(0, 1, 11)


def _bucket_mask(h: pd.Series, lo: int, hi: int) -> pd.Series:
    return (h >= lo) & (h <= hi)


class QuantileForecaster:
    def __init__(self, features=None, params=None):
        self.features = list(features or FEATURES)
        self.params = {**PARAMS, **(params or {})}
        self.models = {}

    def fit(self, ex: pd.DataFrame):
        X, y = ex[self.features], ex["y"]
        for name, a in QUANTILES.items():
            m = lgb.LGBMRegressor(objective="quantile", alpha=a, **self.params)
            m.fit(X, y)
            self.models[name] = m
        return self

    def predict_log(self, X: pd.DataFrame) -> pd.DataFrame:
        """log1p(дебита) для P10/P50/P90."""
        P = np.column_stack([self.models[n].predict(X[self.features]) for n in QUANTILES])
        P.sort(axis=1)  # без пересечения квантилей
        rel = pd.DataFrame(P, columns=list(QUANTILES), index=X.index)
        return rel.add(X["log_base"], axis=0)

    def predict_rate(self, X: pd.DataFrame) -> pd.DataFrame:
        return np.expm1(self.predict_log(X)).clip(lower=0)

    def feature_importance(self) -> pd.Series:
        imp = self.models["p50"].booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self.features).sort_values(ascending=False)


class HybridForecaster:
    """ML + Арпс со смешиванием по горизонту и откалиброванным интервалом."""

    def __init__(self, ml: QuantileForecaster):
        self.ml = ml
        self.w = {b: 1.0 for b in BUCKETS}         # вес ML в каждом диапазоне горизонтов
        self.cal = {b: (0.0, 0.0) for b in BUCKETS}  # расширение интервала (лог)

    def _parts(self, X: pd.DataFrame):
        # при подборе весов прогнозы ML уже посчитаны "вне выборки" (колонки L_p10/L_p50/L_p90)
        if {"L_p10", "L_p50", "L_p90"} <= set(X.columns):
            L = X[["L_p10", "L_p50", "L_p90"]].set_axis(["p10", "p50", "p90"], axis=1)
        else:
            L = self.ml.predict_log(X)
        a = np.log1p(X["pred_arps"].clip(lower=0))
        return L, a

    def _combine(self, X, L, a, calibrated=True):
        out = pd.DataFrame(index=X.index, columns=["p10", "p50", "p90"], dtype=float)
        for b in BUCKETS:
            m = _bucket_mask(X["h"], *b)
            w = self.w[b]
            c = w * L.loc[m, "p50"] + (1 - w) * a[m]
            lo = L.loc[m, "p10"] - L.loc[m, "p50"]
            hi = L.loc[m, "p90"] - L.loc[m, "p50"]
            q_lo, q_hi = self.cal[b] if calibrated else (0.0, 0.0)
            out.loc[m, "p50"] = c
            out.loc[m, "p10"] = np.minimum(c + lo - q_lo, c)
            out.loc[m, "p90"] = np.maximum(c + hi + q_hi, c)
        return out

    def tune(self, ex_cal: pd.DataFrame, level: float = 0.9):
        """Подбор весов смешивания и conformal-поправок на отложенных примерах (цели в прошлом).

        ex_cal должен содержать L_p10/L_p50/L_p90 — прогнозы ML, сделанные моделями,
        которые эти примеры не видели (см. train.fit_hybrid).
        """
        L, a = self._parts(ex_cal)
        y = np.log1p(ex_cal["rate"])
        for b in BUCKETS:
            m = _bucket_mask(ex_cal["h"], *b)
            if m.sum() < 50:
                continue
            r = ex_cal.loc[m, "rate"]
            errs = [(np.expm1(w * L.loc[m, "p50"] + (1 - w) * a[m]) - r).abs().sum() for w in W_GRID]
            self.w[b] = float(W_GRID[int(np.argmin(errs))])
        raw = self._combine(ex_cal, L, a, calibrated=False)
        for b in BUCKETS:
            m = _bucket_mask(ex_cal["h"], *b)
            if m.sum() < 50:
                continue
            self.cal[b] = (float(np.quantile(raw.loc[m, "p10"] - y[m], level)),
                           float(np.quantile(y[m] - raw.loc[m, "p90"], level)))
        return self

    def predict_rate(self, X: pd.DataFrame, calibrated: bool = True) -> pd.DataFrame:
        L, a = self._parts(X)
        return np.expm1(self._combine(X, L, a, calibrated)).clip(lower=0)

    def forecast(self, feat_row: pd.Series, arps_pred, max_h: int = MAX_H) -> pd.DataFrame:
        """Прогноз на 1..max_h суток от даты среза. arps_pred — прогноз Арпса на 1..max_h."""
        X = pd.DataFrame([feat_row] * max_h).reset_index(drop=True)
        X["h"] = np.arange(1, max_h + 1)
        X["pred_arps"] = np.asarray(arps_pred, dtype=float)[:max_h]
        X[self.ml.features] = X[self.ml.features].astype(float)
        out = self.predict_rate(X)
        out["ml_p50"] = self.ml.predict_rate(X)["p50"]
        out["arps"] = X["pred_arps"]
        out.insert(0, "date", feat_row["date"] + pd.to_timedelta(X["h"], unit="D"))
        out.insert(1, "h", X["h"])
        return out

    def save(self, path: Path):
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "HybridForecaster":
        return joblib.load(path)
