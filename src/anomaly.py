"""Алерты: фактический дебит систематически ниже прогнозного интервала.

Ниже P10 по определению бывает ~10% дней, поэтому одиночный выход за интервал — не алерт.
Алерт — RUN_DAYS рабочих дней подряд ниже P10.
"""
import pandas as pd

RUN_DAYS = 5
WARN_RATIO = 0.85   # факт / P50 за окно ниже этого — "внимание"


def mark_anomalies(fc: pd.DataFrame, actual: pd.DataFrame, run_days: int = RUN_DAYS) -> pd.DataFrame:
    """fc: date, p10, p50, p90; actual: date, rate, producing. Возвращает дни с флагами."""
    d = fc.merge(actual[["date", "rate", "producing"]], on="date", how="left")
    d["producing"] = d["producing"].fillna(False).astype(bool)
    d["below"] = d["producing"] & (d["rate"] < d["p10"])
    d["above"] = d["producing"] & (d["rate"] > d["p90"])
    # длина текущей серии "ниже P10" по рабочим дням (нерабочие дни серию не прерывают)
    run, runs = 0, []
    for prod, below in zip(d["producing"], d["below"]):
        if prod:
            run = run + 1 if below else 0
        runs.append(run)
    d["below_run"] = runs
    d["alert"] = d["below_run"] >= run_days
    return d


def status(marked: pd.DataFrame) -> dict:
    p = marked[marked["producing"]]
    if p.empty:
        return {"status": "нет данных", "ratio": None, "share_below": None, "first_alert": None}
    ratio = p["rate"].sum() / p["p50"].sum()
    first_alert = marked.loc[marked["alert"], "date"].min() if marked["alert"].any() else None
    if first_alert is not None:
        s = "🔴 алерт"
    elif ratio < WARN_RATIO:
        s = "🟡 ниже прогноза"
    else:
        s = "🟢 норма"
    return {"status": s, "ratio": float(ratio), "share_below": float(p["below"].mean()),
            "first_alert": first_alert}
