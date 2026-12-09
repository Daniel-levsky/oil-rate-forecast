"""Загрузка и очистка суточных данных добычи месторождения Volve (Equinor)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "Volve production data.xlsx"
CLEAN_PARQUET = ROOT / "data" / "volve_daily_clean.parquet"

# Минимум часов работы в сутки, чтобы считать день "рабочим".
# При меньшем времени пересчёт на сутки (объём / часы * 24) слишком шумный.
MIN_ON_STREAM_HRS = 4.0

COLS = {
    "DATEPRD": "date",
    "NPD_WELL_BORE_NAME": "well",
    "WELL_TYPE": "well_type",
    "ON_STREAM_HRS": "on_hrs",
    "AVG_DOWNHOLE_PRESSURE": "dhp",
    "AVG_DOWNHOLE_TEMPERATURE": "dht",
    "AVG_DP_TUBING": "dp_tubing",
    "AVG_CHOKE_SIZE_P": "choke",
    "AVG_WHP_P": "whp",
    "AVG_WHT_P": "wht",
    "DP_CHOKE_SIZE": "dp_choke",
    "BORE_OIL_VOL": "oil",
    "BORE_GAS_VOL": "gas",
    "BORE_WAT_VOL": "water",
}


def load_raw(path: Path = RAW_XLSX) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Daily Production Data")
    return df[list(COLS)].rename(columns=COLS)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Оставляет добывающие скважины, строит непрерывный суточный ряд и дебит.

    rate      — дебит нефти, приведённый к 24 часам работы, м³/сут (NaN в нерабочие дни)
    producing — день считается рабочим (on_hrs >= MIN_ON_STREAM_HRS и есть замер нефти)
    """
    df = df[df["well_type"] == "OP"].drop(columns="well_type")
    # Нагнетательная F-5 добывала нефть только ~5 месяцев в 2016 — для прогноза слишком коротко.
    counts = df.groupby("well")["date"].size()
    df = df[df["well"].isin(counts[counts > 365].index)]

    parts = []
    for well, g in df.groupby("well"):
        g = g.set_index("date").sort_index()
        g = g[~g.index.duplicated()]
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        g["well"] = well
        g["on_hrs"] = g["on_hrs"].fillna(0.0).clip(0, 24)
        for c in ["oil", "gas", "water"]:
            g[c] = g[c].fillna(0.0).clip(lower=0)
        # датчики: 0 часто означает "нет данных" — заменяем на NaN
        for c in ["dhp", "dht", "whp", "wht", "choke", "dp_choke", "dp_tubing"]:
            g[c] = g[c].where(g[c] > 0)
        g["producing"] = (g["on_hrs"] >= MIN_ON_STREAM_HRS) & (g["oil"] > 0)
        k = 24.0 / g["on_hrs"].where(g["producing"])
        g["rate"] = g["oil"] * k
        g["water_rate"] = g["water"] * k
        liquid = g["oil"] + g["water"]
        g["wcut"] = (g["water"] / liquid).where(g["producing"])
        g["gor"] = (g["gas"] / g["oil"]).where(g["producing"])
        g["cum_oil"] = g["oil"].cumsum()
        parts.append(g.rename_axis("date").reset_index())
    out = pd.concat(parts, ignore_index=True)
    return out


def load_clean(rebuild: bool = False) -> pd.DataFrame:
    if CLEAN_PARQUET.exists() and not rebuild:
        return pd.read_parquet(CLEAN_PARQUET)
    df = clean(load_raw())
    CLEAN_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_PARQUET, index=False)
    return df


if __name__ == "__main__":
    d = load_clean(rebuild=True)
    print(d.groupby("well").agg(start=("date", "min"), end=("date", "max"),
                                days=("date", "size"), producing=("producing", "mean"),
                                cum_oil=("oil", "sum")))
