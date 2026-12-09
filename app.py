"""MVP «GaZVPol»: прогноз дебита нефтяных скважин и алерты о падении добычи.

Запуск:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.anomaly import RUN_DAYS, mark_anomalies, status
from src.arps import arps_forecast
from src.data import ROOT, load_clean
from src.features import MAX_H, all_features
from src.model import HybridForecaster

st.set_page_config(page_title="GaZVPol — прогноз дебита", page_icon="🛢️", layout="wide")
REPORTS = ROOT / "reports"


@st.cache_data
def get_data():
    df = load_clean()
    return df, all_features(df)


@st.cache_resource
def get_model():
    return HybridForecaster.load(ROOT / "models" / "hybrid.joblib")


@st.cache_data
def make_forecast(well: str, cutoff: pd.Timestamp, horizon: int) -> pd.DataFrame:
    df, feats = get_data()
    g = df[df["well"] == well]
    row = feats[(feats["well"] == well) & (feats["date"] == cutoff)].iloc[0]
    arps = arps_forecast(g, cutoff, np.arange(1, MAX_H + 1))
    return get_model().forecast(row, arps, max_h=horizon)


df, feats = get_data()
model = get_model()
wells = sorted(df["well"].unique())

st.title("🛢️ Прогноз дебита нефтяных скважин")
st.caption("Команда GaZVPol · месторождение Volve (Equinor, открытые данные) · "
           "гибрид LightGBM + кривая Арпса с откалиброванным интервалом P10–P90")

tab_fc, tab_mon, tab_q = st.tabs(["📈 Прогноз по скважине", "🚨 Мониторинг", "📊 Качество моделей"])

# ───────────────────────────── Прогноз ─────────────────────────────
with tab_fc:
    c1, c2, c3 = st.columns([1.2, 2, 1])
    well = c1.selectbox("Скважина", wells, index=wells.index("15/9-F-14") if "15/9-F-14" in wells else 0)
    valid_dates = feats.loc[(feats["well"] == well) & feats["valid"], "date"].sort_values()
    default = valid_dates[valid_dates <= pd.Timestamp("2015-06-01")].max()
    if pd.isna(default):
        default = valid_dates.iloc[len(valid_dates) // 2]
    cutoff = pd.Timestamp(c2.slider("Дата прогноза (всё, что правее, модель не видит)",
                                    min_value=valid_dates.min().date(), max_value=valid_dates.max().date(),
                                    value=default.date(), format="DD.MM.YYYY"))
    if cutoff not in set(valid_dates):
        cutoff = valid_dates[valid_dates <= cutoff].max()
        st.info(f"На выбранную дату скважина не работала — беру ближайшую дату с историей: {cutoff:%d.%m.%Y}")
    horizon = c3.select_slider("Горизонт, сут", options=[7, 30, 60, 90, 180], value=90)
    show_parts = st.toggle("Показать составляющие гибрида (LightGBM и Арпс отдельно)", value=False)

    fc = make_forecast(well, cutoff, horizon)
    g = df[df["well"] == well]
    hist = g[(g["date"] > cutoff - pd.Timedelta(days=365)) & (g["date"] <= cutoff)]
    fut = g[(g["date"] > cutoff) & (g["date"] <= cutoff + pd.Timedelta(days=horizon))]
    marked = mark_anomalies(fc, fut)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["p10"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(214,39,40,0.15)", name="интервал P10–P90"))
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["rate"], mode="markers", marker=dict(size=3, color="#555"),
                             name="факт (история)"))
    fig.add_trace(go.Scatter(x=fut["date"], y=fut["rate"], mode="markers", marker=dict(size=4, color="#1f77b4"),
                             name="факт (после даты прогноза)"))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["p50"], line=dict(color="#d62728", width=3), name="прогноз P50 (гибрид)"))
    if show_parts:
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["ml_p50"], line=dict(color="#2ca02c", dash="dot"), name="LightGBM"))
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["arps"], line=dict(color="#ff7f0e", dash="dash"), name="Арпс"))
    al = marked[marked["alert"]]
    if len(al):
        fig.add_trace(go.Scatter(x=al["date"], y=al["rate"], mode="markers",
                                 marker=dict(size=9, color="red", symbol="x"), name="алерт"))
    fig.add_vline(x=cutoff, line_dash="dash", line_color="gray")
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="дебит нефти, м³/сут",
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    m1, m2, m3, m4 = st.columns(4)
    row_base = feats.loc[(feats["well"] == well) & (feats["date"] == cutoff), "base"].iloc[0]
    m1.metric("Текущий дебит (ср. 30 сут)", f"{row_base:.0f} м³/сут")
    cum_fc = fc["p50"].sum()
    m2.metric(f"Прогноз добычи за {horizon} сут (P50)", f"{cum_fc / 1000:.1f} тыс. м³",
              help=f"P10–P90: {fc['p10'].sum() / 1000:.1f}–{fc['p90'].sum() / 1000:.1f} тыс. м³, "
                   "при условии работы без простоев")
    st_info = status(marked)
    if st_info["ratio"] is not None:
        prod = marked[marked["producing"]]
        err = 100 * (prod["p50"] - prod["rate"]).abs().sum() / prod["rate"].sum()
        m3.metric("Ошибка прогноза на факте (WAPE)", f"{err:.1f} %")
        m4.metric("Статус", st_info["status"], help="факт / прогноз P50 по рабочим дням: "
                  f"{st_info['ratio']:.2f}; дней ниже P10: {100 * st_info['share_below']:.0f}%")
        if st_info["first_alert"] is not None:
            st.error(f"🚨 С {st_info['first_alert']:%d.%m.%Y} дебит {RUN_DAYS}+ рабочих дней подряд ниже P10 — "
                     "скважина требует внимания (обводнение, проблемы с насосом/штуцером, снижение пластового давления).")
    else:
        m3.metric("Факт после даты прогноза", "нет данных")

    with st.expander("Что видит модель на дату прогноза"):
        row = feats[(feats["well"] == well) & (feats["date"] == cutoff)].iloc[0]
        show = {"Дебит за 7 сут, м³/сут": np.expm1(row["log_base"] + row["r7_rel"]),
                "Обводнённость (30 сут), %": 100 * row["wcut30"],
                "Газовый фактор (30 сут), м³/м³": row["gor30"],
                "Устьевое давление (30 сут), бар": row["whp30"],
                "Забойное давление (30 сут), бар": row["dhp30"],
                "Открытие штуцера (30 сут), %": row["choke30"],
                "Тренд дебита за 90 сут, %/мес": 100 * (np.exp(row["slope90"] * 30) - 1) if pd.notna(row["slope90"]) else np.nan,
                "Доля рабочих дней (30 сут), %": 100 * row["prod_share30"],
                "Возраст скважины, сут": row["age"],
                "Накопленная добыча, тыс. м³": np.expm1(row["log_cum_oil"]) / 1000}
        st.dataframe(pd.DataFrame({"значение": show}).round(2), width="stretch")

# ───────────────────────────── Мониторинг ─────────────────────────────
with tab_mon:
    st.markdown(
        f"Для каждой скважины берём прогноз, сделанный **N суток назад**, и сравниваем с фактом. "
        f"Алерт — дебит **{RUN_DAYS}+ рабочих дней подряд ниже P10**. "
        "Так находятся скважины, которые просели сильнее, чем можно объяснить естественным падением.")
    c1, c2 = st.columns([2, 1])
    mon_date = pd.Timestamp(c1.slider("Дата мониторинга", min_value=pd.Timestamp("2014-08-01").date(),
                                      max_value=df["date"].max().date(), value=pd.Timestamp("2016-02-01").date(),
                                      format="DD.MM.YYYY"))
    lookback = c2.select_slider("Окно, сут", options=[14, 30, 60, 90], value=30)
    rows = []
    for w in wells:
        vd = feats.loc[(feats["well"] == w) & feats["valid"] & (feats["date"] <= mon_date - pd.Timedelta(days=lookback)), "date"]
        if vd.empty:
            continue
        c = vd.max()
        h = int((mon_date - c).days)
        if h < 1 or h > MAX_H:
            continue
        fcw = make_forecast(w, c, h)
        gw = df[(df["well"] == w) & (df["date"] > c) & (df["date"] <= mon_date)]
        s = status(mark_anomalies(fcw, gw))
        rows.append({"скважина": w, "статус": s["status"], "прогноз от": c.date(),
                     "факт / прогноз P50": None if s["ratio"] is None else round(s["ratio"], 2),
                     "дней ниже P10, %": None if s["share_below"] is None else round(100 * s["share_below"]),
                     "первый алерт": s["first_alert"].date() if s["first_alert"] is not None else ""})
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("На эту дату нет скважин с достаточной историей.")

# ───────────────────────────── Качество ─────────────────────────────
with tab_q:
    st.markdown(
        "Честная проверка **walk-forward**: 4 полугодия 2014–2016, на каждом модель обучена только на прошлом, "
        "прогнозы строятся раз в 2 недели на 1–180 суток вперёд по всем скважинам (~37 тыс. точек). "
        "Веса смешивания ML и Арпса и поправки интервала подбираются на 3 годах *до* теста.")
    try:
        m = pd.read_csv(REPORTS / "metrics.csv")
        wape_cols = [c for c in m.columns if c.startswith("WAPE")]
        st.subheader("WAPE, % (меньше — лучше)")
        t = m.set_index("горизонт")[wape_cols]
        t.columns = [c.replace("WAPE ", "").replace(", %", "") for c in t.columns]
        st.dataframe(t.style.highlight_min(axis=1, color="#c7f0c7").format("{:.1f}"), width="stretch")
        st.subheader("Покрытие интервала P10–P90, % (цель — 80)")
        st.dataframe(m.set_index("горизонт")[[c for c in m.columns if c.startswith("покрытие")]].round(1),
                     width="stretch")
        c1, c2 = st.columns(2)
        c1.subheader("Ошибка накопленной добычи за 90 сут")
        c1.dataframe(pd.read_csv(REPORTS / "metrics_cumulative.csv"), hide_index=True, width="stretch")
        c2.subheader("WAPE по скважинам, %")
        c2.dataframe(pd.read_csv(REPORTS / "metrics_per_well.csv").set_index("well"), width="stretch")
        c1, c2 = st.columns(2)
        c1.image(str(REPORTS / "wape_by_horizon.png"))
        c2.image(str(REPORTS / "feature_importance.png"))
        st.image(str(REPORTS / "history.png"))
    except FileNotFoundError:
        st.warning("Отчёты не найдены — запустите `python train.py`.")
    with st.expander("Параметры гибрида"):
        st.write({"вес LightGBM по горизонтам (остальное — Арпс)": {f"{a}–{b} сут": w for (a, b), w in model.w.items()}})
