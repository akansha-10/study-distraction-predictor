"""Streamlit dashboard: replays a study session bin-by-bin, shows the live
distraction risk, and pops a warning when risk crosses the threshold.
Run:  streamlit run app.py
"""
import time
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from model import make_features, train_classifier, arima_forecast, predict_next_distraction, FEATS
from generate_data import generate

st.set_page_config(page_title="Study Distraction Predictor", layout="wide")
st.title("Study Distraction Predictor")


@st.cache_data
def load():
    try:
        df = pd.read_csv("study_data.csv", parse_dates=["timestamp"])
    except FileNotFoundError:
        df = generate()
    return make_features(df)


@st.cache_resource
def get_model(_f):
    return train_classifier(_f)


f = load()
clf, metrics = get_model(f)

with st.sidebar:
    sid = st.selectbox("Student", sorted(f.student_id.unique()))
    sessions = f[f.student_id == sid].session.unique()
    sess = st.selectbox("Session", sessions[-10:])
    thr = st.slider("Warning threshold (risk of distraction in next 5 min)", 0.3, 0.9, 0.65, 0.05)
    speed = st.slider("Replay speed (sec per 5-min bin)", 0.0, 1.5, 0.3, 0.1)
    start = st.button("▶ Start session replay")
    st.caption(f"Model AUC {metrics['auc']:.2f} | Brier {metrics['brier']:.3f} "
               f"(baseline {metrics['brier_baseline']:.3f})")

g = f[(f.student_id == sid) & (f.session == sess)].reset_index(drop=True)
c1, c2, c3 = st.columns(3)
risk_box, next_box, count_box = c1.empty(), c2.empty(), c3.empty()
chart = st.empty()


def draw(upto):
    d = g.iloc[:upto]
    cur = g.iloc[upto - 1]
    risk = clf.predict_proba(pd.DataFrame([cur])[FEATS])[0, 1]
    # next bin's features: shift the current observation into the lags
    nxt = cur[FEATS].copy()
    nxt["lag3"], nxt["lag2"], nxt["lag1"] = cur.lag2, cur.lag1, cur.distractions
    nxt["since_last"] = 0 if cur.distractions > 0 else min(cur.since_last + 1, 24)
    nxt["bin_idx"] = cur.bin_idx + 1
    nxt["roll6_mean"] = d.distractions.tail(6).mean()
    nxt["roll12_mean"] = d.distractions.tail(12).mean()
    risk = clf.predict_proba(pd.DataFrame([nxt])[FEATS])[0, 1]
    eta, _ = predict_next_distraction(clf, nxt.astype(float))
    fc = arima_forecast(d.distractions, 4) if len(d) >= 8 else []

    risk_box.metric("Distraction risk (next 5 min)", f"{risk:.0%}")
    next_box.metric("Likely next distraction in", f"~{eta*5} min")
    count_box.metric("Distractions so far", int(d.distractions.sum()))

    fig = go.Figure()
    fig.add_bar(x=d.timestamp, y=d.distractions, name="Distractions / 5 min")
    if len(fc):
        fx = pd.date_range(d.timestamp.iloc[-1] + pd.Timedelta(minutes=5), periods=len(fc), freq="5min")
        fig.add_scatter(x=fx, y=fc, mode="lines+markers", name="ARIMA forecast",
                        line=dict(dash="dash"))
    fig.update_layout(height=380, margin=dict(t=20), legend=dict(orientation="h"))
    chart.plotly_chart(fig, use_container_width=True)
    if risk >= thr:
        st.toast(f"⚠️ High distraction risk ({risk:.0%}). Take a breath, put the phone away!", icon="⚠️")


if start:
    for i in range(2, len(g) + 1):
        draw(i)
        time.sleep(speed)
else:
    draw(max(2, len(g) // 2))
    st.info("Press **Start session replay** to watch live predictions and warnings.")
