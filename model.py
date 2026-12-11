"""Two models:
 1. ARIMA/SARIMAX  - forecasts distraction *intensity* for next bins.
 2. Gradient boosting - P(at least one distraction in next bin) from lag features.
Both evaluated with a chronological split (no leakage).
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
FEATS = ["lag1", "lag2", "lag3", "roll6_mean", "roll12_mean", "since_last",
         "bin_idx", "noise", "sleep_hours", "hour_sin", "hour_cos"]


def make_features(df):
    out = []
    for sid, g in df.groupby("student_id"):
        g = g.copy()
        g["session"] = (g.min_into_session_bin == 0).cumsum()
        by = g.groupby("session").distractions
        for k in (1, 2, 3):
            g[f"lag{k}"] = by.shift(k).fillna(0)
        g["roll6_mean"] = by.transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean()).fillna(0)
        g["roll12_mean"] = by.transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean()).fillna(0)
        # bins since the last distraction (within session)
        def since(s):
            c, res = 99, []
            for v in s.shift(1).fillna(0):
                c = 0 if v > 0 else c + 1
                res.append(min(c, 24))
            return pd.Series(res, index=s.index)
        g["since_last"] = by.transform(since)
        g["bin_idx"] = g.min_into_session_bin
        g["hour_sin"] = np.sin(g.hour / 24 * 2 * np.pi)
        g["hour_cos"] = np.cos(g.hour / 24 * 2 * np.pi)
        g["target"] = (g.distractions > 0).astype(int)
        out.append(g)
    return pd.concat(out).reset_index(drop=True)


def time_split(df, frac=0.8):
    cut = df.timestamp.quantile(frac)
    return df[df.timestamp <= cut], df[df.timestamp > cut]


def train_classifier(feat_df):
    tr, te = time_split(feat_df)
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)
    clf.fit(tr[FEATS], tr.target)
    p = clf.predict_proba(te[FEATS])[:, 1]
    base = np.full(len(te), tr.target.mean())
    metrics = {"auc": roc_auc_score(te.target, p),
               "brier": brier_score_loss(te.target, p),
               "brier_baseline": brier_score_loss(te.target, base)}
    return clf, metrics


def arima_forecast(series, steps=6, order=(2, 0, 1)):
    """Forecast next `steps` bins of distraction counts for one session."""
    m = ARIMA(series.astype(float).values, order=order).fit()
    return np.clip(m.forecast(steps), 0, None)


def arima_backtest(feat_df, n_sessions=40, horizon=1, min_hist=8, seed=0):
    """Rolling one-step ARIMA vs naive (previous value) on held-out sessions."""
    tr, te = time_split(feat_df)
    sess = te.groupby(["student_id", "session"])
    keys = [k for k, g in sess if len(g) > min_hist + horizon]
    rng = np.random.default_rng(seed)
    keys = [keys[i] for i in rng.permutation(len(keys))[:n_sessions]]
    e_arima, e_naive, e_mean = [], [], []
    for k in keys:
        s = sess.get_group(k).distractions.values
        for t in range(min_hist, len(s) - horizon + 1, 3):
            hist = s[:t]
            try:
                f = ARIMA(hist.astype(float), order=(1, 0, 1)).fit().forecast(horizon)[-1]
            except Exception:
                f = hist.mean()
            y = s[t + horizon - 1]
            e_arima.append((f - y) ** 2)
            e_naive.append((hist[-1] - y) ** 2)
            e_mean.append((hist.mean() - y) ** 2)
    return {"rmse_arima": np.sqrt(np.mean(e_arima)),
            "rmse_naive": np.sqrt(np.mean(e_naive)),
            "rmse_running_mean": np.sqrt(np.mean(e_mean))}


def predict_next_distraction(clf, row_feats, horizon=6):
    """Greedy estimate of *when* the next distraction happens: hazard from the
    classifier on the current features, assuming no distraction in between."""
    r = row_feats.copy()
    surv = 1.0
    for h in range(1, horizon + 1):
        p = clf.predict_proba(pd.DataFrame([r])[FEATS])[0, 1]
        if surv * p >= 0.5 * surv:   # hazard >= 0.5 in this bin
            return h, 1 - surv * (1 - p)
        surv *= 1 - p
        r["since_last"] = min(r["since_last"] + 1, 24)
        r["bin_idx"] += 1
        r["lag3"], r["lag2"], r["lag1"] = r["lag2"], r["lag1"], 0
    return horizon, 1 - surv


if __name__ == "__main__":
    df = pd.read_csv("study_data.csv", parse_dates=["timestamp"])
    f = make_features(df)
    clf, m = train_classifier(f)
    print("Classifier:", {k: round(v, 4) for k, v in m.items()})
    print("ARIMA backtest:", {k: round(v, 4) for k, v in arima_backtest(f).items()})
