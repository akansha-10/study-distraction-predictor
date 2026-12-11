"""Synthetic study-session data (5-minute bins).

No public dataset has minute-level distraction logs, so we simulate one with
realistic structure. Swap this out for real logs later (same columns).
Distraction = phone pickup / tab switch / leaving desk, etc.
"""
import numpy as np
import pandas as pd

BIN_MIN = 5


def simulate_student(student_id, n_days=30, rng=None):
    rng = rng or np.random.default_rng(student_id)
    base = rng.uniform(0.15, 0.45)          # personal distraction-proneness
    fatigue_k = rng.uniform(0.01, 0.03)     # how fast focus decays in a session
    rows = []
    for d in range(n_days):
        date = pd.Timestamp("2026-09-01") + pd.Timedelta(days=d)
        sleep = np.clip(rng.normal(7, 1.2), 4, 10)
        starts = rng.choice([8, 12, 16, 20], size=rng.integers(1, 3), replace=False)
        for start_h in starts:                               # 1-2 non-overlapping sessions / day
            n_bins = rng.integers(12, 30)                    # 1h - 2.5h
            noise = rng.uniform(0, 1)                        # environment noise
            mom = 0.0
            for b in range(n_bins):
                ts = date + pd.Timedelta(hours=int(start_h), minutes=b * BIN_MIN)
                hour = ts.hour + ts.minute / 60
                circadian = 0.25 * np.sin((hour - 15) / 24 * 2 * np.pi)  # post-lunch dip
                lam = base * np.exp(
                    fatigue_k * b * BIN_MIN / 5          # fatigue grows
                    + circadian
                    + 0.5 * noise
                    - 0.12 * (sleep - 7)
                    + 0.6 * mom                           # self-exciting: distractions cluster
                )
                n = rng.poisson(min(lam, 4))
                mom = 0.6 * mom + 0.4 * min(n, 3)
                rows.append((student_id, ts, b, n, noise, sleep, hour))
    return pd.DataFrame(rows, columns=[
        "student_id", "timestamp", "min_into_session_bin", "distractions",
        "noise", "sleep_hours", "hour"])


def generate(n_students=20, n_days=30):
    df = pd.concat([simulate_student(i, n_days) for i in range(n_students)])
    return df.sort_values(["student_id", "timestamp"]).reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    df.to_csv("study_data.csv", index=False)
    print(df.shape, "-> study_data.csv")
    print(df.distractions.describe())
