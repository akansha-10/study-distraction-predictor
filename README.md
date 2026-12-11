# Study Distraction Predictor

Predicts when a student is likely to get distracted next (5-minute bins).

    pip install -r requirements.txt
    python generate_data.py     # makes study_data.csv (synthetic; replace with real logs)
    python model.py             # trains + prints evaluation
    streamlit run app.py        # dashboard + warning popup

Models: ARIMA (intensity forecast) + gradient boosting on lag features (P(distraction next bin)).
Evaluation is chronological (train on earlier dates, test on later).
