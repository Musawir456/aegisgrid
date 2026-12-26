"""Cyber layer: hybrid detector (threshold guard + Isolation Forest) and 3-strike debounce."""
import time
from collections import deque

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from simulator import FEATURES

V_LIMIT = 275.0
STRIKES_TO_TRIP = 3


class HybridDetector:
    def __init__(self, contamination=0.01, v_limit=V_LIMIT, seed=42):
        self.v_limit = v_limit
        self.model = IsolationForest(
            n_estimators=100, contamination=contamination, random_state=seed
        )
        self.fit_seconds = None

    def fit(self, df_normal):
        t0 = time.perf_counter()
        self.model.fit(df_normal[FEATURES])
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, sample):
        """Returns (is_anomaly, reason) for one telemetry dict."""
        if sample["voltage"] > self.v_limit:
            return True, "Rule: over-voltage"
        x = pd.DataFrame([[sample[f] for f in FEATURES]], columns=FEATURES)
        if self.model.predict(x)[0] == -1:
            return True, "Isolation Forest: multi-feature outlier"
        return False, ""

    def predict_batch(self, df):
        """Vectorised per-sample prediction (used for evaluation)."""
        rule = (df["voltage"] > self.v_limit).to_numpy()
        iforest = self.model.predict(df[FEATURES]) == -1
        return rule | iforest


class Debouncer:
    """Sliding-window rule: 3 anomalies within the last 5 readings trips the breaker.
    1 anomaly -> WARNING, 2 -> HIGH_RISK, 3 -> TRIP. A single missed detection no longer resets the count."""

    def __init__(self, strikes=STRIKES_TO_TRIP, window=5):
        self.strikes = strikes
        self.window = deque(maxlen=window)
        self.count = 0

    def update(self, is_anomaly):
        self.window.append(bool(is_anomaly))
        self.count = sum(self.window)
        if self.count >= self.strikes:
            return "TRIP"
        if self.count == 2:
            return "HIGH_RISK"
        if self.count == 1:
            return "WARNING"
        return "NORMAL"
