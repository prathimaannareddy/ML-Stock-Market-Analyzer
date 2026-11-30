"""
technical_model.py
------------------
Gradient Boosting regression (next-day return) and Random Forest classification
(next-day direction) on technical indicators, validated with time-series
cross-validation against simple baselines.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score

from data_loader import training_rows


# Regression features. All are scale-free (ratios, %, oscillators), so a model
# trained on one price range still makes sense when the price moves.
FEATURE_COLS = [
    "RSI", "MACD_Hist", "BB_Width", "ATR_Pct",
    "SMA20_Ratio", "SMA50_Ratio", "OBV_Trend",
    "Return_lag1", "Return_lag2", "Return_lag3",
    "Return_lag5", "Return_lag10",
]

# Smaller feature set for the direction classifier
CLASS_FEATURES = [
    "RSI", "MACD_Hist", "BB_Width", "ATR_Pct",
    "Return_lag1", "Return_lag2", "Return_lag5",
]


def _make_regressor(n_estimators: int = 200) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=n_estimators, learning_rate=0.05,
        max_depth=3, subsample=0.8, random_state=42,
    )


def _make_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, max_depth=5,
                                  min_samples_leaf=5, random_state=42)


class TechnicalRegressionModel:
    """Predict next-day % return (regressor) and up/down direction (classifier).

    Tree ensembles do not need feature scaling, so no scaler is used.
    """

    def __init__(self):
        self.reg = _make_regressor()
        self.clf = _make_classifier()
        self._fitted = False
        self.feature_importances_ = None

    @staticmethod
    def _prep(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise KeyError(f"Missing feature columns: {missing}")
        return df[features].replace([np.inf, -np.inf], np.nan).fillna(0)

    def fit(self, df: pd.DataFrame):
        df = training_rows(df)
        self.reg.fit(self._prep(df, FEATURE_COLS), df["Target_Return"].values)
        self.clf.fit(self._prep(df, CLASS_FEATURES), df["Target"].astype(int).values)
        self.feature_importances_ = dict(zip(FEATURE_COLS, self.reg.feature_importances_))
        self._fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        return pd.DataFrame(
            {
                "Predicted_Return": self.reg.predict(self._prep(df, FEATURE_COLS)),
                "Predicted_Direction": self.clf.predict(self._prep(df, CLASS_FEATURES)),
                "Prob_Up": self.clf.predict_proba(self._prep(df, CLASS_FEATURES))[:, 1],
            },
            index=df.index,
        )

    def cv_scores(self, df: pd.DataFrame, n_splits: int = 5) -> dict:
        """Walk-forward (time-series) CV: always train on the past, test on the future.

        Fresh models are trained in every fold, so the fitted model is untouched.
        Baselines:
          * regression: predict a 0 % return every day
          * classification: always predict the majority class of the training fold
        """
        df = training_rows(df)
        Xr = self._prep(df, FEATURE_COLS)
        Xc = self._prep(df, CLASS_FEATURES)
        y_ret = df["Target_Return"].values
        y_dir = df["Target"].astype(int).values

        maes, rmses, base_maes, accs, base_accs = [], [], [], [], []
        for tr, te in TimeSeriesSplit(n_splits=n_splits).split(Xr):
            reg = _make_regressor(n_estimators=100).fit(Xr.iloc[tr], y_ret[tr])
            pred = reg.predict(Xr.iloc[te])
            maes.append(mean_absolute_error(y_ret[te], pred))
            rmses.append(np.sqrt(mean_squared_error(y_ret[te], pred)))
            base_maes.append(mean_absolute_error(y_ret[te], np.zeros(len(te))))

            clf = _make_classifier().fit(Xc.iloc[tr], y_dir[tr])
            accs.append(accuracy_score(y_dir[te], clf.predict(Xc.iloc[te])))
            majority = int(np.mean(y_dir[tr]) >= 0.5)
            base_accs.append(accuracy_score(y_dir[te], np.full(len(te), majority)))

        def r(x):
            return round(float(x), 6)

        return {
            "CV_MAE_mean":  r(np.mean(maes)),
            "CV_MAE_std":   r(np.std(maes)),
            "CV_RMSE_mean": r(np.mean(rmses)),
            "CV_RMSE_std":  r(np.std(rmses)),
            "Baseline_MAE": r(np.mean(base_maes)),
            "CV_Dir_Accuracy": r(np.mean(accs)),
            "Baseline_Dir_Accuracy": r(np.mean(base_accs)),
        }

    def signal_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Buy/Sell/Hold signals for the latest day.

        The first rows are classic rule-based indicator signals; the last two
        come from the trained ML models.
        """
        row = df.iloc[-1]
        close = row["Close"]
        records = []

        def add(name, value, signal):
            records.append({"Indicator": name, "Value": round(float(value), 4), "Signal": signal})

        rsi = row["RSI"]
        add("RSI (14)", rsi, "Sell" if rsi > 70 else ("Buy" if rsi < 30 else "Hold"))
        add("MACD histogram", row["MACD_Hist"], "Buy" if row["MACD_Hist"] > 0 else "Sell")
        add("Price vs SMA 50", row["SMA_50"], "Buy" if close > row["SMA_50"] else "Sell")
        add("Price vs SMA 200", row["SMA_200"], "Buy" if close > row["SMA_200"] else "Sell")
        # Price near the lower band -> potentially oversold, near the upper band -> overbought
        band_pos = (close - row["BB_Lower"]) / (row["BB_Upper"] - row["BB_Lower"])
        add("Bollinger position", band_pos,
            "Buy" if band_pos < 0.2 else ("Sell" if band_pos > 0.8 else "Hold"))
        add("OBV trend", row["OBV_Trend"], "Buy" if row["OBV_Trend"] > 0 else "Sell")

        if self._fitted:
            p = self.predict(df.iloc[[-1]]).iloc[0]
            add("ML: predicted return", p["Predicted_Return"],
                "Buy" if p["Predicted_Return"] > 0.001 else
                ("Sell" if p["Predicted_Return"] < -0.001 else "Hold"))
            add("ML: probability up", p["Prob_Up"],
                "Buy" if p["Prob_Up"] > 0.55 else ("Sell" if p["Prob_Up"] < 0.45 else "Hold"))
        return pd.DataFrame(records)
