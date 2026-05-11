import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
import joblib

MERGED_DIR  = "Database/merged_data"
MODEL_DIR   = "models/ols"
PRED_DIR    = "predictions/ols"
RESULTS_DIR = "results/ols"
SUMMARY_DIR = "results"
TRAIN_RATIO = 0.80

for d in (MODEL_DIR, PRED_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "TSLA": "Technology", "META": "Technology",
    "PFE":  "Healthcare", "REGN": "Healthcare", "JNJ":  "Healthcare",
    "LLY":  "Healthcare", "BMY":  "Healthcare",
    "XOM":  "Energy",     "CVX":  "Energy",     "BP":   "Energy",
    "SHEL": "Energy",     "EOG":  "Energy",
}

PRICE_FEATURES = [
    "Daily_Return", "Momentum_5", "Momentum_20",
    "Volatility_5", "Volatility_20", "Vol_Ratio",
    "Volume_Relative_20", "HL_Range", "OC_Return",
    "Market_Return", "Return_L1", "Return_L2", "Return_L3",
    "Day_of_Week",
]

SENTIMENT_FEATURES = [
    "mean_positive", "mean_negative", "mean_neutral", "headline_count", "net_sentiment",
    "mean_positive_L1", "mean_negative_L1", "mean_neutral_L1", "net_sentiment_L1", "headline_count_L1",
    "mean_positive_L2", "mean_negative_L2", "mean_neutral_L2", "net_sentiment_L2", "headline_count_L2",
    "mean_positive_L3", "mean_negative_L3", "mean_neutral_L3", "net_sentiment_L3", "headline_count_L3",
    "mean_positive_L5", "mean_negative_L5", "mean_neutral_L5", "net_sentiment_L5", "headline_count_L5",
]

CONFIGS = {
    "price_only":           PRICE_FEATURES,
    "sentiment_augmented":  PRICE_FEATURES + SENTIMENT_FEATURES,
}


def oos_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def directional_accuracy(y_true, y_pred):
    return np.mean((y_pred > 0) == (y_true > 0))


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


summary_rows = []

for ticker, sector in SECTORS.items():
    df = pd.read_pickle(os.path.join(MERGED_DIR, f"{ticker}_merged.pkl"))
    df = df.dropna().sort_index()

    split  = int(len(df) * TRAIN_RATIO)
    train  = df.iloc[:split]
    test   = df.iloc[split:]
    dates  = test.index

    for config, features in CONFIGS.items():
        X_train = sm.add_constant(train[features].astype(float))
        y_train = train["Return_Next"].astype(float)
        X_test  = sm.add_constant(test[features].astype(float), has_constant="add")
        y_true  = test["Return_Next"].values

        model  = sm.OLS(y_train, X_train).fit(cov_type="HC3")
        y_pred = model.predict(X_test).values

        # — Save model —
        joblib.dump(model, os.path.join(MODEL_DIR, f"{ticker}_{config}.pkl"))

        # — Save predictions —
        pd.DataFrame({
            "Date": dates, "y_true": y_true, "y_pred": y_pred
        }).to_csv(os.path.join(PRED_DIR, f"{ticker}_{config}.csv"), index=False)

        # — Save coefficient table —
        coef_df = pd.DataFrame({
            "feature":       model.params.index,
            "coefficient":   model.params.values,
            "std_error_HC3": model.bse.values,
            "t_stat":        model.tvalues.values,
            "p_value":       model.pvalues.values,
        })
        coef_df.to_csv(
            os.path.join(RESULTS_DIR, f"{ticker}_{config}_coefs.csv"), index=False
        )

        n_sig = int((coef_df.loc[coef_df["feature"] != "const", "p_value"] < 0.05).sum())

        summary_rows.append({
            "ticker":               ticker,
            "sector":               sector,
            "config":               config,
            "rmse":                 rmse(y_true, y_pred),
            "oos_r2":               oos_r2(y_true, y_pred),
            "directional_accuracy": directional_accuracy(y_true, y_pred),
            "n_features":           len(features),
            "n_significant_features": n_sig,
        })

        print(f"{ticker} [{config}] | rmse={summary_rows[-1]['rmse']:.5f} "
              f"r2={summary_rows[-1]['oos_r2']:.4f} "
              f"dir_acc={summary_rows[-1]['directional_accuracy']:.3f} "
              f"sig={n_sig}/{len(features)}")

summary_path = os.path.join(SUMMARY_DIR, "ols_summary.csv")
pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
print(f"\nSummary saved → {summary_path}")
