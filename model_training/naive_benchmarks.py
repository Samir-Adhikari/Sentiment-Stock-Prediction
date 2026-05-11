import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

FEATURE_DIR  = "Database/feature_data"
PRED_DIR     = "predictions/naive"
RESULTS_DIR  = "results"
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "TSLA": "Technology", "META": "Technology",
    "PFE":  "Healthcare", "REGN": "Healthcare", "JNJ":  "Healthcare",
    "LLY":  "Healthcare", "BMY":  "Healthcare",
    "XOM":  "Energy",     "CVX":  "Energy",     "BP":   "Energy",
    "SHEL": "Energy",     "EOG":  "Energy",
}

TRAIN_RATIO = 0.80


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
    df = pd.read_pickle(os.path.join(FEATURE_DIR, f"{ticker}_features.pkl"))
    df = df[["Return_Next"]].dropna().sort_index()

    split = int(len(df) * TRAIN_RATIO)
    train = df.iloc[:split]
    test  = df.iloc[split:]

    y_true = test["Return_Next"].values
    dates  = test.index

    # — Historical Mean —
    train_mean = train["Return_Next"].mean()
    hm_pred    = np.full(len(y_true), train_mean)

    pd.DataFrame({
        "Date": dates, "y_true": y_true, "y_pred": hm_pred
    }).to_csv(os.path.join(PRED_DIR, f"{ticker}_historical_mean.csv"), index=False)

    summary_rows.append({
        "ticker":               ticker,
        "sector":               sector,
        "benchmark":            "historical_mean",
        "rmse":                 rmse(y_true, hm_pred),
        "oos_r2":               oos_r2(y_true, hm_pred),
        "directional_accuracy": directional_accuracy(y_true, hm_pred),
    })

    # — Random Walk —
    rw_pred = np.zeros(len(y_true))

    pd.DataFrame({
        "Date": dates, "y_true": y_true, "y_pred": rw_pred
    }).to_csv(os.path.join(PRED_DIR, f"{ticker}_random_walk.csv"), index=False)

    summary_rows.append({
        "ticker":               ticker,
        "sector":               sector,
        "benchmark":            "random_walk",
        "rmse":                 rmse(y_true, rw_pred),
        "oos_r2":               oos_r2(y_true, rw_pred),
        "directional_accuracy": directional_accuracy(y_true, rw_pred),
    })

    print(f"{ticker} | train={len(train)} test={len(test)} | "
          f"HM rmse={summary_rows[-2]['rmse']:.5f} r2={summary_rows[-2]['oos_r2']:.4f} | "
          f"RW rmse={summary_rows[-1]['rmse']:.5f} r2={summary_rows[-1]['oos_r2']:.4f}")

summary = pd.DataFrame(summary_rows)
summary_path = os.path.join(RESULTS_DIR, "naive_benchmarks_summary.csv")
summary.to_csv(summary_path, index=False)
print(f"\nSummary saved → {summary_path}")
