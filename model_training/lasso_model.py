import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LassoCV, lasso_path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

MERGED_DIR  = "Database/merged_data"
MODEL_DIR   = "models/lasso"
PRED_DIR    = "predictions/lasso"
RESULTS_DIR = "results/lasso"
SUMMARY_DIR = "results"
TRAIN_RATIO = 0.80
N_SPLITS    = 5
N_ALPHAS    = 100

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
    "price_only":          PRICE_FEATURES,
    "sentiment_augmented": PRICE_FEATURES + SENTIMENT_FEATURES,
}


def oos_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def directional_accuracy(y_true, y_pred):
    return np.mean((y_pred > 0) == (y_true > 0))


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def plot_reg_path(path_df, optimal_lambda, feature_names, out_path):
    top_features = (
        path_df[path_df["lambda"] == path_df["lambda"].min()]
        .reindex(path_df[path_df["lambda"] == path_df["lambda"].min()].index)
    )
    # Identify top 10 features by abs coef at smallest lambda (most retained)
    final = path_df.groupby("feature")["coefficient"].apply(
        lambda s: s.iloc[-1] if len(s) else 0
    )
    top10 = final.abs().nlargest(10).index.tolist()

    fig, ax = plt.subplots(figsize=(10, 6))
    lambdas = path_df["lambda"].unique()
    log_lambdas = np.log(lambdas)

    for feat in feature_names:
        sub = path_df[path_df["feature"] == feat].set_index("lambda")["coefficient"]
        sub = sub.reindex(lambdas).fillna(0)
        if feat in top10:
            ax.plot(np.log(lambdas), sub.values, linewidth=1.4, label=feat)
        else:
            ax.plot(np.log(lambdas), sub.values, linewidth=0.6, color="grey", alpha=0.3)

    ax.axvline(np.log(optimal_lambda), color="black", linestyle="--",
               linewidth=1.2, label=f"CV optimal λ={optimal_lambda:.2e}")
    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax.set_xlabel("log(λ)")
    ax.set_ylabel("Standardised coefficient")
    ax.set_title("LASSO Regularisation Path")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


summary_rows = []

for ticker, sector in SECTORS.items():
    df = pd.read_pickle(os.path.join(MERGED_DIR, f"{ticker}_merged.pkl"))
    df = df.dropna().sort_index()

    split = int(len(df) * TRAIN_RATIO)
    train = df.iloc[:split]
    test  = df.iloc[split:]
    dates = test.index

    for config, features in CONFIGS.items():
        X_train_raw = train[features].astype(float).values
        y_train     = train["Return_Next"].astype(float).values
        X_test_raw  = test[features].astype(float).values
        y_true      = test["Return_Next"].values

        scaler      = StandardScaler()
        X_train     = scaler.fit_transform(X_train_raw)
        X_test      = scaler.transform(X_test_raw)

        tscv  = TimeSeriesSplit(n_splits=N_SPLITS)
        model = LassoCV(
            n_alphas=N_ALPHAS,
            cv=tscv,
            max_iter=10000,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        opt_lambda = model.alpha_

        # — Save model + scaler —
        joblib.dump({"model": model, "scaler": scaler},
                    os.path.join(MODEL_DIR, f"{ticker}_{config}.pkl"))

        # — Save predictions —
        pd.DataFrame({
            "Date": dates, "y_true": y_true, "y_pred": y_pred
        }).to_csv(os.path.join(PRED_DIR, f"{ticker}_{config}.csv"), index=False)

        # — Coefficient table —
        coef_df = pd.DataFrame({
            "feature":  features,
            "coefficient": model.coef_,
            "retained": model.coef_ != 0,
        })
        coef_df.to_csv(
            os.path.join(RESULTS_DIR, f"{ticker}_{config}_coefs.csv"), index=False
        )

        # — Regularisation path —
        alphas_path, coefs_path, _ = lasso_path(
            X_train, y_train,
            alphas=np.sort(model.alphas_)[::-1],
            max_iter=10000,
        )
        path_rows = []
        for i, feat in enumerate(features):
            for j, lam in enumerate(alphas_path):
                path_rows.append({
                    "lambda":      lam,
                    "feature":     feat,
                    "coefficient": coefs_path[i, j],
                })
        path_df = pd.DataFrame(path_rows)
        path_df.to_csv(
            os.path.join(RESULTS_DIR, f"{ticker}_{config}_path.csv"), index=False
        )

        # — Plot —
        plot_reg_path(
            path_df, opt_lambda, features,
            os.path.join(RESULTS_DIR, f"{ticker}_{config}_path.png"),
        )

        n_retained   = int((model.coef_ != 0).sum())
        n_sent_ret   = int((model.coef_[len(PRICE_FEATURES):] != 0).sum()) \
                       if config == "sentiment_augmented" else 0

        summary_rows.append({
            "ticker":                       ticker,
            "sector":                       sector,
            "config":                       config,
            "rmse":                         rmse(y_true, y_pred),
            "oos_r2":                       oos_r2(y_true, y_pred),
            "directional_accuracy":         directional_accuracy(y_true, y_pred),
            "optimal_lambda":               opt_lambda,
            "n_features_retained":          n_retained,
            "n_sentiment_features_retained": n_sent_ret,
        })

        print(f"{ticker} [{config}] | λ={opt_lambda:.2e} retained={n_retained} "
              f"rmse={summary_rows[-1]['rmse']:.5f} r2={summary_rows[-1]['oos_r2']:.4f} "
              f"dir_acc={summary_rows[-1]['directional_accuracy']:.3f}"
              + (f" sent_retained={n_sent_ret}" if config == "sentiment_augmented" else ""))

summary_path = os.path.join(SUMMARY_DIR, "lasso_summary.csv")
pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
print(f"\nSummary saved → {summary_path}")
