import os
import json
import numpy as np
import pandas as pd
import joblib
import optuna
import shap
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

optuna.logging.set_verbosity(optuna.logging.WARNING)

MERGED_DIR  = "Database/merged_data"
MODEL_DIR   = "models/xgboost"
PRED_DIR    = "predictions/xgboost"
RESULTS_DIR = "results/xgboost"
SUMMARY_DIR = "results"
TRAIN_RATIO = 0.80
N_SPLITS    = 5
N_TRIALS    = 50
SEED        = 42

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


def make_objective(X_train, y_train, n_splits, seed):
    tscv = TimeSeriesSplit(n_splits=n_splits)

    def objective(trial):
        params = {
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators":     trial.suggest_int("n_estimators", 100, 1000),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.0, 10.0),
            "random_state":     seed,
            "verbosity":        0,
            "n_jobs":           -1,
        }
        fold_rmses = []
        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            model = XGBRegressor(**params)
            model.fit(X_tr, y_tr, verbose=False)
            preds = model.predict(X_val)
            fold_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))
        return np.mean(fold_rmses)

    return objective


summary_rows = []

for ticker, sector in SECTORS.items():
    df = pd.read_pickle(os.path.join(MERGED_DIR, f"{ticker}_merged.pkl"))
    df = df.dropna().sort_index()

    split = int(len(df) * TRAIN_RATIO)
    train = df.iloc[:split]
    test  = df.iloc[split:]
    dates = test.index

    for config, features in CONFIGS.items():
        print(f"{ticker} [{config}] | Running {N_TRIALS} Optuna trials...")

        X_train = train[features].astype(float).values
        y_train = train["Return_Next"].astype(float).values
        X_test  = test[features].astype(float).values
        y_true  = test["Return_Next"].values

        # — Hyperparameter search —
        sampler = optuna.samplers.TPESampler(seed=SEED)
        study   = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(make_objective(X_train, y_train, N_SPLITS, SEED),
                       n_trials=N_TRIALS, show_progress_bar=False)

        best_params = study.best_params
        best_params.update({"random_state": SEED, "verbosity": 0, "n_jobs": -1})

        # — Save best params —
        with open(os.path.join(RESULTS_DIR, f"{ticker}_{config}_best_params.json"), "w") as f:
            json.dump(best_params, f, indent=2)

        # — Refit on full training set —
        model = XGBRegressor(**best_params)
        model.fit(X_train, y_train, verbose=False)

        joblib.dump(model, os.path.join(MODEL_DIR, f"{ticker}_{config}.pkl"))

        # — Predictions —
        y_pred = model.predict(X_test)
        pd.DataFrame({
            "Date": dates, "y_true": y_true, "y_pred": y_pred
        }).to_csv(os.path.join(PRED_DIR, f"{ticker}_{config}.csv"), index=False)

        # — Gain-based feature importance —
        scores = model.get_booster().get_score(importance_type="gain")
        gain_df = pd.DataFrame([
            {"feature": f, "gain": scores.get(f"f{i}", 0.0)}
            for i, f in enumerate(features)
        ]).sort_values("gain", ascending=False)
        gain_df.to_csv(
            os.path.join(RESULTS_DIR, f"{ticker}_{config}_gain_importance.csv"), index=False
        )

        # — SHAP values —
        explainer  = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(X_test)
        mean_abs_shap = pd.DataFrame({
            "feature":        features,
            "mean_abs_shap":  np.abs(shap_vals).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False)
        mean_abs_shap.to_csv(
            os.path.join(RESULTS_DIR, f"{ticker}_{config}_shap.csv"), index=False
        )

        fig, ax = plt.subplots()
        shap.summary_plot(shap_vals, X_test, feature_names=features, show=False)
        plt.tight_layout()
        plt.savefig(
            os.path.join(RESULTS_DIR, f"{ticker}_{config}_shap_summary.png"), dpi=150
        )
        plt.close("all")

        summary_rows.append({
            "ticker":               ticker,
            "sector":               sector,
            "config":               config,
            "rmse":                 rmse(y_true, y_pred),
            "oos_r2":               oos_r2(y_true, y_pred),
            "directional_accuracy": directional_accuracy(y_true, y_pred),
            "best_n_estimators":    best_params["n_estimators"],
            "best_max_depth":       best_params["max_depth"],
        })

        print(f"  → λ best trial rmse={study.best_value:.5f} | "
              f"test rmse={summary_rows[-1]['rmse']:.5f} "
              f"r2={summary_rows[-1]['oos_r2']:.4f} "
              f"dir_acc={summary_rows[-1]['directional_accuracy']:.3f}")

summary_path = os.path.join(SUMMARY_DIR, "xgboost_summary.csv")
pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
print(f"\nSummary saved → {summary_path}")
