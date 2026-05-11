import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from scipy import stats
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

MERGED_DIR  = "Database/merged_data"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "TSLA": "Technology", "META": "Technology",
    "PFE":  "Healthcare", "REGN": "Healthcare", "JNJ":  "Healthcare",
    "LLY":  "Healthcare", "BMY":  "Healthcare",
    "XOM":  "Energy",     "CVX":  "Energy",     "BP":   "Energy",
    "SHEL": "Energy",     "EOG":  "Energy",
}
SECTOR_STOCKS = {}
for t, s in SECTORS.items():
    SECTOR_STOCKS.setdefault(s, []).append(t)

MODELS = ["ols", "lasso", "xgboost", "lstm"]
CONFIGS = ["price_only", "sentiment_augmented"]
TRAIN_RATIO = 0.80

PRICE_FEATURES = [
    "Daily_Return", "Momentum_5", "Momentum_20",
    "Volatility_5", "Volatility_20", "Vol_Ratio",
    "Volume_Relative_20", "HL_Range", "OC_Return",
    "Market_Return", "Return_L1", "Return_L2", "Return_L3",
    "Day_of_Week",
]

LAG_SENTIMENT = {
    0: ["mean_positive", "mean_negative", "mean_neutral", "headline_count", "net_sentiment"],
    1: ["mean_positive_L1", "mean_negative_L1", "mean_neutral_L1", "net_sentiment_L1", "headline_count_L1"],
    2: ["mean_positive_L2", "mean_negative_L2", "mean_neutral_L2", "net_sentiment_L2", "headline_count_L2"],
    3: ["mean_positive_L3", "mean_negative_L3", "mean_neutral_L3", "net_sentiment_L3", "headline_count_L3"],
    5: ["mean_positive_L5", "mean_negative_L5", "mean_neutral_L5", "net_sentiment_L5", "headline_count_L5"],
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_preds(model, ticker, config):
    if model == "lstm":
        path = f"predictions/lstm/{ticker}_{config}_lb5.csv"
    else:
        path = f"predictions/{model}/{ticker}_{config}.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["Date"]).set_index("Date")


def oos_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def dir_acc(y_true, y_pred):
    return np.mean((y_pred > 0) == (y_true > 0))


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def dm_test(e1, e2):
    """Diebold-Mariano with Newey-West HAC, h=1 (two-sided)."""
    d = e1 - e2
    T = len(d)
    d_bar = d.mean()
    lags = max(1, int(np.floor(T ** (1 / 3))))
    gamma0 = np.var(d, ddof=1)
    nw_var = gamma0
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        gamma_lag = np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar))
        nw_var += 2 * w * gamma_lag
    nw_var = max(nw_var, 1e-16)
    dm_stat = d_bar / np.sqrt(nw_var / T)
    p_value = 2 * (1 - stats.t.cdf(abs(dm_stat), df=T - 1))
    return float(dm_stat), float(p_value)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DIEBOLD-MARIANO TESTS
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("ANALYSIS 1 — Diebold-Mariano Tests")
print("=" * 60)

dm_rows = []
for model in MODELS:
    for ticker, sector in SECTORS.items():
        po = load_preds(model, ticker, "price_only")
        sa = load_preds(model, ticker, "sentiment_augmented")
        if po is None or sa is None:
            print(f"  SKIP {ticker} [{model}] — predictions not found")
            continue

        common = po.index.intersection(sa.index)
        po, sa = po.loc[common], sa.loc[common]

        e1 = (po["y_true"].values - po["y_pred"].values) ** 2
        e2 = (sa["y_true"].values - sa["y_pred"].values) ** 2

        dm_stat, p_val = dm_test(e1, e2)
        dm_rows.append({
            "ticker":          ticker,
            "sector":          sector,
            "model":           model,
            "dm_stat":         dm_stat,
            "p_value":         p_val,
            "sentiment_helps": dm_stat > 0,
        })
        print(f"  {ticker} [{model}] dm={dm_stat:.3f} p={p_val:.3f} helps={dm_stat > 0}")

dm_df = pd.DataFrame(dm_rows)
dm_df.to_csv(os.path.join(RESULTS_DIR, "diebold_mariano.csv"), index=False)
print(f"Saved → results/diebold_mariano.csv\n")


# ══════════════════════════════════════════════════════════════════════════════
# 2. CROSS-SECTOR COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("ANALYSIS 2 — Cross-Sector Comparison")
print("=" * 60)

def load_model_summary(model):
    path = os.path.join(RESULTS_DIR, f"{model}_summary.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if model == "lstm":
        df = df[df["lookback"] == 5]
    df["model"] = model
    return df[["ticker", "sector", "model", "config", "rmse", "oos_r2", "directional_accuracy"]]

all_results = pd.concat(
    [s for s in [load_model_summary(m) for m in MODELS] if s is not None],
    ignore_index=True,
)

sector_summary_rows = []
for sector in SECTOR_STOCKS:
    for model in MODELS:
        for config in CONFIGS:
            sub = all_results[
                (all_results["sector"] == sector) &
                (all_results["model"] == model) &
                (all_results["config"] == config)
            ]
            if sub.empty:
                continue
            sector_summary_rows.append({
                "sector":        sector,
                "model":         model,
                "config":        config,
                "rmse_mean":     sub["rmse"].mean(),
                "rmse_std":      sub["rmse"].std(),
                "oos_r2_mean":   sub["oos_r2"].mean(),
                "oos_r2_std":    sub["oos_r2"].std(),
                "dir_acc_mean":  sub["directional_accuracy"].mean(),
                "dir_acc_std":   sub["directional_accuracy"].std(),
            })

sector_summary_df = pd.DataFrame(sector_summary_rows)
sector_summary_df.to_csv(os.path.join(RESULTS_DIR, "sector_summary.csv"), index=False)

# Paired t-tests
ttest_rows = []
for sector in SECTOR_STOCKS:
    for model in MODELS:
        for metric in ["rmse", "oos_r2", "directional_accuracy"]:
            po_vals = all_results[
                (all_results["sector"] == sector) &
                (all_results["model"] == model) &
                (all_results["config"] == "price_only")
            ].set_index("ticker")[metric]
            sa_vals = all_results[
                (all_results["sector"] == sector) &
                (all_results["model"] == model) &
                (all_results["config"] == "sentiment_augmented")
            ].set_index("ticker")[metric]

            common = po_vals.index.intersection(sa_vals.index)
            if len(common) < 2:
                continue

            diff = sa_vals.loc[common].values - po_vals.loc[common].values
            t_stat, p_val = stats.ttest_rel(
                sa_vals.loc[common].values, po_vals.loc[common].values
            )
            ttest_rows.append({
                "sector":    sector,
                "model":     model,
                "metric":    metric,
                "mean_diff": diff.mean(),
                "t_stat":    t_stat,
                "p_value":   p_val,
            })

ttest_df = pd.DataFrame(ttest_rows)
ttest_df.to_csv(os.path.join(RESULTS_DIR, "sector_paired_ttests.csv"), index=False)

# Bar chart: mean RMSE improvement per sector per model
fig, ax = plt.subplots(figsize=(10, 5))
sectors   = list(SECTOR_STOCKS.keys())
x         = np.arange(len(sectors))
width     = 0.2
bar_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

for i, model in enumerate(MODELS):
    improvements = []
    for sector in sectors:
        po_rmse = sector_summary_df[
            (sector_summary_df["sector"] == sector) &
            (sector_summary_df["model"] == model) &
            (sector_summary_df["config"] == "price_only")
        ]["rmse_mean"]
        sa_rmse = sector_summary_df[
            (sector_summary_df["sector"] == sector) &
            (sector_summary_df["model"] == model) &
            (sector_summary_df["config"] == "sentiment_augmented")
        ]["rmse_mean"]
        if po_rmse.empty or sa_rmse.empty:
            improvements.append(0)
        else:
            improvements.append(float(po_rmse.values[0]) - float(sa_rmse.values[0]))
    ax.bar(x + i * width, improvements, width, label=model.upper(), color=bar_colors[i])

ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(sectors)
ax.set_xlabel("Sector")
ax.set_ylabel("RMSE improvement (price_only − sentiment_augmented)")
ax.set_title("Sentiment RMSE Improvement by Sector and Model")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sector_sentiment_improvement.png"), dpi=150)
plt.close()

print(f"Saved → results/sector_summary.csv")
print(f"Saved → results/sector_paired_ttests.csv")
print(f"Saved → results/sector_sentiment_improvement.png\n")


# ══════════════════════════════════════════════════════════════════════════════
# 3. LAGGED SENTIMENT DECAY
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("ANALYSIS 3 — Lagged Sentiment Decay")
print("=" * 60)

lag_rows = []
for ticker, sector in SECTORS.items():
    df = pd.read_pickle(os.path.join(MERGED_DIR, f"{ticker}_merged.pkl"))
    df = df.dropna().sort_index()
    split = int(len(df) * TRAIN_RATIO)
    train, test = df.iloc[:split], df.iloc[split:]

    y_train = train["Return_Next"].astype(float).values
    y_true  = test["Return_Next"].values

    for lag_k, sent_cols in LAG_SENTIMENT.items():
        features = PRICE_FEATURES + sent_cols
        X_train_raw = train[features].astype(float).values
        X_test_raw  = test[features].astype(float).values

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test  = scaler.transform(X_test_raw)

        tscv  = TimeSeriesSplit(n_splits=5)
        model = LassoCV(n_alphas=100, cv=tscv, max_iter=10000, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        lag_rows.append({
            "ticker":               ticker,
            "sector":               sector,
            "lag":                  lag_k,
            "rmse":                 rmse(y_true, y_pred),
            "oos_r2":               oos_r2(y_true, y_pred),
            "directional_accuracy": dir_acc(y_true, y_pred),
        })
        print(f"  {ticker} lag={lag_k} rmse={lag_rows[-1]['rmse']:.5f} r2={lag_rows[-1]['oos_r2']:.4f}")

lag_df = pd.DataFrame(lag_rows)
lag_df.to_csv(os.path.join(RESULTS_DIR, "lag_decay.csv"), index=False)

# Plots: per-sector and combined
lags = sorted(LAG_SENTIMENT.keys())
sector_colors = {"Technology": "#4C72B0", "Healthcare": "#55A868", "Energy": "#DD8452"}

fig_all, ax_all = plt.subplots(figsize=(8, 5))
for sector, stocks in SECTOR_STOCKS.items():
    sub = lag_df[lag_df["sector"] == sector]
    means = sub.groupby("lag")["oos_r2"].mean().reindex(lags)
    stds  = sub.groupby("lag")["oos_r2"].std().reindex(lags)
    ax_all.plot(lags, means.values, marker="o", label=sector, color=sector_colors[sector])
    ax_all.fill_between(
        lags,
        (means - stds).values,
        (means + stds).values,
        alpha=0.15, color=sector_colors[sector],
    )

    fig_s, ax_s = plt.subplots(figsize=(7, 4))
    ax_s.plot(lags, means.values, marker="o", color=sector_colors[sector])
    ax_s.fill_between(lags, (means - stds).values, (means + stds).values, alpha=0.2, color=sector_colors[sector])
    ax_s.set_xlabel("Sentiment lag (days)")
    ax_s.set_ylabel("OOS R²")
    ax_s.set_title(f"Sentiment Lag Decay — {sector}")
    ax_s.set_xticks(lags)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"lag_decay_{sector.lower()}.png"), dpi=150)
    plt.close(fig_s)

ax_all.set_xlabel("Sentiment lag (days)")
ax_all.set_ylabel("OOS R² (mean across sector)")
ax_all.set_title("Sentiment Lag Decay — All Sectors")
ax_all.set_xticks(lags)
ax_all.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "lag_decay_all_sectors.png"), dpi=150)
plt.close(fig_all)

print(f"Saved → results/lag_decay.csv + lag_decay plots\n")


# ══════════════════════════════════════════════════════════════════════════════
# 4. REGIME-DEPENDENT EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("ANALYSIS 4 — Regime-Dependent Evaluation")
print("=" * 60)

def regime_metrics(y_true, y_pred, mask, label):
    if mask.sum() < 5:
        return None
    yt, yp = y_true[mask], y_pred[mask]
    return {
        "regime":               label,
        "n_obs":                int(mask.sum()),
        "rmse":                 rmse(yt, yp),
        "oos_r2":               oos_r2(yt, yp),
        "directional_accuracy": dir_acc(yt, yp),
    }


regime_rows   = []
tercile_rows  = []

for model in MODELS:
    for ticker, sector in SECTORS.items():
        df = pd.read_pickle(os.path.join(MERGED_DIR, f"{ticker}_merged.pkl"))
        df = df.dropna().sort_index()
        split = int(len(df) * TRAIN_RATIO)
        test  = df.iloc[split:]

        # 20-day rolling vol on test set returns
        test_returns = test["Daily_Return"]
        rolling_vol  = test_returns.rolling(20, min_periods=1).std()

        median_vol = rolling_vol.median()
        tercile_33 = rolling_vol.quantile(1 / 3)
        tercile_67 = rolling_vol.quantile(2 / 3)

        for config in CONFIGS:
            preds = load_preds(model, ticker, config)
            if preds is None:
                continue

            common    = preds.index.intersection(test.index)
            preds     = preds.loc[common]
            vol_align = rolling_vol.reindex(common)

            y_true = preds["y_true"].values
            y_pred = preds["y_pred"].values
            vol    = vol_align.values

            for label, mask in [
                ("high", vol >= median_vol),
                ("low",  vol <  median_vol),
            ]:
                row = regime_metrics(y_true, y_pred, mask, label)
                if row:
                    row.update({"ticker": ticker, "sector": sector,
                                "model": model, "config": config})
                    regime_rows.append(row)

            for label, mask in [
                ("low",    vol <  tercile_33),
                ("medium", (vol >= tercile_33) & (vol < tercile_67)),
                ("high",   vol >= tercile_67),
            ]:
                row = regime_metrics(y_true, y_pred, mask, label)
                if row:
                    row.update({"ticker": ticker, "sector": sector,
                                "model": model, "config": config})
                    tercile_rows.append(row)

regime_df = pd.DataFrame(regime_rows)
regime_df.to_csv(os.path.join(RESULTS_DIR, "regime_metrics.csv"), index=False)

tercile_df = pd.DataFrame(tercile_rows)
tercile_df.to_csv(os.path.join(RESULTS_DIR, "regime_terciles.csv"), index=False)

# Sector-aggregated regime summary
regime_sector_rows = []
for sector in SECTOR_STOCKS:
    for model in MODELS:
        for config in CONFIGS:
            for regime in ["high", "low"]:
                sub = regime_df[
                    (regime_df["sector"] == sector) &
                    (regime_df["model"] == model) &
                    (regime_df["config"] == config) &
                    (regime_df["regime"] == regime)
                ]
                if sub.empty:
                    continue
                regime_sector_rows.append({
                    "sector":        sector,
                    "model":         model,
                    "config":        config,
                    "regime":        regime,
                    "rmse_mean":     sub["rmse"].mean(),
                    "oos_r2_mean":   sub["oos_r2"].mean(),
                    "dir_acc_mean":  sub["directional_accuracy"].mean(),
                })

regime_sector_df = pd.DataFrame(regime_sector_rows)
regime_sector_df.to_csv(os.path.join(RESULTS_DIR, "regime_sector_summary.csv"), index=False)

# Regime comparison plot: sentiment improvement in high vs low vol per model
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, regime in zip(axes, ["high", "low"]):
    improvements = {model: [] for model in MODELS}
    for model in MODELS:
        for ticker in SECTORS:
            for r in ["high", "low"]:
                if r != regime:
                    continue
                po_row = regime_df[
                    (regime_df["ticker"] == ticker) &
                    (regime_df["model"] == model) &
                    (regime_df["config"] == "price_only") &
                    (regime_df["regime"] == regime)
                ]
                sa_row = regime_df[
                    (regime_df["ticker"] == ticker) &
                    (regime_df["model"] == model) &
                    (regime_df["config"] == "sentiment_augmented") &
                    (regime_df["regime"] == regime)
                ]
                if po_row.empty or sa_row.empty:
                    continue
                improvements[model].append(
                    float(po_row["rmse"].values[0]) - float(sa_row["rmse"].values[0])
                )

    means = [np.mean(improvements[m]) if improvements[m] else 0 for m in MODELS]
    ax.bar(MODELS, means, color=bar_colors)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"{regime.capitalize()}-Volatility Regime")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE improvement (price_only − sentiment_augmented)")

plt.suptitle("Sentiment RMSE Improvement by Volatility Regime", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "regime_comparison.png"), dpi=150)
plt.close()

print(f"Saved → results/regime_metrics.csv")
print(f"Saved → results/regime_terciles.csv")
print(f"Saved → results/regime_sector_summary.csv")
print(f"Saved → results/regime_comparison.png")
print("\nAll analyses complete.")
