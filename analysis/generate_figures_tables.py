import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

plt.rcParams.update({
    "font.size":        12,
    "axes.titlesize":   15,
    "axes.titleweight": "bold",
    "axes.labelsize":   13,
    "xtick.labelsize":  12,
    "ytick.labelsize":  12,
    "legend.fontsize":  12,
    "figure.titlesize": 16,
})

OUT_DIR = "dissertation_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

MODELS  = ["ols", "lasso", "xgboost", "lstm"]
CONFIGS = ["price_only", "sentiment_augmented"]
SECTORS = ["Technology", "Healthcare", "Energy"]
MODEL_LABELS = {"ols": "OLS", "lasso": "LASSO", "xgboost": "XGBoost", "lstm": "LSTM"}
CONFIG_LABELS = {"price_only": "Price-Only", "sentiment_augmented": "Sentiment-Aug."}

SECTOR_STOCKS = {
    "Technology": ["AAPL", "MSFT", "NVDA", "TSLA", "META"],
    "Healthcare":  ["PFE", "REGN", "JNJ", "LLY", "BMY"],
    "Energy":      ["XOM", "CVX", "BP", "SHEL", "EOG"],
}

MODEL_COLORS  = {"ols": "#4C72B0", "lasso": "#DD8452", "xgboost": "#55A868", "lstm": "#C44E52"}
CONFIG_HATCH  = {"price_only": "", "sentiment_augmented": "//"}


def load_summary(model):
    path = f"results/{model}_summary.csv"
    df = pd.read_csv(path)
    if model == "lstm":
        df = df[df["lookback"] == 5]
    df["model"] = model
    return df[["ticker", "sector", "model", "config", "rmse", "oos_r2", "directional_accuracy"]]


all_results = pd.concat([load_summary(m) for m in MODELS], ignore_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 4.1 — Cross-stock mean RMSE, OOS R², DA per model × config
# ══════════════════════════════════════════════════════════════════════════════
table41_rows = []
for model in MODELS:
    for config in CONFIGS:
        sub = all_results[(all_results["model"] == model) & (all_results["config"] == config)]
        table41_rows.append({
            "Model":                MODEL_LABELS[model],
            "Config":               CONFIG_LABELS[config],
            "RMSE (mean)":          round(sub["rmse"].mean(), 5),
            "RMSE (std)":           round(sub["rmse"].std(), 5),
            "OOS R² (mean)":        round(sub["oos_r2"].mean(), 4),
            "OOS R² (std)":         round(sub["oos_r2"].std(), 4),
            "Dir. Acc. (mean)":     round(sub["directional_accuracy"].mean(), 4),
            "Dir. Acc. (std)":      round(sub["directional_accuracy"].std(), 4),
        })

table41 = pd.DataFrame(table41_rows)
table41.to_csv(os.path.join(OUT_DIR, "table_4_1_cross_stock_metrics.csv"), index=False)
print("Table 4.1 saved")


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 4.2 — Sector-level mean metrics per model × config
# ══════════════════════════════════════════════════════════════════════════════
table42_rows = []
for sector in SECTORS:
    for model in MODELS:
        for config in CONFIGS:
            sub = all_results[
                (all_results["sector"] == sector) &
                (all_results["model"] == model) &
                (all_results["config"] == config)
            ]
            if sub.empty:
                continue
            table42_rows.append({
                "Sector":           sector,
                "Model":            MODEL_LABELS[model],
                "Config":           CONFIG_LABELS[config],
                "RMSE (mean)":      round(sub["rmse"].mean(), 5),
                "RMSE (std)":       round(sub["rmse"].std(), 5),
                "OOS R² (mean)":    round(sub["oos_r2"].mean(), 4),
                "OOS R² (std)":     round(sub["oos_r2"].std(), 4),
                "Dir. Acc. (mean)": round(sub["directional_accuracy"].mean(), 4),
                "Dir. Acc. (std)":  round(sub["directional_accuracy"].std(), 4),
            })

table42 = pd.DataFrame(table42_rows)
table42.to_csv(os.path.join(OUT_DIR, "table_4_2_sector_metrics.csv"), index=False)
print("Table 4.2 saved")


# ══════════════════════════════════════════════════════════════════════════════
# TABLE 4.3 — Sector metrics per regime per model × config
# ══════════════════════════════════════════════════════════════════════════════
regime_df = pd.read_csv("results/regime_metrics.csv")
table43_rows = []
for sector in SECTORS:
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
                table43_rows.append({
                    "Sector":           sector,
                    "Model":            MODEL_LABELS[model],
                    "Config":           CONFIG_LABELS[config],
                    "Regime":           regime.capitalize() + "-Vol",
                    "RMSE (mean)":      round(sub["rmse"].mean(), 5),
                    "OOS R² (mean)":    round(sub["oos_r2"].mean(), 4),
                    "Dir. Acc. (mean)": round(sub["directional_accuracy"].mean(), 4),
                })

table43 = pd.DataFrame(table43_rows)
table43.to_csv(os.path.join(OUT_DIR, "table_4_3_regime_sector_metrics.csv"), index=False)
print("Table 4.3 saved")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.1 — Bar plot of mean OOS R² per stock, grouped by model & config
# ══════════════════════════════════════════════════════════════════════════════
all_stocks = [s for stocks in SECTOR_STOCKS.values() for s in stocks]
x = np.arange(len(all_stocks))
n_bars = len(MODELS) * len(CONFIGS)
width  = 0.8 / n_bars

fig, ax = plt.subplots(figsize=(22, 7))
for i, model in enumerate(MODELS):
    for j, config in enumerate(CONFIGS):
        idx = i * len(CONFIGS) + j
        vals = []
        for ticker in all_stocks:
            row = all_results[
                (all_results["ticker"] == ticker) &
                (all_results["model"] == model) &
                (all_results["config"] == config)
            ]["oos_r2"]
            vals.append(float(row.values[0]) if not row.empty else 0)
        offset = (idx - n_bars / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, vals, width,
            color=MODEL_COLORS[model],
            hatch=CONFIG_HATCH[config],
            alpha=0.85,
            label=f"{MODEL_LABELS[model]} {CONFIG_LABELS[config]}" if True else "",
            edgecolor="white", linewidth=0.4,
        )

ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_xticks(x)
ax.set_xticklabels(all_stocks, rotation=45, ha="right", fontsize=20)
ax.set_ylabel("OOS R²", fontsize=16)
ax.set_title("Out-of-Sample R² per Stock — All Models and Configurations", fontsize=22)
ax.tick_params(axis="y", labelsize=15)

# Add sector dividers
sector_boundaries = [0, 5, 10, 15]
sector_names = list(SECTOR_STOCKS.keys())
for k in range(3):
    mid = (sector_boundaries[k] + sector_boundaries[k + 1]) / 2 - 0.5
    ax.text(mid, ax.get_ylim()[0] * 0.97, sector_names[k],
            ha="center", va="bottom", fontsize=16, color="grey")
for boundary in [4.5, 9.5]:
    ax.axvline(boundary, color="grey", linewidth=0.8, linestyle=":")

legend_handles = [
    mpatches.Patch(color=MODEL_COLORS[m], label=MODEL_LABELS[m]) for m in MODELS
]
legend_handles += [
    mpatches.Patch(facecolor="white", edgecolor="black", hatch="", label="Price-Only"),
    mpatches.Patch(facecolor="white", edgecolor="black", hatch="//", label="Sentiment-Aug."),
]
ax.legend(handles=legend_handles, fontsize=15, ncol=3, loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "figure_4_1_oos_r2_per_stock.png"), dpi=150)
plt.close()
print("Figure 4.1 saved")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.2 — LASSO regularisation paths (representative stocks)
# ══════════════════════════════════════════════════════════════════════════════
rep_stocks = {"Technology": "TSLA", "Healthcare": "REGN", "Energy": "XOM"}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (sector, ticker) in zip(axes, rep_stocks.items()):
    path_file = f"results/lasso/{ticker}_sentiment_augmented_path.csv"
    if not os.path.exists(path_file):
        ax.set_title(f"{ticker} (path not found)")
        continue
    path_df = pd.read_csv(path_file)
    params_file = f"results/lasso/{ticker}_sentiment_augmented_coefs.csv"
    coef_df = pd.read_csv(params_file)
    opt_alpha_file = f"results/lasso_summary.csv"
    lasso_sum = pd.read_csv(opt_alpha_file)
    opt_lam = float(lasso_sum[
        (lasso_sum["ticker"] == ticker) & (lasso_sum["config"] == "sentiment_augmented")
    ]["optimal_lambda"].values[0])

    top10 = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index).head(5)["feature"].tolist()
    lambdas = sorted(path_df["lambda"].unique())

    for feat in path_df["feature"].unique():
        sub = path_df[path_df["feature"] == feat].set_index("lambda")["coefficient"].reindex(lambdas).fillna(0)
        if feat in top10:
            ax.plot(np.log(lambdas), sub.values, linewidth=1.5, label=feat)

    ax.axvline(np.log(opt_lam), color="black", linestyle="--", linewidth=1.4,
               label=f"CV λ={opt_lam:.2e}")
    ax.axhline(0, color="black", linewidth=0.4, linestyle=":")
    ax.set_title(f"{ticker} ({sector})")
    ax.set_xlabel("log(λ)")
    if ticker == "TSLA":
        ax.set_ylabel("Standardised coefficient")
    ax.legend(fontsize=11, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), frameon=True, edgecolor="#cccccc")

plt.suptitle("LASSO Regularisation Paths — Sentiment-Augmented (Representative Stocks)", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.subplots_adjust(bottom=0.32, top=0.90)
plt.savefig(os.path.join(OUT_DIR, "figure_4_2_lasso_reg_paths.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Figure 4.2 saved")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.3 — DM heatmap (stocks × models, coloured by sign + significance)
# ══════════════════════════════════════════════════════════════════════════════
dm_df = pd.read_csv("results/diebold_mariano.csv")
DM_MODELS = ["ols", "xgboost", "lstm"]

fig, axes = plt.subplots(1, len(DM_MODELS), figsize=(14, 8), sharey=True)
for ax, model in zip(axes, DM_MODELS):
    sub = dm_df[dm_df["model"] == model].set_index("ticker")
    dm_vals = sub["dm_stat"].reindex(all_stocks)
    p_vals  = sub["p_value"].reindex(all_stocks)

    colors = []
    for ticker in all_stocks:
        if ticker not in sub.index:
            colors.append("lightgrey")
            continue
        dm = sub.loc[ticker, "dm_stat"]
        p  = sub.loc[ticker, "p_value"]
        if dm > 0 and p < 0.05:
            colors.append("#2ecc71")
        elif dm > 0:
            colors.append("#a8e6cf")
        elif dm < 0 and p < 0.05:
            colors.append("#e74c3c")
        else:
            colors.append("#f5a9a9")

    bars = ax.barh(all_stocks, dm_vals.fillna(0).values, color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(MODEL_LABELS[model])
    ax.set_xlabel("DM stat")
    ax.tick_params(axis="y", labelsize=13)

    for i, (ticker, bar) in enumerate(zip(all_stocks, bars)):
        if ticker in sub.index and sub.loc[ticker, "p_value"] < 0.05:
            ax.text(bar.get_width() + 0.02 * np.sign(bar.get_width() + 1e-9),
                    bar.get_y() + bar.get_height() / 2,
                    "*", va="center", fontsize=12)

legend_patches = [
    mpatches.Patch(color="#2ecc71",  label="Sent. helps (p<0.05)"),
    mpatches.Patch(color="#a8e6cf",  label="Sent. helps (n.s.)"),
    mpatches.Patch(color="#e74c3c",  label="Sent. hurts (p<0.05)"),
    mpatches.Patch(color="#f5a9a9",  label="Sent. hurts (n.s.)"),
]
axes[-1].legend(handles=legend_patches, fontsize=12, loc="lower right")
plt.suptitle("Diebold-Mariano Test Statistics\n(positive = sentiment-augmented beats price-only)", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "figure_4_3_dm_heatmap.png"), dpi=150)
plt.close()
print("Figure 4.3 saved")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.4 — Mean RMSE improvement per sector per model
# (already produced by evaluation_framework.py — copy with dissertation name)
# ══════════════════════════════════════════════════════════════════════════════
import shutil
src = "results/sector_sentiment_improvement.png"
if os.path.exists(src):
    shutil.copy(src, os.path.join(OUT_DIR, "figure_4_4_sector_rmse_improvement.png"))
    print("Figure 4.4 saved (copied from evaluation_framework output)")
else:
    print("Figure 4.4 — source not found, regenerating...")
    sector_summary = pd.read_csv("results/sector_summary.csv")
    x = np.arange(len(SECTORS))
    width = 0.2
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, model in enumerate(MODELS):
        improvements = []
        for sector in SECTORS:
            po = sector_summary[(sector_summary["sector"] == sector) & (sector_summary["model"] == model) & (sector_summary["config"] == "price_only")]["rmse_mean"]
            sa = sector_summary[(sector_summary["sector"] == sector) & (sector_summary["model"] == model) & (sector_summary["config"] == "sentiment_augmented")]["rmse_mean"]
            improvements.append(float(po.values[0]) - float(sa.values[0]) if not po.empty and not sa.empty else 0)
        ax.bar(x + i * width, improvements, width, label=MODEL_LABELS[model], color=list(MODEL_COLORS.values())[i])
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(SECTORS)
    ax.set_xlabel("Sector")
    ax.set_ylabel("RMSE improvement (price_only − sentiment_augmented)")
    ax.set_title("Sentiment RMSE Improvement by Sector and Model")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "figure_4_4_sector_rmse_improvement.png"), dpi=150)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.5 — Lag decay curves per sector
# ══════════════════════════════════════════════════════════════════════════════
lag_df = pd.read_csv("results/lag_decay.csv")
lags = sorted(lag_df["lag"].unique())
sector_colors = {"Technology": "#4C72B0", "Healthcare": "#55A868", "Energy": "#DD8452"}

fig, ax = plt.subplots(figsize=(11, 6))
for sector in SECTORS:
    sub   = lag_df[lag_df["sector"] == sector]
    means = sub.groupby("lag")["oos_r2"].mean().reindex(lags)
    stds  = sub.groupby("lag")["oos_r2"].std().reindex(lags)
    ax.plot(lags, means.values, marker="o", label=sector, color=sector_colors[sector], linewidth=2.5)
    ax.fill_between(lags, (means - stds).values, (means + stds).values,
                    alpha=0.15, color=sector_colors[sector])

ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
ax.set_xlabel("Sentiment lag (days)")
ax.set_ylabel("OOS R² (mean across sector ± 1 std)")
ax.set_title("Sentiment Lag Decay by Sector")
ax.set_xticks(lags)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "figure_4_5_lag_decay.png"), dpi=150)
plt.close()
print("Figure 4.5 saved")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4.6 — Sentiment R² improvement in high-vol vs low-vol regimes,
#              grouped by sector and model
# ══════════════════════════════════════════════════════════════════════════════
reg_sec = pd.read_csv("results/regime_sector_summary.csv")

bar_width  = 0.18
sector_gap = 0.9   # distance between sector group centres
n_models   = len(MODELS)
group_span = n_models * bar_width  # width of one sector's bars

fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

for ax, regime in zip(axes, ["high", "low"]):
    for s_idx, sector in enumerate(SECTORS):
        for m_idx, model in enumerate(MODELS):
            po = reg_sec[
                (reg_sec["sector"] == sector) & (reg_sec["model"] == model) &
                (reg_sec["config"] == "price_only") & (reg_sec["regime"] == regime)
            ]["oos_r2_mean"]
            sa = reg_sec[
                (reg_sec["sector"] == sector) & (reg_sec["model"] == model) &
                (reg_sec["config"] == "sentiment_augmented") & (reg_sec["regime"] == regime)
            ]["oos_r2_mean"]
            if po.empty or sa.empty:
                continue
            delta = float(sa.values[0]) - float(po.values[0])
            x = s_idx * sector_gap + m_idx * bar_width
            ax.bar(
                x, delta, width=bar_width * 0.88,
                color=MODEL_COLORS[model],
                edgecolor="white", linewidth=0.5,
                label=MODEL_LABELS[model] if s_idx == 0 else "",
            )

    sector_centres = [s * sector_gap + (group_span - bar_width) / 2 for s in range(len(SECTORS))]
    ax.set_xticks(sector_centres)
    ax.set_xticklabels(SECTORS, fontsize=14)
    ax.axhline(0, color="black", linewidth=1.0, linestyle="--")
    ax.set_title(f"{regime.capitalize()}-Volatility Regime", fontsize=16, fontweight="bold", pad=10)
    ax.set_xlabel("Sector", fontsize=14, labelpad=8)
    ax.tick_params(axis="y", labelsize=13)
    ax.tick_params(axis="x", length=0)
    if ax is axes[0]:
        ax.set_ylabel("ΔR²  (sentiment-augmented − price-only)", fontsize=14, labelpad=10)

handles = [mpatches.Patch(color=MODEL_COLORS[m], label=MODEL_LABELS[m]) for m in MODELS]
fig.legend(
    handles=handles, title="Model", title_fontsize=13, fontsize=13,
    loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
    frameon=True, edgecolor="#cccccc",
)

plt.suptitle(
    "Sentiment R² Improvement by Volatility Regime and Sector",
    fontsize=17, fontweight="bold", y=1.01,
)
plt.tight_layout(rect=[0, 0.07, 1, 1])
plt.savefig(os.path.join(OUT_DIR, "figure_4_6_regime_improvement.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Figure 4.6 saved")

print(f"\nAll outputs saved to → {OUT_DIR}/")
