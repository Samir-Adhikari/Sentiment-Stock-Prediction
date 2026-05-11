import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

MERGED_DIR = "Database/merged_data"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PRICE_FEATURES = [
    "Daily_Return", "Momentum_5", "Momentum_20",
    "Volatility_5", "Volatility_20", "Vol_Ratio",
    "Volume_Relative_20", "HL_Range", "OC_Return",
    "Market_Return", "Excess_Return",
    "Return_L1", "Return_L2", "Return_L3",
    "Day_of_Week",
]

STOCKS = [
    "AAPL", "MSFT", "NVDA", "TSLA", "META",
    "PFE", "REGN", "JNJ", "LLY", "BMY",
    "XOM", "CVX", "BP", "SHEL", "EOG",
]

# ── Load & pool ────────────────────────────────────────────────────────────────
frames = []
for stock in STOCKS:
    path = os.path.join(MERGED_DIR, f"{stock}_merged.pkl")
    df = pd.read_pickle(path)
    missing = [c for c in PRICE_FEATURES if c not in df.columns]
    if missing:
        print(f"WARNING {stock}: missing columns {missing}")
        continue
    frames.append(df[PRICE_FEATURES])

pooled = pd.concat(frames, ignore_index=True).dropna()
print(f"Pooled dataset: {len(pooled):,} rows across {len(frames)} stocks\n")

# ── Stage 1 — Correlation ──────────────────────────────────────────────────────
print("=" * 60)
print("STAGE 1 — PEARSON CORRELATION")
print("=" * 60)

corr = pooled.corr()

fig, ax = plt.subplots(figsize=(13, 11))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
    vmin=-1, vmax=1, linewidths=0.4, annot_kws={"size": 7}, ax=ax,
)
ax.set_title("Price Feature Correlation Matrix (pooled, all stocks)", fontsize=13, pad=12)
plt.tight_layout()
heatmap_path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
plt.savefig(heatmap_path, dpi=150)
plt.close()
print(f"Heatmap saved → {heatmap_path}\n")

pairs = []
n = len(PRICE_FEATURES)
for i in range(n):
    for j in range(i + 1, n):
        val = corr.iloc[i, j]
        if abs(val) > 0.85:
            pairs.append({
                "feature_1": PRICE_FEATURES[i],
                "feature_2": PRICE_FEATURES[j],
                "correlation": round(val, 4),
            })

pairs_df = pd.DataFrame(pairs, columns=["feature_1", "feature_2", "correlation"])
if not pairs_df.empty:
    pairs_df = pairs_df.sort_values("correlation", key=abs, ascending=False)

if pairs_df.empty:
    print("No pairs exceed |r| > 0.85\n")
else:
    print(f"Flagged pairs (|r| > 0.85) — {len(pairs_df)} found:")
    print(pairs_df.to_string(index=False))
    print()

pairs_path = os.path.join(OUTPUT_DIR, "correlation_flagged_pairs.csv")
pairs_df.to_csv(pairs_path, index=False)
print(f"Flagged pairs saved → {pairs_path}\n")

# ── Stage 2 — VIF ─────────────────────────────────────────────────────────────
print("=" * 60)
print("STAGE 2 — VARIANCE INFLATION FACTOR")
print("=" * 60)

X = add_constant(pooled[PRICE_FEATURES].astype(float))
vif_scores = pd.DataFrame({
    "feature": PRICE_FEATURES,
    "VIF": [variance_inflation_factor(X.values, i + 1) for i in range(len(PRICE_FEATURES))],
}).sort_values("VIF", ascending=False).reset_index(drop=True)

vif_scores["flagged"] = vif_scores["VIF"] > 10

print(vif_scores.to_string(index=False))
print()

flagged_vif = vif_scores[vif_scores["flagged"]]
if not flagged_vif.empty:
    print(f"*** {len(flagged_vif)} feature(s) with VIF > 10 (multicollinearity concern): ***")
    for _, row in flagged_vif.iterrows():
        print(f"  {row.feature:<25} VIF = {row.VIF:.2f}")
else:
    print("No features exceed VIF > 10")

vif_path = os.path.join(OUTPUT_DIR, "vif_scores.csv")
vif_scores.to_csv(vif_path, index=False)
print(f"\nVIF table saved → {vif_path}")
