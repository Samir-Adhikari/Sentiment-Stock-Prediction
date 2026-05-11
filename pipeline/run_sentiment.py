import warnings
warnings.simplefilter("ignore", FutureWarning)

import os, logging
import numpy as np
import pandas as pd
import torch
from transformers import pipeline

STOCKS = [
    "EOG", "SHEL", "BP", "CVX", "XOM",
    "BMY", "LLY", "JNJ", "REGN", "PFE",
    "META", "TSLA", "NVDA", "MSFT", "AAPL",
]

HEADLINES_DIR = "Sentiment_Analysis/stock_headlines"
SENTIMENT_DIR = "Sentiment_Analysis/stock_sentiment"
BATCH_SIZE    = 128
LAGS          = [1, 2, 3, 5]

os.makedirs(SENTIMENT_DIR, exist_ok=True)

logger = logging.getLogger("sentiment")
logger.setLevel(logging.INFO)
logger.propagate = False
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
fh = logging.FileHandler("sentiment.log")
fh.setFormatter(fmt)
logger.addHandler(fh)
sh = logging.StreamHandler()
sh.setFormatter(fmt)
logger.addHandler(sh)

if torch.cuda.is_available():
    device = 0
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = -1
logger.info(f"Using device: {device}")

pipe = pipeline(
    "text-classification",
    model="mrm8488/deberta-v3-ft-financial-news-sentiment-analysis",
    device=device,
    truncation=True,
    max_length=512,
    top_k=None,
)

spy = pd.read_pickle("Database/market_data/SPY_market_data.pkl")
trading_days = spy.index.normalize().unique().sort_values()

for stock in STOCKS:
    out_path = os.path.join(SENTIMENT_DIR, f"{stock}_Aggregated_Sentiment.pkl")
    if os.path.exists(out_path):
        logger.info(f"{stock} | Already done, skipping.")
        continue

    logger.info(f"{stock} | Loading headlines...")
    df = pd.read_pickle(os.path.join(HEADLINES_DIR, f"{stock}_Headlines.pkl"))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    texts = df["headline"].fillna("").astype(str).tolist()

    logger.info(f"{stock} | Scoring {len(texts)} headlines...")
    results = pipe(texts, batch_size=BATCH_SIZE)

    def get_score(result, label):
        return next(r["score"] for r in result if r["label"] == label)

    df["positive"] = [get_score(r, "positive") for r in results]
    df["negative"] = [get_score(r, "negative") for r in results]
    df["neutral"]  = [get_score(r, "neutral")  for r in results]

    trading_day_index = pd.DatetimeIndex(trading_days)
    df["date"] = trading_day_index[trading_day_index.searchsorted(df["timestamp"].dt.normalize(), side="left").clip(0, len(trading_day_index) - 1)]
    daily = df.groupby("date").agg(
        mean_positive  = ("positive", "mean"),
        mean_negative  = ("negative", "mean"),
        mean_neutral   = ("neutral",  "mean"),
        headline_count = ("headline", "count"),
    )
    daily["net_sentiment"] = daily["mean_positive"] - daily["mean_negative"]

    daily = daily.reindex(trading_days)
    filled = daily["headline_count"].isna()
    daily = daily.ffill()
    daily.loc[filled, "headline_count"] = 0
    daily["headline_count"] = daily["headline_count"].astype(int)

    sentiment_cols = ["mean_positive", "mean_negative", "mean_neutral", "net_sentiment", "headline_count"]
    for lag in LAGS:
        for col in sentiment_cols:
            daily[f"{col}_L{lag}"] = daily[col].shift(lag)

    daily = daily.dropna()

    daily.to_pickle(out_path)
    logger.info(f"{stock} | Done. {len(daily)} trading days saved to {out_path}")

logger.info("All stocks complete.")
