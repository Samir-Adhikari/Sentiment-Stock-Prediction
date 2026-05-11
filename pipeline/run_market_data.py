import warnings
warnings.simplefilter("ignore", FutureWarning)

import lseg.data as ld
import pandas as pd
import os, logging, sys, time, random

START_DATE = "2020-01-01"
END_DATE   = "2025-12-31"

ALL_RICS = {
    "AAPL": "AAPL.O", "MSFT": "MSFT.O", "NVDA": "NVDA.O",
    "TSLA": "TSLA.O", "META": "META.O", "REGN": "REGN.O",
    "PFE":  "PFE.N",  "JNJ":  "JNJ.N",  "LLY":  "LLY.N",
    "BMY":  "BMY.N",  "XOM":  "XOM.N",  "CVX":  "CVX.N",
    "BP":   "BP.N",   "SHEL": "SHEL.N", "EOG":  "EOG.N",
}

HEADLINES_DIR = "Sentiment_Analysis/stock_headlines"
MARKET_DIR    = "Database/market_data"
STOCK_RICS = {s: r for s, r in ALL_RICS.items() if s in {"REGN", "SHEL", "XOM", "EOG", "META", "NVDA", "TSLA"} and not os.path.exists(os.path.join(MARKET_DIR, f"{s}_market_data.pkl"))}
MAX_RETRIES  = 5
RETRY_BASE   = 10
RETRY_JITTER = 3
_TRANSIENT   = ("429", "500", "502", "503", "504", "timeout", "timed out", "connection")

os.makedirs(MARKET_DIR, exist_ok=True)

logger = logging.getLogger("market_data")
logger.setLevel(logging.INFO)
logger.propagate = False
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
fh = logging.FileHandler("market_data.log")
fh.setFormatter(fmt)
logger.addHandler(fh)

ld.open_session()

def ensure_session():
    try:
        ld.get_history(universe="SPY", fields=["TRDPRC_1"], interval="1D", start="2024-01-02", end="2024-01-02")
    except Exception:
        logger.warning("Session expired — reconnecting...")
        try:
            ld.close_session()
        except Exception:
            pass
        ld.open_session()
        logger.info("Session reconnected.")

def fetch_history(ric, label):
    for attempt in range(MAX_RETRIES):
        try:
            return ld.get_history(
                universe=ric,
                fields=["OPEN_PRC", "HIGH_1", "LOW_1", "TRDPRC_1", "ACVOL_UNS"],
                interval="1D",
                start=START_DATE,
                end=END_DATE
            )
        except Exception as e:
            err = str(e).lower()
            if any(t in err for t in _TRANSIENT):
                wait = RETRY_BASE * (2 ** attempt) + random.uniform(0, RETRY_JITTER)
                logger.warning(f"{label} | Error (attempt {attempt+1}/{MAX_RETRIES}). Retrying in {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"{label} | Exhausted {MAX_RETRIES} retries")

# SPY benchmark
spy_path = os.path.join(MARKET_DIR, "SPY_market_data.pkl")
try:
    if os.path.exists(spy_path):
        logger.info("SPY already exists, skipping.")
    else:
        logger.info("Fetching SPY benchmark...")
        df_spy = ld.get_history(universe="SPY", fields=["TRDPRC_1"], interval="1D", start=START_DATE, end=END_DATE)
        df_spy.index = pd.to_datetime(df_spy.index)
        df_spy = df_spy.rename(columns={"TRDPRC_1": "Close"})
        df_spy.to_pickle(spy_path)
        logger.info(f"SPY saved: {len(df_spy)} trading days")
except Exception as e:
    logger.exception(f"SPY | FAILED: {e}")
    raise SystemExit("Cannot continue without SPY benchmark.")

# Stock OHLCV
for stock, ric in STOCK_RICS.items():
    ensure_session()
    try:
        logger.info(f"Fetching {stock} ({ric})...")
        df = fetch_history(ric, stock)
        df.index = pd.to_datetime(df.index)
        df = df.rename(columns={
            "OPEN_PRC": "Open", "HIGH_1": "High",
            "LOW_1": "Low", "TRDPRC_1": "Close", "ACVOL_UNS": "Volume"
        })
        df = df.sort_index()
        df.to_pickle(os.path.join(MARKET_DIR, f"{stock}_market_data.pkl"))
        logger.info(f"{stock} | {len(df)} trading days saved")
    except Exception as e:
        logger.exception(f"{stock} | FAILED: {e}")
