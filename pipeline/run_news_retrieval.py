import warnings
warnings.simplefilter("ignore", FutureWarning)

import lseg.data as ld
from datetime import timedelta, datetime
import pandas as pd
import logging, sys, time, random, os

START_DATE = datetime(2020, 1, 1)
END_DATE   = datetime(2025, 12, 31)

STOCKS = [
    # Low volume: energy + pharma first
    "EOG", "BP", "SHEL", "CVX", "XOM",
    "BMY", "JNJ", "PFE", "LLY", "REGN",
    # Higher volume: tech last
    "META", "TSLA", "NVDA",
    # Already done — skipped automatically
    "AAPL", "MSFT",
]

HEADLINES_DIR    = "Sentiment_Analysis/stock_headlines"
CHUNK_DAYS       = 30
COUNT            = 20000
MAX_RETRIES      = 5
RETRY_BASE_429   = 15
RETRY_BASE_5XX   = 5
RETRY_JITTER     = 3
THROTTLE_NORMAL  = 2.0
_TRANSIENT       = ("500", "502", "503", "504", "timeout", "timed out", "connection")

os.makedirs(HEADLINES_DIR, exist_ok=True)

logger = logging.getLogger("headlines_pull")
logger.setLevel(logging.INFO)
logger.propagate = False
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
fh = logging.FileHandler("news_retrieval.log")
fh.setFormatter(fmt)
logger.addHandler(fh)

ld.open_session()

def ensure_session():
    try:
        ld.news.get_headlines(query="AAPL", start="2024-01-01T00:00:00", end="2024-01-01T01:00:00", count=1)
    except Exception:
        logger.warning("Session expired — reconnecting...")
        try:
            ld.close_session()
        except Exception:
            pass
        ld.open_session()
        logger.info("Session reconnected.")

def fetch_chunk(stock, start_dt, end_dt):
    start_str = start_dt.strftime("%Y-%m-%dT00:00:00")
    end_str   = end_dt.strftime("%Y-%m-%dT23:59:59")
    for attempt in range(MAX_RETRIES):
        try:
            df = ld.news.get_headlines(query=stock, start=start_str, end=end_str, count=COUNT).reset_index()
            return df, False
        except Exception as e:
            err = str(e).lower()
            is_429       = "429" in err
            is_transient = any(t in err for t in _TRANSIENT)
            if is_429 or is_transient:
                base = RETRY_BASE_429 if is_429 else RETRY_BASE_5XX
                wait = base * (2 ** attempt) + random.uniform(0, RETRY_JITTER)
                label = "Rate limited (429)" if is_429 else "Transient error"
                logger.warning(f"{stock} | {label} — attempt {attempt+1}/{MAX_RETRIES}. Retrying in {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise
    logger.error(f"{stock} | Exhausted retries for {start_str} -> {end_str}")
    return None, True

def fetch_all(stock, start_dt, end_dt):
    df, exhausted = fetch_chunk(stock, start_dt, end_dt)
    if exhausted or df is None:
        return pd.DataFrame()
    if len(df) == COUNT:
        logger.warning(f"{stock} | Hit COUNT limit {start_dt:%Y-%m-%d} -> {end_dt:%Y-%m-%d}, halving...")
        mid   = start_dt + (end_dt - start_dt) / 2
        left  = fetch_all(stock, start_dt, mid)
        right = fetch_all(stock, mid + timedelta(days=1), end_dt)
        return pd.concat([left, right], ignore_index=True)
    return df

for stock in STOCKS:
    out_path = os.path.join(HEADLINES_DIR, f"{stock}_Headlines.pkl")
    if os.path.exists(out_path):
        logger.info(f"Skipping {stock} — file already exists")
        continue
    ensure_session()
    logger.info(f"Fetching {stock}...")
    df_headlines  = pd.DataFrame()
    current_start = START_DATE
    try:
        while current_start <= END_DATE:
            current_end = min(current_start + timedelta(days=CHUNK_DAYS - 1), END_DATE)
            logger.info(f"{stock} | {current_start:%Y-%m-%d} -> {current_end:%Y-%m-%d}")
            df_slice = fetch_all(stock, current_start, current_end)
            logger.info(f"{stock} | Retrieved {len(df_slice)} headlines for {current_start:%Y-%m-%d} -> {current_end:%Y-%m-%d}")
            if not df_slice.empty:
                df_headlines = pd.concat([df_headlines, df_slice], ignore_index=True)
            time.sleep(THROTTLE_NORMAL)
            current_start = current_end + timedelta(days=1)

        if "versionCreated" in df_headlines.columns:
            df_headlines = df_headlines.rename(columns={"versionCreated": "timestamp"})
        if "timestamp" in df_headlines.columns:
            df_headlines["timestamp"] = pd.to_datetime(df_headlines["timestamp"], errors="coerce").dt.floor("s")

        out_path = os.path.join(HEADLINES_DIR, f"{stock}_Headlines.pkl")
        df_headlines.to_pickle(out_path)
        logger.info(f"Finished {stock}: {len(df_headlines)} total headlines")
    except Exception as e:
        logger.exception(f"{stock} | FAILED: {e}")
    logger.info(f"Cooling down for 120s before next stock...")
    time.sleep(120)
