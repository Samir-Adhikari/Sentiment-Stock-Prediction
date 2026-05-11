"""
Fetch missing date ranges per stock and merge with any existing 2024-2025 data.
Saves completed files to Sentiment_Analysis/stock_headlines/.
"""
import warnings
warnings.simplefilter("ignore", FutureWarning)

import lseg.data as ld
from datetime import timedelta, datetime
import pandas as pd
import logging, sys, time, random, os

# Per-stock fetch ranges (can be multiple ranges per stock)
PATCHES = {
    # 2024 clean, 2025 missing — need 2020-2023 + full 2025
    "NVDA": [(datetime(2022, 4, 20), datetime(2023, 12, 31)),
             (datetime(2025, 1, 1), datetime(2025, 12, 31))],
    "TSLA": [(datetime(2020, 1, 1), datetime(2023, 12, 31)),
             (datetime(2025, 1, 1), datetime(2025, 12, 31))],
}

# Existing 2024-2025 files in main directory to merge with
EXISTING = {
    "NVDA": "Sentiment_Analysis/stock_headlines/NVDA_Headlines.pkl",
    "TSLA": "TSLA_headlines.pkl",
}

HEADLINES_DIR   = "Sentiment_Analysis/stock_headlines"
MAIN_DIR        = "."
CHUNK_DAYS      = 30
COUNT           = 20000
MAX_RETRIES     = 5
RETRY_BASE_429  = 15
RETRY_BASE_5XX  = 5
RETRY_JITTER    = 3
THROTTLE        = 2.0
_TRANSIENT      = ("500", "502", "503", "504", "timeout", "timed out", "connection")

os.makedirs(HEADLINES_DIR, exist_ok=True)

logger = logging.getLogger("patch")
logger.setLevel(logging.INFO)
logger.propagate = False
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
fh = logging.FileHandler("patch.log")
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
                logger.warning(f"{stock} | {'429' if is_429 else 'Transient'} attempt {attempt+1}/{MAX_RETRIES}. Waiting {wait:.1f}s...")
                time.sleep(wait)
            else:
                raise
    logger.error(f"{stock} | Exhausted retries for {start_str} -> {end_str}")
    return None, True

def fetch_all(stock, start_dt, end_dt):
    df, exhausted = fetch_chunk(stock, start_dt, end_dt)
    if exhausted or df is None:
        return pd.DataFrame(), True
    if len(df) == COUNT:
        logger.warning(f"{stock} | Hit COUNT limit, halving...")
        mid        = start_dt + (end_dt - start_dt) / 2
        left, ex1  = fetch_all(stock, start_dt, mid)
        if ex1:
            return left, True
        right, ex2 = fetch_all(stock, mid + timedelta(days=1), end_dt)
        return pd.concat([left, right], ignore_index=True), ex2
    return df, False

def save_partial(stock, df_new):
    if df_new.empty:
        logger.error(f"{stock} | No data to save")
        return
    if "versionCreated" in df_new.columns:
        df_new = df_new.rename(columns={"versionCreated": "timestamp"})
    df_new["timestamp"] = pd.to_datetime(df_new["timestamp"], errors="coerce").dt.floor("s")
    existing_fname = EXISTING.get(stock)
    if existing_fname:
        existing_path = os.path.join(MAIN_DIR, existing_fname)
        if os.path.exists(existing_path):
            df_existing = pd.read_pickle(existing_path)
            df_existing["timestamp"] = pd.to_datetime(df_existing["timestamp"], errors="coerce").dt.floor("s")
            df_new = pd.concat([df_existing, df_new], ignore_index=True)
            logger.info(f"{stock} | Merged with existing file ({len(df_existing)} rows)")
    df_new = df_new.drop_duplicates(subset=["timestamp", "headline"]).sort_values("timestamp").reset_index(drop=True)
    out_path = os.path.join(HEADLINES_DIR, f"{stock}_Headlines.pkl")
    df_new.to_pickle(out_path)
    logger.info(f"{stock} | Saved {len(df_new)} headlines (partial) to {out_path}")

for stock, ranges in PATCHES.items():
    ensure_session()
    logger.info(f"Starting {stock}...")
    df_new = pd.DataFrame()
    rate_limited = False

    for (range_start, range_end) in ranges:
        if rate_limited:
            break
        logger.info(f"{stock} | Fetching {range_start:%Y-%m-%d} -> {range_end:%Y-%m-%d}")
        current_start = range_start
        while current_start <= range_end:
            current_end = min(current_start + timedelta(days=CHUNK_DAYS - 1), range_end)
            logger.info(f"{stock} | {current_start:%Y-%m-%d} -> {current_end:%Y-%m-%d}")
            df_slice, exhausted = fetch_all(stock, current_start, current_end)
            logger.info(f"{stock} | Retrieved {len(df_slice)} headlines")
            if not df_slice.empty:
                df_new = pd.concat([df_new, df_slice], ignore_index=True)
            if exhausted:
                logger.error(f"{stock} | Rate limited — saving partial data and stopping.")
                save_partial(stock, df_new)
                rate_limited = True
                break
            time.sleep(THROTTLE)
            current_start = current_end + timedelta(days=1)

    if rate_limited:
        logger.error("Rate limit hit — stopping script.")
        break

    save_partial(stock, df_new)
    logger.info(f"Cooling down 120s before next stock...")
    time.sleep(120)
