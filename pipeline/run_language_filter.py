import pandas as pd
from langdetect import detect
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import logging, os, glob

HEADLINES_DIR = "Sentiment_Analysis/stock_headlines"
WORKERS       = min(cpu_count(), 16)

logger = logging.getLogger("lang_filter")
logger.setLevel(logging.INFO)
logger.propagate = False
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
logger.addHandler(logging.FileHandler("lang_filter.log"))
logger.addHandler(logging.StreamHandler())

def is_english(text):
    try:
        return detect(text) == "en"
    except:
        return False

logger.info(f"Using {WORKERS} workers")

for f in sorted(glob.glob(os.path.join(HEADLINES_DIR, "*.pkl"))):
    stock = os.path.basename(f).replace("_Headlines.pkl", "")
    df = pd.read_pickle(f)
    before = len(df)
    logger.info(f"{stock} | Filtering {before:,} headlines...")
    texts = df["headline"].fillna("").astype(str).tolist()
    with Pool(WORKERS) as pool:
        mask = list(tqdm(pool.imap(is_english, texts, chunksize=500), total=len(texts), desc=stock))
    df = df[mask].reset_index(drop=True)
    df.to_pickle(f)
    logger.info(f"{stock} | Done: {before:,} -> {len(df):,} rows ({before - len(df):,} removed)")

logger.info("All stocks complete.")
