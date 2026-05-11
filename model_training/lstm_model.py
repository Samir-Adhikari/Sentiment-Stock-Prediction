import os
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error

MERGED_DIR  = "Database/merged_data"
MODEL_DIR   = "models/lstm"
PRED_DIR    = "predictions/lstm"
RESULTS_DIR = "results"
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.20
LOOKBACKS   = [3, 5, 10, 20]
PRIMARY_LB  = 5
HIDDEN_SIZE = 64
DROPOUT     = 0.2
LR          = 0.001
BATCH_SIZE  = 32
MAX_EPOCHS  = 100
PATIENCE    = 10
SEED        = 42

for d in (MODEL_DIR, PRED_DIR):
    os.makedirs(d, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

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


class LSTMModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=HIDDEN_SIZE,
            num_layers=1, batch_first=True
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(self.dropout(h_n[-1])).squeeze(-1)


def make_sequences(X, y, lookback):
    xs, ys, indices = [], [], []
    for i in range(lookback, len(X)):
        xs.append(X[i - lookback:i])
        ys.append(y[i])
        indices.append(i)
    return np.array(xs), np.array(ys), indices


def oos_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def directional_accuracy(y_true, y_pred):
    return np.mean((y_pred > 0) == (y_true > 0))


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

summary_rows = []

for ticker, sector in SECTORS.items():
    df = pd.read_pickle(os.path.join(MERGED_DIR, f"{ticker}_merged.pkl"))
    df = df.dropna().sort_index()

    split = int(len(df) * TRAIN_RATIO)
    train_full = df.iloc[:split]
    test       = df.iloc[split:]

    val_split  = int(len(train_full) * (1 - VAL_RATIO))
    train      = train_full.iloc[:val_split]
    val        = train_full.iloc[val_split:]

    for config, features in CONFIGS.items():
        # — Normalise using train mean/std —
        X_train_raw = train[features].astype(float).values
        X_val_raw   = val[features].astype(float).values
        X_test_raw  = test[features].astype(float).values

        mean = X_train_raw.mean(axis=0)
        std  = X_train_raw.std(axis=0) + 1e-8

        X_train_sc = (X_train_raw - mean) / std
        X_val_sc   = (X_val_raw   - mean) / std
        X_test_sc  = (X_test_raw  - mean) / std

        y_train = train["Return_Next"].astype(float).values
        y_val   = val["Return_Next"].astype(float).values
        y_test  = test["Return_Next"].values

        scaler = {"mean": mean, "std": std}

        for lookback in LOOKBACKS:
            print(f"{ticker} [{config}] lb={lookback} | training...")

            X_tr, y_tr, _         = make_sequences(X_train_sc, y_train, lookback)
            X_vl, y_vl, _         = make_sequences(X_val_sc,   y_val,   lookback)
            X_te, y_te, te_idx    = make_sequences(X_test_sc,  y_test,  lookback)

            # Dates aligned to last day of each test sequence
            test_dates = test.index[te_idx]

            tr_ds = TensorDataset(
                torch.tensor(X_tr, dtype=torch.float32),
                torch.tensor(y_tr, dtype=torch.float32),
            )
            vl_ds = TensorDataset(
                torch.tensor(X_vl, dtype=torch.float32),
                torch.tensor(y_vl, dtype=torch.float32),
            )

            tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=False)
            vl_loader = DataLoader(vl_ds, batch_size=BATCH_SIZE, shuffle=False)

            model     = LSTMModel(n_features=len(features)).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            criterion = nn.MSELoss()

            best_val_loss  = float("inf")
            best_state     = None
            patience_count = 0
            n_epochs_trained = 0

            for epoch in range(1, MAX_EPOCHS + 1):
                model.train()
                for xb, yb in tr_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    criterion(model(xb), yb).backward()
                    optimizer.step()

                model.eval()
                val_losses = []
                with torch.no_grad():
                    for xb, yb in vl_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        val_losses.append(criterion(model(xb), yb).item())
                val_loss = np.mean(val_losses)
                n_epochs_trained = epoch

                if val_loss < best_val_loss:
                    best_val_loss  = val_loss
                    best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= PATIENCE:
                        break

            model.load_state_dict(best_state)
            model.eval()

            # — Predictions —
            X_te_t = torch.tensor(X_te, dtype=torch.float32).to(device)
            with torch.no_grad():
                y_pred = model(X_te_t).cpu().numpy()

            pd.DataFrame({
                "Date": test_dates, "y_true": y_te, "y_pred": y_pred
            }).to_csv(
                os.path.join(PRED_DIR, f"{ticker}_{config}_lb{lookback}.csv"), index=False
            )

            # — Save model + scaler —
            joblib.dump(
                {"model_state": best_state, "scaler": scaler,
                 "n_features": len(features), "lookback": lookback},
                os.path.join(MODEL_DIR, f"{ticker}_{config}_lb{lookback}.pkl"),
            )

            r = rmse(y_te, y_pred)
            r2 = oos_r2(y_te, y_pred)
            da = directional_accuracy(y_te, y_pred)

            summary_rows.append({
                "ticker":               ticker,
                "sector":               sector,
                "config":               config,
                "lookback":             lookback,
                "rmse":                 r,
                "oos_r2":               r2,
                "directional_accuracy": da,
                "n_epochs_trained":     n_epochs_trained,
                "best_val_loss":        best_val_loss,
            })

            print(f"  → epochs={n_epochs_trained} val_loss={best_val_loss:.6f} "
                  f"rmse={r:.5f} r2={r2:.4f} dir_acc={da:.3f}")

summary_path = os.path.join(RESULTS_DIR, "lstm_summary.csv")
pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
print(f"\nSummary saved → {summary_path}")
