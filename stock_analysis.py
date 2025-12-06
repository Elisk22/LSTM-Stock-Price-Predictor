import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------- CONFIG ----------
WINDOW_N = 10             # n for ROC and Volatility (you can change this)
TRAIN_RATIOS = [60, 70, 80, 90]   # r values for r/(100-r) split
DATA_FOLDER = r"/Users/kendalelison/Desktop/group3_programs/datasets"  # <-- change to your folder

files = {
    "RELIANCE.NS": "RELIANCE.NS_2014_2024_daily.csv",
    "AAPL":        "AAPL_2014_2024_daily.csv",
    "GOOG":        "GOOG_2014_2024_daily.csv",
    "IBM":         "IBM_2014_2024_daily.csv",
}
# -----------------------------


def load_and_preprocess(path, window_n=WINDOW_N):
    """
    Load a CSV with columns like:
      ['Price', 'Close', 'High', 'Low', 'Open', 'Volume']

    Compute:
      - ROC_t  (rate of change of closing price)
      - Vol_t  (rolling volatility of closing price over n days)

    Features: Open, High, Low, ROC, Volatility
    Target:   Close
    """
    df = pd.read_csv(path)

    # If there's a Date column, use it; if not, keep row order
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date")
        df = df.set_index("Date")

    # Make sure expected columns exist
    for col in ["Open", "High", "Low", "Close"]:
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' not found in {path}")

    # Keep only the needed columns
    df = df[["Open", "High", "Low", "Close"]].copy()

    # --- Convert to numeric (in case they are strings) ---
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where any of these are NaN
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    # ----- Technical indicators on the closing price -----
    price = df["Close"]

    # ROC_t = (P_t - P_{t-n}) / P_{t-n} * 100
    df["ROC"] = (price - price.shift(window_n)) / price.shift(window_n) * 100

    # Volatility: rolling std dev over window_n
    df["Volatility"] = price.rolling(window_n).std()

    # Drop the first 'window_n' (and any other) NaN rows
    df = df.dropna()

    # Features and target
    feature_cols = ["Open", "High", "Low", "ROC", "Volatility"]
    X = df[feature_cols].values
    y = df["Close"].values  # predict closing price

    return df, X, y, feature_cols


def scale_features(X_train, X_test):
    """
    MinMax scale features to [0,1] using training data only.
    """
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def train_and_evaluate(X, y, train_ratio):
    """
    Split into train/test according to train_ratio (e.g. 80 => 80/20),
    scale features, fit Linear Regression, and return metrics.
    """
    n = len(X)
    split_idx = int(n * train_ratio / 100.0)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Scale ONLY the features (not the target)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Simple regression model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    return mae, rmse, r2, model, scaler


def main():
    for ticker, filename in files.items():
        path = os.path.join(DATA_FOLDER, filename)
        if not os.path.exists(path):
            print(f"[WARNING] File not found for {ticker}: {path}")
            continue

        print("\n" + "=" * 70)
        print(f"Ticker: {ticker}")
        print("=" * 70)

        df, X, y, feature_cols = load_and_preprocess(path)

        print(f"Total usable rows after indicators: {len(df)}")
        print(f"Feature columns: {feature_cols}")

        for r in TRAIN_RATIOS:
            mae, rmse, r2, model, scaler = train_and_evaluate(X, y, r)
            print(f"\nTrain/Test split: {r}/{100 - r}")
            print(f"MAE  (mean abs error): {mae:.4f}")
            print(f"RMSE (root MSE):       {rmse:.4f}")
            print(f"R^2  (coefficient):    {r2:.4f}")

        print()  # blank line between tickers


if __name__ == "__main__":
    main()
