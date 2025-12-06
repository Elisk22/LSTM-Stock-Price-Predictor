import numpy as np
import pandas as pd
import os
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.layers import Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
TICKERS = ["RELIANCE.NS", "AAPL", "GOOG", "IBM"]
SEQ_LEN = 60          # length of input sequence (days)
ROC_WINDOW = 10       # n for ROC and volatility (you can change this)
TRAIN_RATIOS = [60, 70, 80, 90]  # r for r/(100-r)
EPOCHS = 15           # reduce if training is slow
BATCH_SIZE = 64
OUTPUT_DIR = "group3_outputs"
# ----------------------------------------


def ensure_output_dir():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


# 1. Download and basic clean
def load_stock(ticker, start="2014-01-01", end="2024-12-31"):
    df = yf.download(ticker, start=start, end=end)
    # Keep only what we need
    df = df[['Open', 'High', 'Low', 'Close']]
    df.dropna(inplace=True)
    return df


# 2. Add ROC and Volatility on raw Close, then scale
def add_indicators_and_scale(df, roc_window=ROC_WINDOW):
    # Calculate ROC on raw Close
    price = df["Close"]
    df["ROC"] = (price - price.shift(roc_window)) / price.shift(roc_window) * 100.0

    # Volatility: rolling std over roc_window
    df["Volatility"] = price.rolling(roc_window).std()

    # Drop rows with NaNs from indicators
    df = df.dropna().copy()

    # Features: Open, High, Low, ROC, Volatility
    feature_cols = ["Open", "High", "Low", "ROC", "Volatility"]

    # Scale all features and target (Close) jointly
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[feature_cols + ["Close"]])

    # Split back into X (features) and y (Close)
    X_all = scaled[:, :-1]  # all but last col
    y_all = scaled[:, -1]   # last col = Close

    return df, X_all, y_all, feature_cols, scaler


# 3. Build LSTM sequences from scaled features
def build_sequences(X_all, y_all, seq_len=SEQ_LEN):
    X_seq = []
    y_seq = []

    for i in range(seq_len, len(X_all)):
        X_seq.append(X_all[i-seq_len:i, :])  # seq_len rows, all feature cols
        y_seq.append(y_all[i])               # predict next Close

    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    return X_seq, y_seq


# 4. Build LSTM model (3 LSTM layers + 1 dense as in paper)
def build_lstm_model(input_timesteps, input_features, units=40, l2_reg=1e-4, dropout_rate=0.2):
    model = Sequential()
    model.add(LSTM(units, return_sequences=True,
                   input_shape=(input_timesteps, input_features),
                   kernel_regularizer=l2(l2_reg)))
    model.add(Dropout(dropout_rate))

    model.add(LSTM(units, return_sequences=True, kernel_regularizer=l2(l2_reg)))
    model.add(Dropout(dropout_rate))

    model.add(LSTM(units, kernel_regularizer=l2(l2_reg)))
    model.add(Dropout(dropout_rate))

    model.add(Dense(25, kernel_regularizer=l2(l2_reg)))
    model.add(Dense(1))

    model.compile(optimizer=Adam(), loss="mse")
    return model



# 5. Train & evaluate for a given train_ratio
def train_for_split(ticker, df, X_seq, y_seq, dates, scaler, train_ratio):
    ensure_output_dir()

    n = len(X_seq)
    split_idx = int(n * train_ratio / 100.0)

    X_train_full, X_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train_full, y_test = y_seq[:split_idx], y_seq[split_idx:]
    dates_train_full, dates_test = dates[:split_idx], dates[split_idx:]

    if len(X_test) == 0:
        print(f"[{ticker} r={train_ratio}] Not enough data for this split, skipping.")
        return None

    # carve out a small validation set from training (time-series style: last chunk of train)
    VAL_RATIO = 0.1  # 10% of training used as validation
    val_count = max(1, int(len(X_train_full) * VAL_RATIO))
    X_train, X_val = X_train_full[:-val_count], X_train_full[-val_count:]
    y_train, y_val = y_train_full[:-val_count], y_train_full[-val_count:]
    dates_train, dates_val = dates_train_full[:-val_count], dates_train_full[-val_count:]

    print(f"\n--- {ticker} | Train/Test = {train_ratio}/{100 - train_ratio} ---")
    print(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}, Test samples: {len(X_test)}")

    # Build model with regularization and dropout
    model = build_lstm_model(X_seq.shape[1], X_seq.shape[2],
                             units=40, l2_reg=1e-4, dropout_rate=0.2)

    # Callbacks
    PATIENCE = 6
    best_model_path = os.path.join(OUTPUT_DIR, f"{ticker}_r{train_ratio}_best.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True, verbose=1),
        ModelCheckpoint(best_model_path, monitor="val_loss", save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6)
    ]

    # Fit: important -> shuffle=False for time series
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
        shuffle=False
    )

    # Use the best weights (EarlyStopping.restore_best_weights already set them)
    # Predict on test
    y_pred_scaled = model.predict(X_test).flatten()

    # Inverse transform: rebuild dummy arrays to reuse scaler
    zeros_features = np.zeros((len(y_test), len(df.columns) - 1))  # adapt to features count
    # original script used 5 features; to be robust calculate:
    feature_count = X_seq.shape[2]
    zeros_features = np.zeros((len(y_test), feature_count))
    y_test_full = np.hstack([zeros_features, y_test.reshape(-1, 1)])
    y_pred_full = np.hstack([zeros_features, y_pred_scaled.reshape(-1, 1)])

    y_test_actual = scaler.inverse_transform(y_test_full)[:, -1]
    y_pred_actual = scaler.inverse_transform(y_pred_full)[:, -1]

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    r2 = r2_score(y_test_actual, y_pred_actual)

    print(f"RMSE: {rmse:.3f} | MAE: {mae:.3f} | Accuracy (R²): {r2:.4f}")

    # Save predictions CSV
    results_df = pd.DataFrame({
        "Date": dates_test,
        "Actual_Close": y_test_actual,
        "Predicted_Close": y_pred_actual
    })
    csv_name = f"{ticker.replace('.', '_')}_r{train_ratio}_predictions.csv"
    csv_path = os.path.join(OUTPUT_DIR, csv_name)
    results_df.to_csv(csv_path, index=False)
    print(f"Saved predictions to {csv_path}")

    # Plot (unified x-axis using the full aligned dates)
    plt.figure(figsize=(10, 5))
    # plot full Close (light) so all plots share same x-range visually
    full_dates = dates  # seq_dates or aligned_dates from main
    # find a slice of the df Close to match the full_dates length; user script uses `dates` param already aligned
    try:
        plt.plot(full_dates, df['Close'].loc[full_dates], label="Full Close", alpha=0.25)
    except Exception:
        # fallback: plot test region only if full mapping not possible
        pass

    plt.plot(dates_test, y_test_actual, label="Actual Close (test)")
    plt.plot(dates_test, y_pred_actual, label="Predicted Close (test)")
    plt.title(f"{ticker} - Split {train_ratio}/{100 - train_ratio}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.xlim([full_dates[0], full_dates[-1]])
    plt.tight_layout()

    plot_name = f"{ticker.replace('.', '_')}_r{train_ratio}_plot.png"
    plot_path = os.path.join(OUTPUT_DIR, plot_name)
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved plot to {plot_path}")

    return {
        "Ticker": ticker,
        "TrainRatio": train_ratio,
        "TestRatio": 100 - train_ratio,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }



def main():
    ensure_output_dir()
    all_metrics = []

    for ticker in TICKERS:
        print(f"\n===========================")
        print(f"Processing {ticker}")
        print(f"===========================")

        # Load raw data
        df = load_stock(ticker)

        # Keep a Date index for plotting / CSV
        df = df.sort_index()
        dates = df.index.to_numpy()

        # Add indicators + scale
        df_ind, X_all, y_all, feature_cols, scaler = add_indicators_and_scale(df)

        # Because we dropped some rows, update dates to match df_ind
        aligned_dates = df_ind.index.to_numpy()

        # Build sequences
        X_seq, y_seq = build_sequences(X_all, y_all, seq_len=SEQ_LEN)

        # Align dates with sequences (each target is at the end of seq)
        seq_dates = aligned_dates[SEQ_LEN:]

        for r in TRAIN_RATIOS:
            metrics = train_for_split(ticker, df_ind, X_seq, y_seq, seq_dates, scaler, r)
            if metrics is not None:
                all_metrics.append(metrics)

    # Save summary metrics table
    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        summary_path = os.path.join(OUTPUT_DIR, "metrics_summary.csv")
        metrics_df.to_csv(summary_path, index=False)
        print(f"\nSaved overall metrics summary to {summary_path}")
    else:
        print("No metrics to save.")


if __name__ == "__main__":
    main()


