import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import os

# ---------------- CONFIG ----------------
SEQ_LEN = 60         # sequence length (days)
EPOCHS = 20
BATCH_SIZE = 64
OUTPUT_DIR = "outputs"   # all CSVs & plots will go here
# ----------------------------------------


def ensure_output_dir():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)


# -------------------------------------------------------------------
# 1. LOAD DATA
# -------------------------------------------------------------------
def load_stock(ticker):
    df = yf.download(ticker, start="2013-01-01", end="2023-12-01")
    # df index is Date already
    df = df[['Open', 'High', 'Low', 'Close']]
    df.dropna(inplace=True)
    return df


# -------------------------------------------------------------------
# 2. PREPROCESS FOR LSTM (with dates)
# -------------------------------------------------------------------
def prepare_data(df, sequence_length=SEQ_LEN):
    """
    Returns:
      X_train, y_train, dates_train,
      X_val,   y_val,   dates_val,
      scaler
    """
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[['Open', 'High', 'Low', 'Close']])

    X = []
    y = []
    dates = []

    for i in range(sequence_length, len(df)):
        # last 'sequence_length' rows of Open/High/Low
        X.append(scaled[i-sequence_length:i, :3])   # features
        y.append(scaled[i, 3])                      # Close
        dates.append(df.index[i])

    X = np.array(X)
    y = np.array(y)
    dates = np.array(dates)

    split = int(0.7 * len(X))   # 70/30 split

    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    dates_train, dates_val = dates[:split], dates[split:]

    return X_train, y_train, dates_train, X_val, y_val, dates_val, scaler


# -------------------------------------------------------------------
# 3. BUILD MODEL (same architecture as in the article)
# -------------------------------------------------------------------
def build_lstm():
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(SEQ_LEN, 3)),
        LSTM(50, return_sequences=True),
        LSTM(50),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer=Adam(), loss="mse")
    return model


# -------------------------------------------------------------------
# 4. TRAIN, EVALUATE, SAVE CSV + PLOT FOR TRAINING STOCK
# -------------------------------------------------------------------
def train_and_evaluate(ticker):
    print(f"\n=======================")
    print(f"Training on: {ticker}")
    print(f"=======================\n")

    ensure_output_dir()

    df = load_stock(ticker)
    X_train, y_train, dates_train, X_val, y_val, dates_val, scaler = prepare_data(df)

    model = build_lstm()
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

    # predictions on validation set
    preds_scaled = model.predict(X_val)

    # inverse transform: build dummy 4-column array to reuse scaler
    preds_full = np.hstack([np.zeros((len(preds_scaled), 3)), preds_scaled])
    y_val_full = np.hstack([np.zeros((len(y_val), 3)), y_val.reshape(-1, 1)])

    preds = scaler.inverse_transform(preds_full)[:, 3]
    y_val_actual = scaler.inverse_transform(y_val_full)[:, 3]

    # metrics
    rmse = np.sqrt(mean_squared_error(y_val_actual, preds))
    r2 = r2_score(y_val_actual, preds)

    print(f"Validation RMSE: {rmse:.3f}")
    print(f"Validation R²:   {r2:.4f}")

    # ----- SAVE CSV -----
    results_df = pd.DataFrame({
        "Date": dates_val,
        "Actual_Close": y_val_actual,
        "Predicted_Close": preds
    })
    csv_path = os.path.join(OUTPUT_DIR, f"{ticker}_validation_predictions.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved validation predictions to: {csv_path}")

    # ----- PLOT -----
    plt.figure(figsize=(10, 5))
    plt.plot(dates_val, y_val_actual, label="Actual Close")
    plt.plot(dates_val, preds, label="Predicted Close")
    plt.title(f"{ticker} - Validation: Actual vs Predicted Close")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, f"{ticker}_validation_plot.png")
    plt.savefig(plot_path)
    # plt.show()  # uncomment if you want the window to pop up
    plt.close()
    print(f"Saved validation plot to: {plot_path}")

    return model, scaler


# -------------------------------------------------------------------
# 5. PREDICT & EXPORT FOR OTHER STOCKS (HDFC, INFY)
# -------------------------------------------------------------------
def predict_other_stock(model, scaler, ticker, label):
    """
    Use the Reliance-trained LSTM + scaler to predict another stock,
    similar to what the paper does.
    """
    print(f"\nPredicting for other stock: {ticker} ({label})")

    ensure_output_dir()

    df = yf.download(ticker, period="6mo")  # recent 6 months
    df = df[['Open', 'High', 'Low', 'Close']]
    df.dropna(inplace=True)

    if len(df) <= SEQ_LEN:
        print(f"Not enough data for {ticker} to build sequences.")
        return

    scaled = scaler.transform(df[['Open', 'High', 'Low', 'Close']])

    X = []
    dates = []
    actual_closes = []

    for i in range(SEQ_LEN, len(df)):
        X.append(scaled[i-SEQ_LEN:i, :3])  # features
        dates.append(df.index[i])
        actual_closes.append(df['Close'].iloc[i])

    X = np.array(X)
    dates = np.array(dates)
    actual_closes = np.array(actual_closes)

    preds_scaled = model.predict(X)

    preds_full = np.hstack([np.zeros((len(preds_scaled), 3)), preds_scaled])
    preds = scaler.inverse_transform(preds_full)[:, 3]

    # metrics on this unseen stock
    rmse = np.sqrt(mean_squared_error(actual_closes, preds))
    r2 = r2_score(actual_closes, preds)

    print(f"{label} RMSE: {rmse:.3f}")
    print(f"{label} R²:   {r2:.4f}")

    # ----- SAVE CSV -----
    results_df = pd.DataFrame({
        "Date": dates,
        "Actual_Close": actual_closes,
        "Predicted_Close": preds
    })
    csv_path = os.path.join(OUTPUT_DIR, f"{label}_recent_predictions.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved {label} predictions to: {csv_path}")

    # ----- PLOT -----
    plt.figure(figsize=(10, 5))
    plt.plot(dates, actual_closes, label="Actual Close")
    plt.plot(dates, preds, label="Predicted Close")
    plt.title(f"{label} - Recent: Actual vs Predicted Close")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, f"{label}_recent_plot.png")
    plt.savefig(plot_path)
    # plt.show()  # uncomment if you want a pop-up window
    plt.close()
    print(f"Saved {label} plot to: {plot_path}")


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
if __name__ == "__main__":
    # Train on Reliance as in the paper
    model, scaler = train_and_evaluate("RELIANCE.NS")

    # Predict for HDFC & Infosys like the paper
    predict_other_stock(model, scaler, "HDFCBANK.NS", "HDFC")
    predict_other_stock(model, scaler, "INFY.NS", "INFY")

