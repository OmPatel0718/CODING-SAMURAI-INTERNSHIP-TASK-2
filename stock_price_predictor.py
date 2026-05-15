# ============================================================
#  Coding Samurai AI Internship — Project 3
#  AI for Predicting Stock Prices
#  Author : Om Patel
#  C.ID   : CSIP14812
#
#  Skills demonstrated:
#    - Time series analysis
#    - Linear Regression model
#    - Evaluation metrics (MAE, MSE, RMSE, R²)
#    - Data visualization (matplotlib)
#
#  Install dependencies before running:
#    pip install numpy pandas matplotlib scikit-learn yfinance
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# ── Try to fetch live data, fall back to synthetic data ───────
def get_stock_data(ticker="AAPL", period="2y"):
    try:
        import yfinance as yf
        print(f"📡 Fetching live data for {ticker}...")
        df = yf.download(ticker, period=period, progress=False)
        if df.empty:
            raise ValueError("Empty data")
        df = df[["Close"]].copy()
        df.columns = ["Price"]
        print(f"✅ Loaded {len(df)} days of {ticker} data.\n")
        return df, ticker
    except Exception:
        print("⚠️  Could not fetch live data. Using synthetic stock data instead.\n")
        return generate_synthetic_data()

def generate_synthetic_data():
    np.random.seed(42)
    dates = pd.date_range(start="2023-01-01", periods=500, freq="B")
    price = 150.0
    prices = []
    for _ in dates:
        price += np.random.normal(0.05, 2.0)
        price = max(price, 10)
        prices.append(round(price, 2))
    df = pd.DataFrame({"Price": prices}, index=dates)
    return df, "SYNTHETIC"

# ── Feature engineering ───────────────────────────────────────
def create_features(df):
    df = df.copy()
    df["Day"]       = np.arange(len(df))
    df["MA_7"]      = df["Price"].rolling(window=7).mean()
    df["MA_21"]     = df["Price"].rolling(window=21).mean()
    df["Lag_1"]     = df["Price"].shift(1)
    df["Lag_5"]     = df["Price"].shift(5)
    df["Lag_10"]    = df["Price"].shift(10)
    df["Volatility"]= df["Price"].rolling(window=7).std()
    df.dropna(inplace=True)
    return df

# ── Train & evaluate model ────────────────────────────────────
def train_model(df):
    feature_cols = ["Day", "MA_7", "MA_21", "Lag_1", "Lag_5", "Lag_10", "Volatility"]
    X = df[feature_cols].values
    y = df["Price"].values

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)

    return model, scaler, X_test, y_test, y_pred, mae, mse, rmse, r2, len(X_train)

# ── Plot results ──────────────────────────────────────────────
def plot_results(df, y_test, y_pred, ticker, mae, mse, rmse, r2, train_size):
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))
    fig.suptitle(
        f"Stock Price Prediction — {ticker}\nCoding Samurai AI Internship | Om Patel | C.ID: CSIP14812",
        fontsize=13, fontweight="bold", y=0.98
    )

    # ── Plot 1: Full price history + moving averages ──
    ax1 = axes[0]
    ax1.plot(df.index, df["Price"], color="#2196F3", linewidth=1.2, label="Actual Price")
    ax1.plot(df.index, df["MA_7"],  color="#FF9800", linewidth=1,   label="7-day MA", linestyle="--")
    ax1.plot(df.index, df["MA_21"], color="#E91E63", linewidth=1,   label="21-day MA", linestyle="--")
    ax1.set_title("Price History with Moving Averages", fontsize=11)
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.grid(True, alpha=0.3)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)

    # ── Plot 2: Actual vs Predicted ──
    ax2 = axes[1]
    test_dates = df.index[-len(y_test):]
    ax2.plot(test_dates, y_test, color="#2196F3", linewidth=1.5, label="Actual Price")
    ax2.plot(test_dates, y_pred, color="#F44336", linewidth=1.5, label="Predicted Price", linestyle="--")
    ax2.axvline(x=test_dates[0], color="gray", linestyle=":", linewidth=1, label="Train/Test split")
    ax2.set_title("Actual vs Predicted Price (Test Set)", fontsize=11)
    ax2.set_ylabel("Price (USD)")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.grid(True, alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30)

    # ── Plot 3: Evaluation metrics bar chart ──
    ax3 = axes[2]
    metrics = ["MAE", "MSE", "RMSE", "R² Score"]
    values  = [mae, mse, rmse, r2]
    colors  = ["#4CAF50", "#FF9800", "#F44336", "#9C27B0"]
    bars = ax3.bar(metrics, values, color=colors, width=0.5, edgecolor="white")
    ax3.set_title("Model Evaluation Metrics", fontsize=11)
    ax3.set_ylabel("Value")
    for bar, val in zip(bars, values):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.01,
            f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold"
        )
    ax3.grid(True, alpha=0.3, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("stock_prediction_results.png", dpi=150, bbox_inches="tight")
    print("📊 Chart saved as 'stock_prediction_results.png'")
    plt.show()

# ── Main ──────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Stock Price Predictor — Linear Regression Model")
    print("  Coding Samurai AI Internship — Project 3")
    print("  Author: Om Patel  |  C.ID: CSIP14812")
    print("=" * 55 + "\n")

    # Load data
    df_raw, ticker = get_stock_data("AAPL", "2y")

    # Feature engineering
    print("⚙️  Engineering features (moving averages, lag values)...")
    df = create_features(df_raw)
    print(f"✅ Features ready. Total samples: {len(df)}\n")

    # Train model
    print("🤖 Training Linear Regression model...")
    model, scaler, X_test, y_test, y_pred, mae, mse, rmse, r2, train_size = train_model(df)
    print(f"✅ Model trained on {train_size} samples, tested on {len(y_test)} samples.\n")

    # Print evaluation metrics
    print("=" * 40)
    print("  📈 MODEL EVALUATION METRICS")
    print("=" * 40)
    print(f"  MAE  (Mean Absolute Error)  : {mae:.4f}")
    print(f"  MSE  (Mean Squared Error)   : {mse:.4f}")
    print(f"  RMSE (Root Mean Sq. Error)  : {rmse:.4f}")
    print(f"  R²   (R-Squared Score)      : {r2:.4f}")
    print("=" * 40)

    if r2 >= 0.85:
        print(f"\n✅ Excellent model! R² of {r2:.4f} means the model explains")
        print(f"   {r2*100:.1f}% of the variance in stock prices.")
    elif r2 >= 0.6:
        print(f"\n👍 Good model! R² of {r2:.4f} shows decent predictive power.")
    else:
        print(f"\n⚠️  R² of {r2:.4f} — stock prices are inherently hard to predict!")
        print("   A neural network or LSTM model could improve this further.")

    # Sample predictions
    print("\n📋 Sample Predictions (last 5 test points):")
    print(f"  {'Actual':>10}  {'Predicted':>10}  {'Error':>10}")
    print("  " + "-" * 36)
    for actual, predicted in zip(y_test[-5:], y_pred[-5:]):
        error = abs(actual - predicted)
        print(f"  {actual:>10.2f}  {predicted:>10.2f}  {error:>10.2f}")

    # Plot
    print("\n📊 Generating charts...")
    plot_results(df, y_test, y_pred, ticker, mae, mse, rmse, r2, train_size)
    print("\n✅ Done! Check 'stock_prediction_results.png' for the full chart.")

if __name__ == "__main__":
    main()