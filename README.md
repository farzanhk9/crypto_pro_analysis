#!/usr/bin/env python3
"""
crypto_pro_analysis.py

Fetches historical price data from CoinGecko, computes MA, RSI, MACD,
generates simple signals, saves a CSV and displays plots.

Usage:
    python crypto_pro_analysis.py --coin bitcoin --days 90 --ma_short 7 --ma_long 21
"""

import argparse
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import sys
import os

API_BASE = "https://api.coingecko.com/api/v3"

def fetch_price_history(coin_id: str, vs_currency: str = "usd", days: int = 90):
    """
    Fetch historical market prices for `coin_id` from CoinGecko.
    Returns pandas.DataFrame with columns ['time', 'price'] and datetime index.
    """
    url = f"{API_BASE}/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days}
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if "prices" not in data:
        raise RuntimeError("Unexpected API response: 'prices' not found")
    prices = data["prices"]  # list of [timestamp_ms, price]
    df = pd.DataFrame(prices, columns=["time_ms", "price"])
    df["time"] = pd.to_datetime(df["time_ms"], unit="ms")
    df = df.set_index("time").drop(columns=["time_ms"])
    return df

# ---------------- Technical indicators ----------------

def sma(series: pd.Series, window: int):
    return series.rolling(window=window, min_periods=1).mean()

def ema(series: pd.Series, span: int):
    return series.ewm(span=span, adjust=False).mean()

def rsi(series: pd.Series, period: int = 14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Use Wilder's smoothing (EMA of gains/losses)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    rsi_series = 100 - (100 / (1 + rs))
    rsi_series = rsi_series.fillna(50)  # neutral for early points
    return rsi_series

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(series, span=fast)
    ema_slow = ema(series, span=slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, span=signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

# ---------------- Signals ----------------

def generate_signals(df: pd.DataFrame, ma_short: int, ma_long: int, rsi_upper=70, rsi_lower=30):
    df = df.copy()
    df["ma_short"] = sma(df["price"], ma_short)
    df["ma_long"] = sma(df["price"], ma_long)
    df["rsi"] = rsi(df["price"], period=14)
    df["macd"], df["macd_signal"], df["macd_hist"] = macd(df["price"])

    # MA crossover signals
    df["ma_signal"] = 0
    # When short MA crosses above long MA -> +1 (bullish); crosses below -> -1 (bearish)
    cross_up = (df["ma_short"] > df["ma_long"]) & (df["ma_short"].shift(1) <= df["ma_long"].shift(1))
    cross_down = (df["ma_short"] < df["ma_long"]) & (df["ma_short"].shift(1) >= df["ma_long"].shift(1))
    df.loc[cross_up, "ma_signal"] = 1
    df.loc[cross_down, "ma_signal"] = -1

    # RSI signals
    df["rsi_signal"] = 0
    df.loc[df["rsi"] < rsi_lower, "rsi_signal"] = 1   # oversold -> potential buy
    df.loc[df["rsi"] > rsi_upper, "rsi_signal"] = -1  # overbought -> potential sell

    # MACD crossover signals
    df["macd_signal_flag"] = 0
    macd_cross_up = (df["macd"] > df["macd_signal"]) & (df["macd"].shift(1) <= df["macd_signal"].shift(1))
    macd_cross_down = (df["macd"] < df["macd_signal"]) & (df["macd"].shift(1) >= df["macd_signal"].shift(1))
    df.loc[macd_cross_up, "macd_signal_flag"] = 1
    df.loc[macd_cross_down, "macd_signal_flag"] = -1

    # Aggregate a simple composite signal (sum of indicator signals)
    df["composite"] = df["ma_signal"] + df["rsi_signal"] + df["macd_signal_flag"]
    # Normalize composite into human-readable suggestion
    def suggestion(val):
        if val >= 2:
            return "STRONG BUY"
        elif val == 1:
            return "BUY"
        elif val == 0:
            return "HOLD"
        elif val == -1:
            return "SELL"
        else:
            return "STRONG SELL"
    df["suggestion"] = df["composite"].apply(suggestion)
    return df

# ---------------- Plotting & Saving ----------------

def plot_analysis(df: pd.DataFrame, coin: str, ma_short: int, ma_long: int, save_folder: str = "."):
    plt.style.use("seaborn-darkgrid")

    fig, axs = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1, 1]}, sharex=True)
    # Price + MAs
    axs[0].plot(df.index, df["price"], label="Price", linewidth=1.2)
    axs[0].plot(df.index, df["ma_short"], label=f"MA{ma_short}", linewidth=1.0)
    axs[0].plot(df.index, df["ma_long"], label=f"MA{ma_long}", linewidth=1.0)
    axs[0].set_title(f"{coin.upper()} Price and Moving Averages")
    axs[0].legend(loc="upper left")
    axs[0].set_ylabel("Price (USD)")

    # RSI
    axs[1].plot(df.index, df["rsi"], label="RSI", color="purple")
    axs[1].axhline(70, color="red", linestyle="--", linewidth=0.8)
    axs[1].axhline(30, color="green", linestyle="--", linewidth=0.8)
    axs[1].set_ylabel("RSI")
    axs[1].legend(loc="upper left")

    # MACD histogram
    axs[2].bar(df.index, df["macd_hist"], label="MACD Histogram", color=np.where(df["macd_hist"]>=0, "#2ca02c", "#d62728"))
    axs[2].plot(df.index, df["macd"], label="MACD", color="black", linewidth=0.8)
    axs[2].plot(df.index, df["macd_signal"], label="Signal", color="orange", linewidth=0.8)
    axs[2].set_ylabel("MACD")
    axs[2].legend(loc="upper left")

    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(save_folder, f"{coin}_analysis_{timestamp}.png")
    fig.savefig(out_path, dpi=150)
    print(f"📈 Chart saved to: {out_path}")
    plt.show()

def save_to_csv(df: pd.DataFrame, coin: str, save_folder: str = "."):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = os.path.join(save_folder, f"coin_analysis_{coin}_{timestamp}.csv")
    df.to_csv(out_file, index=True)
    print(f"💾 CSV saved to: {out_file}")

# ---------------- CLI & main ----------------

def parse_args():
    p = argparse.ArgumentParser(description="Crypto Market Analysis (MA, RSI, MACD, simple signals)")
    p.add_argument("--coin", required=True, help="CoinGecko coin id (e.g. bitcoin, ethereum)")
    p.add_argument("--days", type=int, default=90, help="How many days of history to fetch (e.g. 30, 90, 180)")
    p.add_argument("--ma_short", type=int, default=7, help="Short MA window (days)")
    p.add_argument("--ma_long", type=int, default=21, help="Long MA window (days)")
    p.add_argument("--save_folder", default=".", help="Folder to save CSV and chart")
    return p.parse_args()

def main():
    args = parse_args()
    try:
        print(f"🔎 Fetching {args.days} days of {args.coin} price data...")
        df = fetch_price_history(args.coin, days=args.days)
    except Exception as e:
        print("❌ Failed to fetch data:", e)
        sys.exit(1)

    # If the API returns many points per day (hourly), resample to daily to align with days for MA windows
    if (df.index[1] - df.index[0]).total_seconds() < 24*3600:
        df_daily = df["price"].resample("1D").last().ffill()
        df = pd.DataFrame({"price": df_daily})
    else:
        # already daily-ish
        df = df.rename(columns={"price": "price"})

    df = generate_signals(df, args.ma_short, args.ma_long)
    os.makedirs(args.save_folder, exist_ok=True)
    save_to_csv(df, args.coin, args.save_folder)
    plot_analysis(df, args.coin, args.ma_short, args.ma_long, args.save_folder)

    # Print latest suggestion
    latest = df.iloc[-1]
    print("\n=== LATEST ANALYSIS ===")
    print(f"Date: {df.index[-1].strftime('%Y-%m-%d')}")
    print(f"Price: {latest['price']:.6f}")
    print(f"MA{args.ma_short}: {latest['ma_short']:.6f}")
    print(f"MA{args.ma_long}: {latest['ma_long']:.6f}")
    print(f"RSI: {latest['rsi']:.2f}")
    print(f"MACD: {latest['macd']:.6f}  Signal: {latest['macd_signal']:.6f}")
    print(f"Composite score: {latest['composite']} -> Suggestion: {latest['suggestion']}")

if __name__ == "__main__":
    main()

