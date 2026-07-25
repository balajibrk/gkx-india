"""
01_fetch_prices.py
==================
Fetches monthly OHLCV for all 50 Nifty 50 symbols from Upstox API v2.
Falls back to yfinance per symbol if Upstox fails.
Saves one CSV per symbol to data/raw/prices/
Then merges into a single panel: data/processed/returns_panel.parquet

Usage:
    Add UPSTOX_ACCESS_TOKEN=... to gkx_india/.env  (preferred)
    OR set the env var manually before running.
    python data/01_fetch_prices.py
"""

import os
import sys
import time
import warnings
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from urllib.parse import quote

warnings.filterwarnings("ignore", message="Converting to PeriodArray")

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import (
    NIFTY50_SYMBOLS, START_DATE, END_DATE,
    RAW_DIR, PROCESSED_DIR, UPSTOX_BASE_URL
)

# -- Load .env from gkx_india/ root -------------------------------------------
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_path)
    except ImportError:
        for _line in _env_path.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

# -- Folder creation ----------------------------------------------------------
PRICE_DIR = Path(RAW_DIR) / "prices"
PRICE_DIR.mkdir(parents=True, exist_ok=True)
(Path(RAW_DIR) / "macro").mkdir(parents=True, exist_ok=True)
Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

# -- Auth ---------------------------------------------------------------------
ACCESS_TOKEN = os.environ.get("UPSTOX_ACCESS_TOKEN")
if not ACCESS_TOKEN:
    print("ERROR: Set your token first.")
    print(" Windows:  $env:UPSTOX_ACCESS_TOKEN = 'your_token'")
    print(" Mac/Linux: export UPSTOX_ACCESS_TOKEN='your_token'")
    print(" Or add UPSTOX_ACCESS_TOKEN=... to gkx_india/.env")
    sys.exit(1)

HEADERS = {
    "Authorization": f"Bearer {ACCESS_TOKEN}",
    "Accept": "application/json",
}


# -- Upstox: resolve instrument key via search --------------------------------
def get_instrument_key(symbol: str) -> str | None:
    """
    Upstox v2 uses ISIN-based instrument keys (e.g. NSE_EQ|INE002A01018).
    This function searches the instruments API to resolve the symbol -> key.
    """
    try:
        resp = requests.get(
            f"{UPSTOX_BASE_URL}/instruments/search",
            params={"query": symbol, "exchange": "NSE"},
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        results = resp.json().get("data", [])
        # Find exact trading_symbol match (EQ type, NSE_EQ exchange)
        for r in results:
            if (
                r.get("trading_symbol") == symbol
                and r.get("instrument_key", "").startswith("NSE_EQ|")
                and r.get("instrument_type") == "EQ"
            ):
                return r["instrument_key"]
        return None
    except Exception:
        return None


# -- Upstox: fetch monthly OHLCV ----------------------------------------------
def fetch_upstox(symbol: str) -> pd.DataFrame | None:
    """Fetch monthly OHLCV from Upstox v2 historical-candle endpoint."""
    instrument_key = get_instrument_key(symbol)
    if not instrument_key:
        return None

    encoded_key = quote(instrument_key, safe="")
    url = (
        f"{UPSTOX_BASE_URL}/historical-candle"
        f"/{encoded_key}/month/{END_DATE}/{START_DATE}"
    )
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        candles = resp.json().get("data", {}).get("candles", [])
        if not candles:
            return None
        df = pd.DataFrame(
            candles,
            columns=["timestamp", "open", "high", "low", "close", "volume", "oi"],
        )
        df["date"] = (
            pd.to_datetime(df["timestamp"]).dt.to_period("M").dt.to_timestamp()
        )
        df = (
            df[["date", "open", "high", "low", "close", "volume"]]
            .sort_values("date")
            .reset_index(drop=True)
        )
        df["symbol"] = symbol
        return df
    except Exception:
        return None


# -- yfinance fallback --------------------------------------------------------
def fetch_yfinance(symbol: str) -> pd.DataFrame | None:
    """Fallback: fetch monthly OHLCV from Yahoo Finance ({SYMBOL}.NS)."""
    try:
        import yfinance as yf
        ticker = f"{symbol}.NS"
        raw = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            interval="1mo",
            auto_adjust=True,
            progress=False,
        )
        if raw is None or raw.empty:
            return None
        # Flatten MultiIndex columns (yfinance returns (Price, Ticker) levels)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        # Reset index - the date index becomes a column named by its index name
        raw = raw.reset_index()
        # Normalise the date column name (may be 'Date', 'Datetime', or 'index')
        date_col = raw.columns[0]
        raw = raw.rename(columns={date_col: "date"})
        raw.columns = [c.lower() if c != "date" else c for c in raw.columns]
        df = raw[["date", "open", "high", "low", "close", "volume"]].copy()
        df["date"] = (
            pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
        )
        df["symbol"] = symbol
        return df.sort_values("date").reset_index(drop=True)
    except Exception:
        return None


# -- Main fetch loop ----------------------------------------------------------
def fetch_all_symbols() -> tuple[pd.DataFrame, list, list, list]:
    """
    Loop all 50 symbols. Try Upstox first; fall back to yfinance on failure.
    Returns (panel_df, upstox_ok, fallback_ok, failed).
    """
    all_frames: list[pd.DataFrame] = []
    upstox_ok: list[str] = []
    fallback_ok: list[str] = []
    failed: list[str] = []

    for i, symbol in enumerate(NIFTY50_SYMBOLS):
        cache_path = PRICE_DIR / f"{symbol}.csv"

        # Use cache if already downloaded
        if cache_path.exists():
            df = pd.read_csv(cache_path, parse_dates=["date"])
            df["symbol"] = symbol
            all_frames.append(df)
            print(f"  [{i+1:02d}/50] {symbol:15s} - loaded from cache")
            upstox_ok.append(symbol)
            continue

        print(f"  [{i+1:02d}/50] {symbol:15s} - fetching via Upstox...", end=" ", flush=True)
        df = fetch_upstox(symbol)

        if df is not None:
            df.to_csv(cache_path, index=False)
            all_frames.append(df)
            upstox_ok.append(symbol)
            print(f"OK ({len(df)} months)")
        else:
            print("FAILED -> trying yfinance...", end=" ", flush=True)
            df_fb = fetch_yfinance(symbol)
            if df_fb is not None:
                df_fb.to_csv(cache_path, index=False)
                all_frames.append(df_fb)
                fallback_ok.append(symbol)
                print(f"OK ({len(df_fb)} months)")
            else:
                failed.append(symbol)
                print("FAILED")

        time.sleep(0.15)

    panel = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    return panel, upstox_ok, fallback_ok, failed


# -- Compute excess returns & log market cap ----------------------------------
def compute_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """
    ret_excess  = pct_change(close) - 0.005   (0.5% monthly risk-free proxy)
    log_mktcap  = log(close x volume)         (size characteristic)
    """
    panel = panel.sort_values(["symbol", "date"]).copy()
    panel["ret_excess"] = (
        panel.groupby("symbol")["close"].pct_change() - 0.005
    )
    panel = panel.dropna(subset=["ret_excess"])
    panel["log_mktcap"] = np.log(
        panel["close"] * panel["volume"].clip(lower=1)
    )
    return panel


# -- Entry point --------------------------------------------------------------
def main():
    print("=" * 60)
    print(" GKX India - Step 1: Fetch Price Data")
    print("=" * 60)
    print(f" Symbols : {len(NIFTY50_SYMBOLS)} Nifty 50 stocks")
    print(f" Period  : {START_DATE} to {END_DATE}")
    print("=" * 60)

    panel, upstox_ok, fallback_ok, failed = fetch_all_symbols()

    if panel.empty:
        print("ERROR: No data fetched for any symbol. Check token and network.")
        sys.exit(1)

    panel = compute_returns(panel)

    out_path = Path(PROCESSED_DIR) / "returns_panel.parquet"
    panel.to_parquet(out_path, engine="pyarrow", index=False)

    # -- Summary --------------------------------------------------------------
    fallback_str = f" {fallback_ok}" if fallback_ok else ""
    failed_str   = f" {failed}"     if failed     else ""
    date_min = panel["date"].min().strftime("%Y-%m")
    date_max = panel["date"].max().strftime("%Y-%m")

    print()
    print(f"[OK]   Symbols via Upstox  : {len(upstox_ok)}")
    print(f"[FB]   Symbols via fallback: {len(fallback_ok)}{fallback_str}")
    print(f"[FAIL] Symbols failed      : {len(failed)}{failed_str}")
    print(f"Date range                 : {date_min} to {date_max}")
    print(f"Total rows                 : {len(panel)}")
    print(f"Saved                      : {out_path}")


if __name__ == "__main__":
    main()
