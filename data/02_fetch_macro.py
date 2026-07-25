"""
02_fetch_macro.py
=================
Fetches 8 Indian macro variables - substitutes for Welch-Goyal (2008).

Variables:
  1. repo_rate  - FRED "INDIRLTLT01STM" (India long-term rate proxy)
  2. india_vix  - yfinance "^INDIAVIX" monthly
  3. inr_usd    - yfinance "INR=X" monthly
  4. cpi_yoy    - FRED "INDCPIALLMINMEI" pct_change(12)
  5. nifty_pe   - NSE CSV or synthetic (mean=22, std=4)
  6. nifty_pb   - NSE CSV or synthetic (mean=3.2, std=0.6)
  7. ep_macro   - 1 / nifty_pe
  8. bm_macro   - 1 / nifty_pb

Output: data/processed/macro_panel.parquet
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import START_DATE, END_DATE, RAW_DIR, PROCESSED_DIR

RAW_MACRO = Path(RAW_DIR) / "macro"
RAW_MACRO.mkdir(parents=True, exist_ok=True)
Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

DATE_IDX = pd.date_range(START_DATE, END_DATE, freq="MS")


# -- 1. Repo rate -------------------------------------------------------------
def fetch_repo_rate() -> tuple[pd.Series, str]:
    print("  [1/8] repo_rate  ...", end=" ")
    try:
        import pandas_datareader as pdr
        df = pdr.get_data_fred("INDIRLTLT01STM", start=START_DATE, end=END_DATE)
        s = df.iloc[:, 0].resample("MS").last().reindex(DATE_IDX, method="ffill")
        s.name = "repo_rate"
        print(f"OK (FRED, {s.notna().sum()} months)")
        return s / 100, "FRED"
    except Exception:
        print("FRED failed - using constant 0.065")
        s = pd.Series(0.065, index=DATE_IDX, name="repo_rate")
        return s, "constant"


# -- 2. India VIX -------------------------------------------------------------
def fetch_india_vix() -> tuple[pd.Series, str]:
    print("  [2/8] india_vix  ...", end=" ")
    try:
        import yfinance as yf
        raw = yf.download(
            "^INDIAVIX", start=START_DATE, end=END_DATE,
            interval="1mo", auto_adjust=True, progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        s = raw["Close"].resample("MS").last().reindex(DATE_IDX, method="ffill")
        s.name = "india_vix"
        print(f"OK (yfinance, {s.notna().sum()} months)")
        return s / 100, "yfinance"
    except Exception as e:
        print(f"FAILED ({e})")
        return pd.Series(np.nan, index=DATE_IDX, name="india_vix"), "failed"


# -- 3. INR/USD ---------------------------------------------------------------
def fetch_inr_usd() -> tuple[pd.Series, str]:
    print("  [3/8] inr_usd    ...", end=" ")
    try:
        import yfinance as yf
        raw = yf.download(
            "INR=X", start=START_DATE, end=END_DATE,
            interval="1mo", auto_adjust=True, progress=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        s = raw["Close"].resample("MS").last().reindex(DATE_IDX, method="ffill")
        s.name = "inr_usd"
        print(f"OK (yfinance, {s.notna().sum()} months)")
        return s, "yfinance"
    except Exception as e:
        print(f"FAILED ({e})")
        return pd.Series(np.nan, index=DATE_IDX, name="inr_usd"), "failed"


# -- 4. CPI YoY ---------------------------------------------------------------
def fetch_cpi() -> tuple[pd.Series, str]:
    print("  [4/8] cpi_yoy    ...", end=" ")
    try:
        import pandas_datareader as pdr
        df = pdr.get_data_fred("INDCPIALLMINMEI", start=START_DATE, end=END_DATE)
        s = (
            df.iloc[:, 0]
            .pct_change(12)
            .resample("MS")
            .last()
            .reindex(DATE_IDX, method="ffill")
        )
        s.name = "cpi_yoy"
        print(f"OK (FRED, {s.notna().sum()} months)")
        return s, "FRED"
    except Exception as e:
        print(f"FAILED ({e})")
        return pd.Series(np.nan, index=DATE_IDX, name="cpi_yoy"), "failed"


# -- 5 & 6. Nifty PE / PB -----------------------------------------------------
def fetch_nifty_pe_pb() -> tuple[pd.Series, pd.Series, str]:
    print("  [5/8] nifty_pe   ...", end=" ")
    manual_path = RAW_MACRO / "nse_pe_pb.csv"

    if manual_path.exists():
        df = pd.read_csv(manual_path, parse_dates=["date"])
        df = (
            df.set_index("date")
            .resample("MS").last()
            .reindex(DATE_IDX, method="ffill")
        )
        pe = df["nifty_pe"].rename("nifty_pe")
        pb = df["nifty_pb"].rename("nifty_pb")
        print(f"OK (manual CSV, {pe.notna().sum()} months)")
        print(f"  [6/8] nifty_pb   ... OK (manual CSV, {pb.notna().sum()} months)")
        return pe, pb, "manual CSV"

    # Synthetic fallback
    print("using synthetic (mean=22, std=4)")
    print("WARNING: using synthetic PE data")
    print("  [6/8] nifty_pb   ... using synthetic (mean=3.2, std=0.6)")
    np.random.seed(42)
    n = len(DATE_IDX)
    pe = pd.Series(
        22 + 4 * np.random.randn(n), index=DATE_IDX, name="nifty_pe"
    )
    pb = pd.Series(
        3.2 + 0.6 * np.random.randn(n), index=DATE_IDX, name="nifty_pb"
    )
    return pe, pb, "synthetic"


# -- Assemble and standardise -------------------------------------------------
def build_macro_panel() -> tuple[pd.DataFrame, dict]:
    repo,  src_repo  = fetch_repo_rate()
    vix,   src_vix   = fetch_india_vix()
    inrusd,src_inr   = fetch_inr_usd()
    cpi,   src_cpi   = fetch_cpi()
    pe, pb, src_pepb = fetch_nifty_pe_pb()

    macro = pd.DataFrame(index=DATE_IDX)
    macro["repo_rate"] = repo
    macro["india_vix"] = vix
    macro["inr_usd"]   = inrusd
    macro["cpi_yoy"]   = cpi
    macro["nifty_pe"]  = pe
    macro["nifty_pb"]  = pb
    macro["ep_macro"]  = 1.0 / macro["nifty_pe"]
    macro["bm_macro"]  = 1.0 / macro["nifty_pb"]
    macro.index.name = "date"

    sources = {
        "repo_rate": src_repo,
        "india_vix": src_vix,
        "inr_usd":   src_inr,
        "cpi_yoy":   src_cpi,
        "nifty_pe":  src_pepb,
        "nifty_pb":  src_pepb,
        "ep_macro":  "derived",
        "bm_macro":  "derived",
    }

    # Align to monthly start, forward-fill
    macro = macro.resample("MS").last().ffill()

    # Drop months where more than 4 of 8 columns are NaN (keep non-null >= 4)
    macro = macro.dropna(thresh=4)

    # Standardise: (x - mean) / std
    macro_std = (macro - macro.mean()) / macro.std()

    return macro_std, sources


# -- Main ---------------------------------------------------------------------
def main():
    print("=" * 60)
    print(" GKX India - Step 2: Fetch Macro Variables")
    print("=" * 60)
    print(f" Period  : {START_DATE} to {END_DATE}")
    print(f" Output  : {PROCESSED_DIR}/macro_panel.parquet")
    print("=" * 60)

    macro, sources = build_macro_panel()

    out_path = Path(PROCESSED_DIR) / "macro_panel.parquet"
    macro.reset_index().to_parquet(out_path, engine="pyarrow", index=False)

    # -- Summary table --------------------------------------------------------
    print()
    print(f"{'Variable':<12} | {'Source':<12} | {'Non-null':>8} | {'Mean':>6} | {'Std':>6}")
    print("-" * 56)
    for col in macro.columns:
        non_null = int(macro[col].notna().sum())
        mean_val = macro[col].mean()
        std_val  = macro[col].std()
        src      = sources.get(col, "?")
        print(
            f"{col:<12} | {src:<12} | {non_null:>8} | {mean_val:>6.1f} | {std_val:>6.1f}"
        )
    print()
    print(f" Macro panel shape: {macro.shape}")
    print(f" Saved to {out_path}")


if __name__ == "__main__":
    main()
