# ============================================================
# GKX India Reproduction — Config
# ============================================================

# --- Date range ---
START_DATE   = "2015-01-01"
END_DATE     = "2024-12-31"

# --- Sample split (paper logic: train / val / test) ---
TRAIN_END    = "2019-12-31"   # 5 years training
VAL_END      = "2021-12-31"   # 2 years validation
TEST_START   = "2022-01-01"   # 3 years out-of-sample test

# --- Paths ---
RAW_DIR      = "data/raw"
PROCESSED_DIR= "data/processed"

# --- Nifty 50 NSE symbols (as of 2024 — cross-ref with constituent history) ---
NIFTY50_SYMBOLS = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BPCL", "BHARTIARTL",
    "BRITANNIA", "CIPLA", "COALINDIA", "DIVISLAB", "DRREDDY",
    "EICHERMOT", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC",
    "INDUSINDBK", "INFY", "JSWSTEEL", "KOTAKBANK", "LTIM",
    "LT", "M&M", "MARUTI", "NESTLEIND", "NTPC",
    "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN",
    "SUNPHARMA", "TCS", "TATACONSUM", "TATAMOTORS", "TATASTEEL",
    "TECHM", "TITAN", "ULTRACEMCO", "WIPRO", "ZOMATO"
]

# Upstox instrument key format: NSE_EQ|{SYMBOL}
UPSTOX_INTERVAL  = "month"
UPSTOX_BASE_URL  = "https://api.upstox.com/v2"
