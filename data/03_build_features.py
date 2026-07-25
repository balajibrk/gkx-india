"""
03_build_features.py
====================
Builds the complete feature matrix Z following GKX (2020) Section 2.1.

Steps:
  1. Load returns_panel.parquet -> compute 17 characteristics (all lagged 1)
  2. Cross-sectional rank normalise each characteristic to [-1, 1]
  3. Attach label: y = next-month excess return (ret_excess shifted -1)
  4. Build interaction matrix: 17 chars x 8 macro = 136 + 17 = 153 features
  5. Assign train / val / test splits
  6. Save X_features.parquet, y_labels.parquet, meta.parquet, feature_names.csv
  7. Run sanity checks

Output shape: (N_obs, 153) for X
"""

import sys
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import (
    TRAIN_END, VAL_END, PROCESSED_DIR
)

PROCESSED = Path(PROCESSED_DIR)
PROCESSED.mkdir(parents=True, exist_ok=True)


# -- Step 1: Load data --------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = pd.read_parquet(PROCESSED / "returns_panel.parquet")
    macro   = pd.read_parquet(PROCESSED / "macro_panel.parquet")
    # Ensure macro has a DatetimeIndex named 'date'
    if "date" in macro.columns:
        macro = macro.set_index("date")
    macro.index = pd.to_datetime(macro.index)
    # Normalise to month-start timestamps (drop time/tz)
    macro.index = macro.index.to_period("M").to_timestamp()
    print(f"  Returns panel : {returns.shape}")
    print(f"  Macro panel   : {macro.shape}")
    return returns, macro


# -- Step 1: Compute 17 characteristics ---------------------------------------
def compute_characteristics(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    All 17 characteristics follow GKX Section 2.1.
    Every feature is lagged by 1 month (shift 1) to prevent lookahead.
    """
    df = df.sort_values(["symbol", "date"]).copy()

    # Compute equal-weight market return first, then merge into df
    mkt = df.groupby("date")["ret_excess"].mean().rename("mkt_ret")
    df  = df.merge(mkt, on="date", how="left")

    # Now create the groupby AFTER the merge so mkt_ret is available in each group
    g = df.groupby("symbol", group_keys=False)

    # Momentum
    df["mom1m"]    = g["ret_excess"].shift(1)
    df["mom3m"]    = g["ret_excess"].transform(lambda x: x.shift(1).rolling(3).sum())
    df["mom6m"]    = g["ret_excess"].transform(lambda x: x.shift(1).rolling(6).sum())
    df["mom12m"]   = g["ret_excess"].transform(lambda x: x.shift(1).rolling(12).sum())
    df["mom36m"]   = g["ret_excess"].transform(lambda x: x.shift(1).rolling(36).sum())
    df["reversal"] = -df["mom1m"]

    # Volatility
    df["retvol"] = g["ret_excess"].transform(lambda x: x.shift(1).rolling(12).std())
    df["maxret"] = g["ret_excess"].transform(lambda x: x.shift(1).rolling(12).max())

    def rolling_beta(grp: pd.DataFrame, window: int = 12) -> pd.Series:
        cov = grp["ret_excess"].rolling(window).cov(grp["mkt_ret"])
        var = grp["mkt_ret"].rolling(window).var()
        return (cov / var.replace(0, np.nan)).shift(1)

    df["beta"]   = g.apply(rolling_beta).reset_index(level=0, drop=True)
    df["betasq"] = df["beta"] ** 2

    def idio_vol(grp: pd.DataFrame, window: int = 12) -> pd.Series:
        resid = grp["ret_excess"] - grp["beta"] * grp["mkt_ret"]
        return resid.rolling(window).std().shift(1)

    df["idiovol"] = g.apply(idio_vol).reset_index(level=0, drop=True)

    # Liquidity (all shifted 1)
    df["log_volume"]   = g["volume"].transform(lambda x: np.log1p(x).shift(1))
    df["turnover"]     = g["volume"].transform(lambda x: x.rolling(3).mean().shift(1))
    df["turnover_vol"] = g["volume"].transform(lambda x: x.rolling(12).std().shift(1))

    df["amihud"] = g.apply(
        lambda x: (
            x["ret_excess"].abs() / x["volume"].replace(0, np.nan)
        ).rolling(12).mean().shift(1)
    ).reset_index(level=0, drop=True)

    # Size (shifted 1)
    df["mvel1"]       = df["log_mktcap"]
    df["price_level"] = g["close"].transform(lambda x: np.log(x).shift(1))

    chars = [
        "mom1m", "mom3m", "mom6m", "mom12m", "mom36m",
        "reversal", "retvol", "maxret",
        "beta", "betasq", "idiovol",
        "log_volume", "turnover", "turnover_vol", "amihud",
        "mvel1", "price_level",
    ]
    print(f"  Characteristics computed: {len(chars)}")
    return df, chars


# -- Step 2: Cross-sectional rank normalisation -> [-1, 1] --------------------
def rank_normalise(df: pd.DataFrame, chars: list[str]) -> pd.DataFrame:
    """
    GKX (2020) exact formula applied cross-sectionally each month:
      ranks  = series.rank(method='average', na_option='keep')
      normed = 2 * (ranks / (count + 1)) - 1
    Remaining NaN filled with 0 (cross-sectional median after norming).
    """
    def _rank_norm(series: pd.Series) -> pd.Series:
        n = series.count()
        if n == 0:
            return series * 0.0
        ranks = series.rank(method="average", na_option="keep")
        return 2 * (ranks / (n + 1)) - 1

    print("  Rank-normalising 17 characteristics...", end=" ")
    for char in chars:
        df[char] = (
            df.groupby("date")[char]
            .transform(lambda x: _rank_norm(x).fillna(0))
        )
    print("done")
    return df


# -- Step 3: Attach label -----------------------------------------------------
def attach_labels(df: pd.DataFrame) -> pd.DataFrame:
    """y = ret_excess shifted -1 within each symbol group."""
    df["y"] = df.groupby("symbol")["ret_excess"].shift(-1)
    df = df.dropna(subset=["y"])
    return df


# -- Step 4: Build interaction matrix -----------------------------------------
def build_interaction_matrix(
    df: pd.DataFrame,
    chars: list[str],
    macro: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    GKX feature vector: z_{i,t} = [c_{i,t} x x_t, c_{i,t}]
    Naming: interaction_{char}_{macro}
    17 chars x 8 macro = 136 interactions + 17 standalone = 153 total
    """
    macro_cols = list(macro.columns)
    n_interactions = len(chars) * len(macro_cols)
    print(
        f"  Building interactions: {len(chars)} chars x {len(macro_cols)} macros"
        f" -> {n_interactions + len(chars)} features total"
    )

    # Merge macro on date
    macro_reset = macro.reset_index()
    if "index" in macro_reset.columns:
        macro_reset = macro_reset.rename(columns={"index": "date"})
    df = df.merge(macro_reset, on="date", how="left")

    interaction_cols: list[str] = []
    for char in chars:
        for mac in macro_cols:
            col_name = f"interaction_{char}_{mac}"
            df[col_name] = df[char] * df[mac]
            interaction_cols.append(col_name)

    all_feature_cols = chars + interaction_cols
    print(f"  Total features: {len(all_feature_cols)}")
    return df, all_feature_cols


# -- Step 5: Assign splits ----------------------------------------------------
def make_split_index(df: pd.DataFrame) -> pd.DataFrame:
    train_end = pd.Timestamp(TRAIN_END)
    val_end   = pd.Timestamp(VAL_END)

    df["split"] = "train"
    df.loc[df["date"] > train_end, "split"] = "val"
    df.loc[df["date"] > val_end,   "split"] = "test"

    split_counts = df["split"].value_counts()
    print("  Split distribution:")
    for s in ["train", "val", "test"]:
        print(f"    {s:6s}: {split_counts.get(s, 0):6,} observations")
    return df


# -- Step 7: Sanity checks ----------------------------------------------------
def run_sanity_checks(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    char_cols: list[str],
) -> None:
    errors = []

    if X.isna().sum().sum() > 0:
        errors.append(f"FAIL: {X.isna().sum().sum()} NaNs in X")

    if y.isna().sum() > 0:
        errors.append(f"FAIL: {y.isna().sum()} NaNs in y")

    max_val = X[char_cols].abs().max().max()
    if max_val > 1.01:
        errors.append(f"FAIL: rank norm failed, max={max_val:.4f}")

    if y.abs().quantile(0.99) > 0.5:
        errors.append("FAIL: returns look wrong, 99th pct > 50%")

    for s in ["train", "val", "test"]:
        if s not in meta["split"].values:
            errors.append(f"FAIL: split '{s}' missing")

    if errors:
        print("\n SANITY CHECKS FAILED:")
        for e in errors:
            print(f"  {e}")
        print(" Fix before moving to Module 2.")
    else:
        print("\n ALL SANITY CHECKS PASSED")
        print(" Module 1 complete. Report these numbers back:")
        print(f"  X.shape = {X.shape}")
        print(f"  y.shape = {y.shape}")
        print(f"  Train   = {(meta.split=='train').sum()}")
        print(f"  Val     = {(meta.split=='val').sum()}")
        print(f"  Test    = {(meta.split=='test').sum()}")


# -- Main ---------------------------------------------------------------------
def main():
    print("=" * 60)
    print(" GKX India - Step 3: Build Feature Matrix")
    print("=" * 60)

    # Step 1
    returns, macro = load_data()
    df, chars = compute_characteristics(returns)

    # Step 2
    df = rank_normalise(df, chars)

    # Step 3
    df = attach_labels(df)

    # Step 4
    df, feature_cols = build_interaction_matrix(df, chars, macro)

    # Step 5
    df = make_split_index(df)

    # Step 6 - save outputs
    # Fill any remaining NaN with 0 (= cross-sectional median after rank norm,
    # consistent with GKX "missing = median" imputation for macro interactions)
    X    = df[feature_cols].fillna(0).astype(np.float32)
    y    = df["y"].astype(np.float32)
    meta = df[["date", "symbol", "split"]].copy()

    X.to_parquet(PROCESSED / "X_features.parquet",  engine="pyarrow", index=False)
    y.to_frame().to_parquet(PROCESSED / "y_labels.parquet", engine="pyarrow", index=False)
    meta.to_parquet(PROCESSED / "meta.parquet",      engine="pyarrow", index=False)

    # Feature names - one name per row, no header
    pd.Series(feature_cols).to_csv(
        PROCESSED / "feature_names.csv", index=False, header=False
    )

    print(f"\n{'='*60}")
    print(f" Feature matrix X  : {X.shape}")
    print(f" Labels y          : {y.shape}")
    print(f" Features          : {len(feature_cols)}")
    print(f"   Standalone chars: {len(chars)}")
    print(f"   Interactions    : {len(feature_cols) - len(chars)}")
    print(f" NaN in X          : {X.isna().sum().sum()}")
    print(f" NaN in y          : {y.isna().sum()}")
    print(f" Saved to {PROCESSED_DIR}/")
    print(f"{'='*60}")

    # Step 7
    run_sanity_checks(X, y, meta, chars)


if __name__ == "__main__":
    main()
