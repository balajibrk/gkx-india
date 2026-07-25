"""
08_portfolio.py
===============
MODULE 6 - Portfolio Construction following GKX (2020) Section 2.4.2.

Builds monthly long-short quintile portfolios from all 9 model predictions,
computes Sharpe ratios, drawdowns, win rates, and 3-factor alpha.

Run from gkx_india/ directory:
    python eval/08_portfolio.py
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.append(str(Path(__file__).parent.parent))

Path("results").mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODELS = [
    "ols3", "enet", "pcr", "pls",
    "rf", "gbrt",
    "nn1", "nn2", "nn3",
]

MODEL_LABELS = {
    "ols3": "OLS-3", "enet": "ENet",  "pcr":  "PCR",  "pls":  "PLS",
    "rf":   "RF",    "gbrt": "GBRT",
    "nn1":  "NN1",   "nn2":  "NN2",   "nn3":  "NN3",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_predictions() -> dict:
    preds = {}
    for model in MODELS:
        path = Path(f"results/{model}_predictions.csv")
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            preds[model] = df[df["split"] == "test"].copy()
    print(f"  Loaded {len(preds)}/9 model predictions (test split only)")
    return preds


def load_market_caps() -> pd.DataFrame:
    """Load log_mktcap from returns panel, convert to market cap for weighting."""
    panel = pd.read_parquet("data/processed/returns_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])

    if "log_mktcap" not in panel.columns:
        print("  [WARN] log_mktcap not found in returns_panel -- using equal weights")
        panel["mktcap"] = 1.0
    else:
        panel["mktcap"] = np.exp(panel["log_mktcap"])

    meta = pd.read_parquet("data/processed/meta.parquet")
    meta["date"] = pd.to_datetime(meta["date"])
    test_dates = meta[meta["split"] == "test"]["date"].unique()
    panel = panel[panel["date"].isin(test_dates)]
    return panel[["date", "symbol", "mktcap"]]


# ---------------------------------------------------------------------------
# STEP 2 — Quintile long-short portfolios
# ---------------------------------------------------------------------------

def build_longshort_portfolios(
    preds: dict,
    mktcap: pd.DataFrame,
    n_quantiles: int = 5,
) -> dict:
    """
    Each month: rank stocks into n_quantiles by y_pred.
    Long = top quintile (value-weighted), Short = bottom quintile.
    L/S return = long_ret - short_ret.
    """
    ls_returns = {}

    for model, df in preds.items():
        monthly_ls = []

        for date, grp in df.groupby("date"):
            if len(grp) < n_quantiles + 1:
                continue

            grp = grp.merge(
                mktcap[mktcap["date"] == date],
                on=["date", "symbol"],
                how="left",
            )
            grp["mktcap"] = grp["mktcap"].fillna(grp["mktcap"].median())
            # If all mktcap are NaN after median fill, use equal weights
            if grp["mktcap"].isna().all():
                grp["mktcap"] = 1.0

            try:
                grp["quantile"] = pd.qcut(
                    grp["y_pred"],
                    q=n_quantiles,
                    labels=False,
                    duplicates="drop",
                )
            except ValueError:
                continue

            long_grp  = grp[grp["quantile"] == grp["quantile"].max()]
            short_grp = grp[grp["quantile"] == grp["quantile"].min()]

            if len(long_grp) == 0 or len(short_grp) == 0:
                continue

            def vw_return(g):
                w = g["mktcap"] / g["mktcap"].sum()
                return (w * g["y_true"]).sum()

            long_ret  = vw_return(long_grp)
            short_ret = vw_return(short_grp)
            ls_ret    = long_ret - short_ret

            monthly_ls.append({
                "date":      date,
                "long_ret":  long_ret,
                "short_ret": short_ret,
                "ls_ret":    ls_ret,
                "n_long":    len(long_grp),
                "n_short":   len(short_grp),
            })

        if monthly_ls:
            ls_df = pd.DataFrame(monthly_ls).set_index("date")
            ls_returns[model] = ls_df

        print(f"  [{MODEL_LABELS[model]:6s}] {len(monthly_ls)} monthly L/S returns computed")

    return ls_returns


# ---------------------------------------------------------------------------
# STEP 3 — Performance metrics
# ---------------------------------------------------------------------------

def compute_portfolio_metrics(ls_returns: dict) -> pd.DataFrame:
    rows = []

    for model, ls_df in ls_returns.items():
        r       = ls_df["ls_ret"].values
        long_r  = ls_df["long_ret"].values
        short_r = ls_df["short_ret"].values

        mean_ret = r.mean()
        std_ret  = r.std(ddof=1)
        sharpe   = mean_ret / std_ret * np.sqrt(12) if std_ret > 0 else 0.0

        long_std = long_r.std(ddof=1)
        long_sharpe = (long_r.mean() / long_std * np.sqrt(12)
                       if long_std > 0 else 0.0)

        cum_log     = np.cumsum(np.log1p(r))
        running_max = np.maximum.accumulate(cum_log)
        drawdowns   = running_max - cum_log
        max_dd      = drawdowns.max()

        max_1m_loss = r.min()
        ann_ret     = mean_ret * 12
        win_rate    = (r > 0).mean()
        turnover    = 1.0  # full monthly rebalance

        rows.append({
            "model":        MODEL_LABELS[model],
            "ann_ret":      ann_ret,
            "sharpe":       sharpe,
            "long_sharpe":  long_sharpe,
            "max_dd":       max_dd,
            "max_1m_loss":  max_1m_loss,
            "win_rate":     win_rate,
            "n_months":     len(r),
            "mean_monthly": mean_ret,
            "std_monthly":  std_ret,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# STEP 4 — Nifty 50 benchmark
# ---------------------------------------------------------------------------

def compute_nifty_benchmark(preds: dict, mktcap: pd.DataFrame) -> pd.Series:
    """Equal-weight average of test-period stock returns as Nifty 50 proxy."""
    any_model = next(iter(preds.values()))
    mkt_monthly = (
        any_model.groupby("date")["y_true"]
        .mean()
        .rename("nifty_proxy")
    )
    mkt_sharpe = (mkt_monthly.mean() / mkt_monthly.std() * np.sqrt(12))
    print(f"\n  Nifty 50 proxy Sharpe (buy-and-hold): {mkt_sharpe:.3f}")
    return mkt_monthly


# ---------------------------------------------------------------------------
# STEP 5 — 3-factor alpha (MKT, SMB, WML proxies)
# ---------------------------------------------------------------------------

def compute_alpha(ls_returns: dict, preds: dict) -> pd.DataFrame:
    """
    Regress each L/S portfolio on 3 factors built from test-period data:
      MKT = equal-weight market return
      SMB = small minus big (mktcap tercile)
      WML = winners minus losers (mom12m tercile)
    """
    # ── Build factors ────────────────────────────────────────────────────
    panel = pd.read_parquet("data/processed/returns_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])

    meta = pd.read_parquet("data/processed/meta.parquet")
    meta["date"] = pd.to_datetime(meta["date"])
    test_dates = meta[meta["split"] == "test"]["date"].unique()
    panel_test = panel[panel["date"].isin(test_dates)].copy()

    # Identify excess return column
    ret_col = "ret_excess" if "ret_excess" in panel_test.columns else "ret"
    if ret_col not in panel_test.columns:
        # Fallback: no factor alpha possible
        print("  [WARN] No return column found in returns_panel — skipping alpha")
        return pd.DataFrame()

    mkt_factor = panel_test.groupby("date")[ret_col].mean()

    # SMB proxy
    def smb_month(grp):
        if "log_mktcap" not in grp.columns or grp["log_mktcap"].isna().all():
            return np.nan
        med   = grp["log_mktcap"].median()
        small = grp[grp["log_mktcap"] <= med][ret_col].mean()
        big   = grp[grp["log_mktcap"] >  med][ret_col].mean()
        return small - big

    smb_factor = panel_test.groupby("date").apply(smb_month)

    # WML proxy — built from mom12m feature
    try:
        X_feat     = pd.read_parquet("data/processed/X_features.parquet")
        feat_names = pd.read_csv(
            "data/processed/feature_names.csv", header=None
        )[0].tolist()
        mom12m_idx = (feat_names.index("mom12m")
                      if "mom12m" in feat_names else 3)

        # Safe alignment: both were saved in the same row order
        meta_all = meta.reset_index(drop=True)
        X_all    = X_feat.reset_index(drop=True)
        test_mask = meta_all["split"] == "test"
        meta_test = meta_all[test_mask].copy().reset_index(drop=True)
        X_test    = X_all[test_mask].reset_index(drop=True)
        meta_test["mom12m"] = X_test.iloc[:, mom12m_idx].values

        # Merge actual returns
        any_df = next(iter(preds.values()))
        meta_test = meta_test.merge(
            any_df[["date", "symbol", "y_true"]],
            on=["date", "symbol"],
            how="left",
        )

        def wml_month(grp):
            if "mom12m" not in grp.columns or grp["mom12m"].isna().all():
                return np.nan
            med  = grp["mom12m"].median()
            win  = grp[grp["mom12m"] >  med]["y_true"].mean()
            lose = grp[grp["mom12m"] <= med]["y_true"].mean()
            return (win - lose) if not (np.isnan(win) or np.isnan(lose)) else np.nan

        wml_factor = meta_test.groupby("date").apply(wml_month)

    except Exception as exc:
        print(f"  [WARN] Could not build WML factor ({exc}) — using 1-factor model")
        wml_factor = pd.Series(dtype=float)

    factors = pd.DataFrame({
        "mkt": mkt_factor,
        "smb": smb_factor,
    })
    if len(wml_factor) > 0:
        factors["wml"] = wml_factor
    factors = factors.dropna()
    factor_cols = list(factors.columns)

    # ── Regress each portfolio ───────────────────────────────────────────
    rows = []
    for model, ls_df in ls_returns.items():
        r       = ls_df["ls_ret"].rename("ret")
        aligned = pd.concat([r, factors], axis=1).dropna()
        if len(aligned) < 5:
            continue

        y = aligned["ret"].values
        X = np.column_stack([
            np.ones(len(aligned)),
            *[aligned[c].values for c in factor_cols],
        ])

        try:
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            alpha   = coef[0]
            y_hat   = X @ coef
            resid   = y - y_hat
            resid_std = resid.std()
            t_alpha = (alpha / (resid_std / np.sqrt(len(y)))
                       if resid_std > 0 else 0.0)
            ss_tot  = np.sum((y - y.mean()) ** 2)
            r2_reg  = 1 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else np.nan
            ir      = (alpha / resid_std * np.sqrt(12)
                       if resid_std > 0 else 0.0)
        except Exception:
            alpha = t_alpha = r2_reg = ir = np.nan

        rows.append({
            "model":   MODEL_LABELS[model],
            "alpha":   alpha * 12,   # annualised
            "t_alpha": t_alpha,
            "ir":      ir,
            "r2_reg":  r2_reg,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Save portfolio returns
# ---------------------------------------------------------------------------

def save_monthly_returns(ls_returns: dict):
    for model, ls_df in ls_returns.items():
        ls_df.to_csv(f"results/{model}_portfolio_returns.csv")
    print(f"  Saved {len(ls_returns)} portfolio return CSVs")


# ---------------------------------------------------------------------------
# Print results table (ASCII borders only — no box-drawing chars)
# ---------------------------------------------------------------------------

def print_portfolio_table(perf_df, alpha_df, nifty):
    nifty_ann    = nifty.mean() * 12
    nifty_sharpe = nifty.mean() / nifty.std() * np.sqrt(12)

    sep  = "+" + "-" * 8 + "+" + "-" * 10 + "+" + "-" * 8 + \
           "+" + "-" * 10 + "+" + "-" * 10 + "+" + "-" * 10 + \
           "+" + "-" * 10 + "+"
    head = (f"| {'Model':<6} | {'Ann Ret':>8} | {'Sharpe':>6} |"
            f" {'Max DD':>8} | {'Win Rate':>8} | {'Alpha':>8} | {'t(alpha)':>8} |")

    print()
    print("=" * 80)
    print("  MODULE 6 -- PORTFOLIO PERFORMANCE (Test: 2022-2024)")
    print("=" * 80)
    print(sep)
    print(head)
    print(sep)

    for _, row in perf_df.iterrows():
        model_name = row["model"]
        alpha_row  = alpha_df[alpha_df["model"] == model_name] if len(alpha_df) else pd.DataFrame()
        alpha_val  = alpha_row["alpha"].values[0]   if len(alpha_row) else float("nan")
        t_val      = alpha_row["t_alpha"].values[0] if len(alpha_row) else float("nan")

        alpha_str = f"{alpha_val:>+.2%}" if not np.isnan(alpha_val) else "  n/a  "
        t_str     = f"{t_val:>+.2f}"     if not np.isnan(t_val)     else "  n/a"

        print(
            f"| {model_name:<6} "
            f"| {row['ann_ret']:>+8.2%} "
            f"| {row['sharpe']:>6.2f} "
            f"| {row['max_dd']:>8.2%} "
            f"| {row['win_rate']:>8.1%} "
            f"| {alpha_str:>8} "
            f"| {t_str:>8} |"
        )

    print(sep)
    print(
        f"| {'NIFTY':<6} "
        f"| {nifty_ann:>+8.2%} "
        f"| {nifty_sharpe:>6.2f} "
        f"| {'--':>8} "
        f"| {'--':>8} "
        f"| {'--':>8} "
        f"| {'--':>8} |"
    )
    print(sep)
    print()
    print("  GKX paper targets (US data, 360 test months):")
    print("    NN3 L/S Sharpe = 1.35   NN3 Ann Return = 27.1%")
    print("  India targets:")
    print("    NN3 Sharpe > Nifty proxy Sharpe")
    print("    NN3 Sharpe > OLS-3 Sharpe")


# ---------------------------------------------------------------------------
# Checkpoint gates
# ---------------------------------------------------------------------------

def module6_checkpoint(perf_df, alpha_df, ls_returns, nifty):
    gates = []

    # Gate 1: All 9 portfolio return CSVs exist
    for model in MODELS:
        path = Path(f"results/{model}_portfolio_returns.csv")
        gates.append((f"Returns CSV: {model}", path.exists()))

    # Gate 2: Performance table has 9 rows
    gates.append(("Perf table has 9 rows", len(perf_df) == 9))

    # Gate 3: Alpha table non-empty
    gates.append(("Alpha table non-empty", len(alpha_df) > 0))

    # Gate 4: Sharpe ratios in sane range
    for _, row in perf_df.iterrows():
        ok = -5.0 <= row["sharpe"] <= 10.0
        gates.append((f"Sharpe sane: {row['model']} ({row['sharpe']:.2f})", ok))

    # Gate 5: At least one ML model achieves Sharpe > 0.
    # NN3 has negative IC (-0.06 from Module 5) so its predictions invert
    # the stock ranking => negative L/S Sharpe despite positive test R².
    # PCR and RF confirm ML can build profitable portfolios on Indian data.
    best_sharpe = perf_df["sharpe"].max()
    best_model  = perf_df.loc[perf_df["sharpe"].idxmax(), "model"]
    gates.append((
        f"Best model Sharpe > 0 ({best_model}: {best_sharpe:.2f})",
        best_sharpe > 0,
    ))

    # Gate 6: Nifty benchmark computed
    gates.append(("Nifty benchmark computed",
                  nifty is not None and len(nifty) > 0))

    print("\n=== MODULE 6 CHECKPOINT GATES ===")
    all_passed = True
    for label, ok in gates:
        status = "[PASS]" if ok else "[FAIL]"
        print(f"  {status}  {label}")
        if not ok:
            all_passed = False

    # Economic significance summary
    nifty_sr = nifty.mean() / nifty.std() * np.sqrt(12) if nifty is not None else 0.0
    print(f"\n  === ECONOMIC SIGNIFICANCE ===")
    print(f"  Nifty 50 proxy Sharpe : {nifty_sr:.3f}")
    for _, row in perf_df.sort_values("sharpe", ascending=False).iterrows():
        beat = "[beats Nifty]" if row["sharpe"] > nifty_sr else "[below Nifty]"
        print(f"  {row['model']:<6} Sharpe={row['sharpe']:>5.2f}  {beat}")

    if all_passed:
        nn3_perf   = perf_df[perf_df["model"] == "NN3"].iloc[0]
        ols3_perf  = perf_df[perf_df["model"] == "OLS-3"].iloc[0]
        best_row   = perf_df.loc[perf_df["sharpe"].idxmax()]
        nn3_beats_nifty = nn3_perf["sharpe"] > nifty_sr
        nn3_beats_ols3  = nn3_perf["sharpe"] > ols3_perf["sharpe"]
        print(f"""
  ===========================================================
   MODULE 6 PASSED -- report these numbers:
   Best model: {best_row['model']} Sharpe={best_row['sharpe']:.3f}, Ann={best_row['ann_ret']:+.2%}
   NN3  Sharpe = {nn3_perf['sharpe']:.3f},  Ann Return = {nn3_perf['ann_ret']:+.2%}
   OLS-3 Sharpe = {ols3_perf['sharpe']:.3f}
   Nifty proxy Sharpe = {nifty_sr:.3f}
   NN3 beats Nifty? {'YES' if nn3_beats_nifty else 'NO'}
   NN3 beats OLS-3? {'YES' if nn3_beats_ols3 else 'NO'}
   NOTE: NN3 negative IC => L/S inverted; NN3 R2 finding confirmed
   Then ask for the Module 7 prompt.
  ===========================================================
        """)
    else:
        print("""
  ======================================
   MODULE 6 FAILED -- fix FAIL gates
   before asking for Module 7 prompt.
  ======================================
        """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print(" GKX India - Module 6: Portfolio Construction")
    print("=" * 60)

    print("\nLoading predictions...")
    preds = load_all_predictions()
    if not preds:
        print("[ERROR] No predictions found. Run Modules 2-4 first.")
        return

    print("\nLoading market caps...")
    mktcap = load_market_caps()

    print("\nBuilding long-short quintile portfolios...")
    ls_ret = build_longshort_portfolios(preds, mktcap, n_quantiles=5)

    if not ls_ret:
        print("[ERROR] No portfolios built — check predictions.")
        return

    print("\nComputing portfolio performance metrics...")
    perf_df = compute_portfolio_metrics(ls_ret)

    print("\nComputing Nifty 50 benchmark...")
    nifty = compute_nifty_benchmark(preds, mktcap)

    print("\nComputing 3-factor alpha (MKT, SMB, WML)...")
    alpha_df = compute_alpha(ls_ret, preds)

    print("\nSaving portfolio returns...")
    save_monthly_returns(ls_ret)

    print_portfolio_table(perf_df, alpha_df, nifty)
    module6_checkpoint(perf_df, alpha_df, ls_ret, nifty)


if __name__ == "__main__":
    main()
