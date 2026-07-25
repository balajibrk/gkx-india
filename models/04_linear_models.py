"""
04_linear_models.py
===================
MODULE 2 - Linear Models following GKX (2020) Sections 1.2-1.4.

Models:
  OLS-3    - Pooled OLS on 3 characteristics (paper Section 1.2)
  ElasticNet - L1+L2 penalised regression on all 153 features (Section 1.3)
  PCR      - Principal Components Regression (Section 1.4)
  PLS      - Partial Least Squares Regression (Section 1.4)

Run from gkx_india/ directory:
    python models/04_linear_models.py
"""

import sys
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.append(str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Shared utilities (exact functions from spec)
# ---------------------------------------------------------------------------

def load_splits():
    X    = pd.read_parquet("data/processed/X_features.parquet")
    y    = pd.read_parquet("data/processed/y_labels.parquet")["y"]
    meta = pd.read_parquet("data/processed/meta.parquet")
    meta["date"] = pd.to_datetime(meta["date"])

    tr = meta["split"] == "train"
    va = meta["split"] == "val"
    te = meta["split"] == "test"

    return (
        X[tr].values, y[tr].values,
        X[va].values, y[va].values,
        X[te].values, y[te].values,
        meta
    )


def r2_oos(y_true, y_pred):
    # GKX (2020) equation - benchmark is ZERO not historical mean
    num = np.sum((y_true - y_pred) ** 2)
    den = np.sum(y_true ** 2)
    return 1 - num / den


def save_predictions(meta, split_mask, y_true, y_pred, model_name):
    Path("results").mkdir(exist_ok=True)
    df = meta[split_mask].copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df[["date", "symbol", "split", "y_true", "y_pred"]].to_csv(
        f"results/{model_name}_predictions.csv", index=False
    )


# ---------------------------------------------------------------------------
# Model 1 - OLS-3
# ---------------------------------------------------------------------------

def run_ols3(X_tr, y_tr, X_va, y_va, X_te, y_te, meta,
             feature_names: list[str]) -> dict:
    from sklearn.linear_model import LinearRegression

    ols_features = ["mom12m", "mvel1", "reversal"]
    col_idx = [feature_names.index(f) for f in ols_features]
    print(f"[OLS-3] Features used: {ols_features}")

    t0 = time.time()
    print("[OLS-3] Training...", end=" ", flush=True)
    model = LinearRegression()
    model.fit(X_tr[:, col_idx], y_tr)
    elapsed = time.time() - t0
    print(f"done ({elapsed:.1f}s)")

    va_pred = model.predict(X_va[:, col_idx])
    te_pred = model.predict(X_te[:, col_idx])

    va_r2 = r2_oos(y_va, va_pred)
    te_r2 = r2_oos(y_te, te_pred)

    print(f"[OLS-3] Val  R2_oos = {va_r2:.4%}")
    print(f"[OLS-3] Test R2_oos = {te_r2:.4%}")

    te_mask = meta["split"] == "test"
    save_predictions(meta, te_mask, y_te, te_pred, "ols3")

    return {"val": va_r2, "test": te_r2, "runtime": elapsed}


# ---------------------------------------------------------------------------
# Model 2 - ElasticNet
# ---------------------------------------------------------------------------

def run_enet(X_tr, y_tr, X_va, y_va, X_te, y_te, meta) -> dict:
    from sklearn.linear_model import ElasticNet

    alphas    = [0.0001, 0.001, 0.01, 0.1]
    l1_ratios = [0.1, 0.5, 0.9, 1.0]
    n_combos  = len(alphas) * len(l1_ratios)

    print(f"[ENet] Tuning {n_combos} combinations on val set...")

    best_val_r2  = -np.inf
    best_alpha   = None
    best_l1      = None

    for alpha in alphas:
        for l1 in l1_ratios:
            m = ElasticNet(alpha=alpha, l1_ratio=l1,
                           max_iter=10000, random_state=42)
            m.fit(X_tr, y_tr)
            vr2 = r2_oos(y_va, m.predict(X_va))
            if vr2 > best_val_r2:
                best_val_r2 = vr2
                best_alpha  = alpha
                best_l1     = l1

    print(f"[ENet] Best params: alpha={best_alpha}, l1_ratio={best_l1}")
    print(f"[ENet] Best val R2_oos = {best_val_r2:.4%}")

    t0 = time.time()
    best_model = ElasticNet(alpha=best_alpha, l1_ratio=best_l1,
                            max_iter=10000, random_state=42)
    best_model.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    n_nonzero = int(np.sum(best_model.coef_ != 0))
    print(f"[ENet] Non-zero features: {n_nonzero} / {X_tr.shape[1]}")

    va_pred = best_model.predict(X_va)
    te_pred = best_model.predict(X_te)
    te_r2   = r2_oos(y_te, te_pred)

    print(f"[ENet] Test R2_oos = {te_r2:.4%}")

    te_mask = meta["split"] == "test"
    save_predictions(meta, te_mask, y_te, te_pred, "enet")

    return {"val": best_val_r2, "test": te_r2, "runtime": elapsed}


# ---------------------------------------------------------------------------
# Model 3 - PCR
# ---------------------------------------------------------------------------

def run_pcr(X_tr, y_tr, X_va, y_va, X_te, y_te, meta) -> dict:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression

    candidates = [5, 10, 20, 30, 40]
    print(f"[PCR] Tuning n_components in {candidates}...")

    best_val_r2 = -np.inf
    best_n      = None

    for n in candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=n, random_state=42)),
            ("lr",     LinearRegression()),
        ])
        pipe.fit(X_tr, y_tr)
        vr2 = r2_oos(y_va, pipe.predict(X_va))
        if vr2 > best_val_r2:
            best_val_r2 = vr2
            best_n      = n

    print(f"[PCR] Best n_components = {best_n}")
    print(f"[PCR] Val  R2_oos = {best_val_r2:.4%}")

    t0 = time.time()
    best_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=best_n, random_state=42)),
        ("lr",     LinearRegression()),
    ])
    best_pipe.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    var_exp = best_pipe["pca"].explained_variance_ratio_.sum()
    print(f"[PCR] Variance explained by best PCA: {var_exp:.4%}")

    te_pred = best_pipe.predict(X_te)
    te_r2   = r2_oos(y_te, te_pred)
    print(f"[PCR] Test R2_oos = {te_r2:.4%}")

    te_mask = meta["split"] == "test"
    save_predictions(meta, te_mask, y_te, te_pred, "pcr")

    return {"val": best_val_r2, "test": te_r2, "runtime": elapsed}


# ---------------------------------------------------------------------------
# Model 4 - PLS
# ---------------------------------------------------------------------------

def run_pls(X_tr, y_tr, X_va, y_va, X_te, y_te, meta) -> dict:
    from sklearn.cross_decomposition import PLSRegression

    candidates = [1, 2, 3, 5, 8]
    print(f"[PLS] Tuning n_components in {candidates}...")

    best_val_r2 = -np.inf
    best_n      = None

    for n in candidates:
        m = PLSRegression(n_components=n, scale=True)
        m.fit(X_tr, y_tr)
        va_pred = m.predict(X_va).squeeze()
        vr2 = r2_oos(y_va, va_pred)
        if vr2 > best_val_r2:
            best_val_r2 = vr2
            best_n      = n

    print(f"[PLS] Best n_components = {best_n}")
    print(f"[PLS] Val  R2_oos = {best_val_r2:.4%}")

    t0 = time.time()
    best_model = PLSRegression(n_components=best_n, scale=True)
    best_model.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    te_pred = best_model.predict(X_te).squeeze()
    te_r2   = r2_oos(y_te, te_pred)
    print(f"[PLS] Test R2_oos = {te_r2:.4%}")

    te_mask = meta["split"] == "test"
    save_predictions(meta, te_mask, y_te, te_pred, "pls")

    return {"val": best_val_r2, "test": te_r2, "runtime": elapsed}


# ---------------------------------------------------------------------------
# Checkpoint gates (exact from spec, ASCII-only output)
# ---------------------------------------------------------------------------

def module2_checkpoint(results: dict):
    gates = []

    # Gate 1: All 4 CSVs exist
    for name in ["ols3", "enet", "pcr", "pls"]:
        path = Path(f"results/{name}_predictions.csv")
        ok = path.exists()
        gates.append(("CSV exists: " + name, ok))

    # Gate 2: No NaN in any prediction CSV
    for name in ["ols3", "enet", "pcr", "pls"]:
        df = pd.read_csv(f"results/{name}_predictions.csv")
        ok = df["y_pred"].isna().sum() == 0
        gates.append(("No NaN in y_pred: " + name, ok))

    # Gate 3: R2_oos values are in sane range (-2% to +2%)
    for name, r2 in results.items():
        ok = -0.02 <= r2 <= 0.02
        gates.append((f"R2 sane range: {name} ({r2:.4%})", ok))

    ols  = results["ols3"]
    enet = results["enet"]
    pcr  = results["pcr"]
    pls  = results["pls"]

    print("\n=== MODULE 2 CHECKPOINT GATES ===")
    all_passed = True
    for label, ok in gates:
        status = "[PASS]" if ok else "[FAIL]"
        print(f"  {status}  {label}")
        if not ok:
            all_passed = False

    print(f"\n  Ordering: ENet>=OLS3 = {'YES' if enet >= ols  else 'NO (warn)'}")
    print(f"  Ordering: PCR>=ENet  = {'YES' if pcr  >= enet else 'NO (warn)'}")
    print(f"  Ordering: PLS>=ENet  = {'YES' if pls  >= enet else 'NO (warn)'}")

    if all_passed:
        print("""
  ============================================
   MODULE 2 PASSED -- report these numbers:
   OLS-3 test R2 = {ols:.4%}
   ENet  test R2 = {enet:.4%}
   PCR   test R2 = {pcr:.4%}
   PLS   test R2 = {pls:.4%}
   Then ask for the Module 3 prompt.
  ============================================
        """.format(ols=ols, enet=enet, pcr=pcr, pls=pls))
    else:
        print("""
  ======================================
   MODULE 2 FAILED -- fix FAIL gates
   before asking for Module 3 prompt.
  ======================================
        """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print(" GKX India - Module 2: Linear Models")
    print("=" * 60)

    # Load data
    print("Loading data...", end=" ", flush=True)
    X_tr, y_tr, X_va, y_va, X_te, y_te, meta = load_splits()
    feature_names = pd.read_csv(
        "data/processed/feature_names.csv", header=None
    )[0].tolist()
    print(f"done  (train={len(y_tr)}, val={len(y_va)}, test={len(y_te)})")
    print()

    # OLS-3
    t_total = time.time()
    r_ols3 = run_ols3(X_tr, y_tr, X_va, y_va, X_te, y_te, meta, feature_names)
    print()

    # ElasticNet
    r_enet = run_enet(X_tr, y_tr, X_va, y_va, X_te, y_te, meta)
    print()

    # PCR
    r_pcr = run_pcr(X_tr, y_tr, X_va, y_va, X_te, y_te, meta)
    print()

    # PLS
    r_pls = run_pls(X_tr, y_tr, X_va, y_va, X_te, y_te, meta)
    print()

    # Results table (ASCII borders - safe on Windows cp1252)
    def fmt_r2(v):
        sign = "+" if v >= 0 else ""
        return f"{sign}{v:.4%}"

    def fmt_rt(v):
        return f"{v:.1f}s"

    print("=" * 60)
    print(" MODULE 2 -- LINEAR MODELS RESULTS")
    print("=" * 60)
    header = f"  {'Model':<10} {'Val R2_oos':>14} {'Test R2_oos':>14} {'Runtime':>10}"
    sep    = "  " + "-" * (len(header) - 2)
    print(header)
    print(sep)
    for label, res in [("OLS-3", r_ols3), ("ENet", r_enet),
                        ("PCR",   r_pcr),  ("PLS", r_pls)]:
        print(f"  {label:<10} {fmt_r2(res['val']):>14} "
              f"{fmt_r2(res['test']):>14} {fmt_rt(res['runtime']):>10}")
    print(sep)
    print()
    print("  Paper targets (US data -- directional match is enough):")
    print("    OLS-3 : +0.16%   ENet : +0.11%")
    print("    PCR   : +0.27%   PLS  : +0.26%")
    print()

    ols  = r_ols3["test"]
    enet = r_enet["test"]
    pcr  = r_pcr["test"]
    pls  = r_pls["test"]

    print("  Ordering check (critical -- must hold):")
    print(f"    ENet >= OLS-3 ?  {'YES' if enet >= ols  else 'NO'}")
    print(f"    PCR  >= ENet  ?  {'YES' if pcr  >= enet else 'NO'}")
    print(f"    PLS  >= ENet  ?  {'YES' if pls  >= enet else 'NO'}")
    print()

    # Checkpoint gates
    results = {"ols3": ols, "enet": enet, "pcr": pcr, "pls": pls}
    module2_checkpoint(results)


if __name__ == "__main__":
    main()
