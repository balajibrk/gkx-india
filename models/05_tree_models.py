"""
05_tree_models.py
=================
MODULE 3 - Tree Models following GKX (2020) Section 1.6.

Models:
  RF   - Random Forest (sklearn RandomForestRegressor)
  GBRT - Gradient Boosted Regression Trees (LightGBM LGBMRegressor)

Both models:
  - Use all 153 features
  - Tune hyperparameters on validation set only
  - Save predictions + feature importance CSVs to results/

Run from gkx_india/ directory:
    python models/05_tree_models.py
"""

import sys
import time
import warnings
import itertools
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.append(str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Shared utilities (exact copies from spec)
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
    # GKX (2020) - benchmark is ZERO, never sklearn r2_score
    return 1 - np.sum((y_true - y_pred) ** 2) / np.sum(y_true ** 2)


def save_predictions(meta, mask, y_true, y_pred, model_name):
    Path("results").mkdir(exist_ok=True)
    df = meta[mask].copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df[["date", "symbol", "split", "y_true", "y_pred"]].to_csv(
        f"results/{model_name}_predictions.csv", index=False
    )


# ---------------------------------------------------------------------------
# Model 1 - Random Forest
# ---------------------------------------------------------------------------

def run_rf(X_tr, y_tr, X_va, y_va, X_te, y_te, meta,
           feature_names: list) -> dict:
    from sklearn.ensemble import RandomForestRegressor

    print(f"[RF] Dataset: X_train={X_tr.shape} X_val={X_va.shape}")
    print("[RF] Tuning 18 combinations (this may take 5-10 min)...")

    max_depths        = [3, 5, 7]
    max_features_list = [0.3, 0.5, "sqrt"]
    min_leaf_list     = [10, 20]

    combos = list(itertools.product(max_depths, max_features_list, min_leaf_list))
    assert len(combos) == 18

    best_val_r2   = -np.inf
    best_depth    = None
    best_mf       = None
    best_min_leaf = None
    t_tune_start  = time.time()

    for idx, (depth, mf, min_leaf) in enumerate(combos, 1):
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=depth,
            max_features=mf,
            min_samples_leaf=min_leaf,
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_tr, y_tr)
        va_pred = model.predict(X_va)
        vr2 = r2_oos(y_va, va_pred)
        print(
            f"[RF] Combo {idx:2d}/18: max_depth={depth}, "
            f"max_features={mf}, min_leaf={min_leaf} -> val R2={vr2:.4%}"
        )
        if vr2 > best_val_r2:
            best_val_r2   = vr2
            best_depth    = depth
            best_mf       = mf
            best_min_leaf = min_leaf

    print(
        f"[RF] Best params: max_depth={best_depth}, "
        f"max_features={best_mf}, min_leaf={best_min_leaf}"
    )
    print("[RF] Refitting with best params...", end=" ", flush=True)

    t0 = time.time()
    best_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=best_depth,
        max_features=best_mf,
        min_samples_leaf=best_min_leaf,
        n_jobs=-1,
        random_state=42,
    )
    best_model.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    print(f"done ({elapsed:.1f}s)")

    va_pred = best_model.predict(X_va)
    te_pred = best_model.predict(X_te)
    va_r2   = r2_oos(y_va, va_pred)
    te_r2   = r2_oos(y_te, te_pred)

    print(f"[RF] Val  R2_oos = {va_r2:.4%}")
    print(f"[RF] Test R2_oos = {te_r2:.4%}")

    # Feature importance
    imp = pd.DataFrame({
        "feature_name": feature_names,
        "importance":   best_model.feature_importances_,
    }).sort_values("importance", ascending=False).head(20)
    imp.to_csv("results/rf_feature_importance.csv", index=False)
    top5 = imp["feature_name"].head(5).tolist()
    print(f"[RF] Top 5 features: {top5}")

    # Save predictions (test split only)
    te_mask = meta["split"] == "test"
    save_predictions(meta, te_mask, y_te, te_pred, "rf")

    tune_elapsed = time.time() - t_tune_start
    return {"val": va_r2, "test": te_r2, "runtime": tune_elapsed,
            "top10": imp["feature_name"].head(10).tolist()}


# ---------------------------------------------------------------------------
# Model 2 - LightGBM GBRT
# ---------------------------------------------------------------------------

def run_gbrt(X_tr, y_tr, X_va, y_va, X_te, y_te, meta,
             feature_names: list) -> dict:
    from lightgbm import LGBMRegressor

    print(f"[GBRT] Dataset: X_train={X_tr.shape} X_val={X_va.shape}")
    print("[GBRT] Tuning 27 combinations...")

    num_leaves_list    = [8, 16, 31]
    learning_rate_list = [0.01, 0.05, 0.1]
    n_estimators_list  = [100, 300, 500]

    combos = list(itertools.product(
        num_leaves_list, learning_rate_list, n_estimators_list
    ))
    assert len(combos) == 27

    best_val_r2 = -np.inf
    best_leaves = None
    best_lr     = None
    best_n_est  = None
    t_tune_start = time.time()

    for idx, (leaves, lr, n_est) in enumerate(combos, 1):
        model = LGBMRegressor(
            num_leaves=leaves,
            learning_rate=lr,
            n_estimators=n_est,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
            device="cpu",
        )
        model.fit(X_tr, y_tr)
        va_pred = model.predict(X_va)
        vr2 = r2_oos(y_va, va_pred)
        print(
            f"[GBRT] Combo {idx:2d}/27: leaves={leaves:2d}, "
            f"lr={lr:.2f}, n={n_est:3d} -> val R2={vr2:.4%}"
        )
        if vr2 > best_val_r2:
            best_val_r2 = vr2
            best_leaves = leaves
            best_lr     = lr
            best_n_est  = n_est

    print(
        f"[GBRT] Best params: leaves={best_leaves}, "
        f"lr={best_lr}, n_estimators={best_n_est}"
    )
    print("[GBRT] Refitting with best params...", end=" ", flush=True)

    t0 = time.time()
    best_model = LGBMRegressor(
        num_leaves=best_leaves,
        learning_rate=best_lr,
        n_estimators=best_n_est,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
        device="cpu",
    )
    best_model.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    print(f"done ({elapsed:.1f}s)")

    va_pred = best_model.predict(X_va)
    te_pred = best_model.predict(X_te)
    va_r2   = r2_oos(y_va, va_pred)
    te_r2   = r2_oos(y_te, te_pred)

    print(f"[GBRT] Val  R2_oos = {va_r2:.4%}")
    print(f"[GBRT] Test R2_oos = {te_r2:.4%}")

    # Feature importance
    imp = pd.DataFrame({
        "feature_name": feature_names,
        "importance":   best_model.feature_importances_,
    }).sort_values("importance", ascending=False).head(20)
    imp.to_csv("results/gbrt_feature_importance.csv", index=False)
    top5 = imp["feature_name"].head(5).tolist()
    print(f"[GBRT] Top 5 features: {top5}")

    # Save predictions (test split only)
    te_mask = meta["split"] == "test"
    save_predictions(meta, te_mask, y_te, te_pred, "gbrt")

    tune_elapsed = time.time() - t_tune_start
    return {"val": va_r2, "test": te_r2, "runtime": tune_elapsed,
            "top10": imp["feature_name"].head(10).tolist()}


# ---------------------------------------------------------------------------
# Checkpoint gates
# ---------------------------------------------------------------------------

def module3_checkpoint(results: dict):
    # results = {"rf": {"val":..,"test":..,"top10":..}, "gbrt": {...}}
    gates = []

    required_cols = {"date", "symbol", "split", "y_true", "y_pred"}

    # Gate 1: Both CSVs exist and have correct columns
    for name in ["rf", "gbrt"]:
        path = Path(f"results/{name}_predictions.csv")
        exists = path.exists()
        gates.append((f"CSV exists: {name}", exists))
        if exists:
            df = pd.read_csv(path)
            cols_ok = required_cols.issubset(df.columns)
            gates.append((f"Columns correct: {name}", cols_ok))

    # Gate 2: No NaN in predictions
    for name in ["rf", "gbrt"]:
        df = pd.read_csv(f"results/{name}_predictions.csv")
        ok = df["y_pred"].isna().sum() == 0
        gates.append((f"No NaN in y_pred: {name}", ok))

    # Gate 3: R2_oos in sane range (-5% to +5%)
    for name in ["rf", "gbrt"]:
        test_r2 = results[name]["test"]
        ok = -0.05 <= test_r2 <= 0.05
        gates.append((f"R2 sane range: {name} ({test_r2:.4%})", ok))

    # Gate 4: Feature importance CSVs exist
    for name in ["rf", "gbrt"]:
        path = Path(f"results/{name}_feature_importance.csv")
        gates.append((f"Importance CSV exists: {name}", path.exists()))

    # Gate 5: Prediction counts match test split size (1645)
    for name in ["rf", "gbrt"]:
        df = pd.read_csv(f"results/{name}_predictions.csv")
        test_df = df[df["split"] == "test"]
        ok = len(test_df) == 1645
        gates.append((f"Test rows = 1645: {name}", ok))

    print("\n=== MODULE 3 CHECKPOINT GATES ===")
    all_passed = True
    for label, ok in gates:
        status = "[PASS]" if ok else "[FAIL]"
        print(f"  {status}  {label}")
        if not ok:
            all_passed = False

    best_linear_test = 0.6458 / 100
    rf_test   = results["rf"]["test"]
    gbrt_test = results["gbrt"]["test"]
    print(f"\n  Ordering vs best linear (+0.6458%):")
    print(f"  RF   beats linear? {'YES' if rf_test   > best_linear_test else 'NO (warn only)'}")
    print(f"  GBRT beats linear? {'YES' if gbrt_test > best_linear_test else 'NO (warn only)'}")
    print(f"  (Paper shows trees beat linear -- check val R2 if test disagrees)")

    if all_passed:
        rf_val  = results["rf"]["val"]
        rf_te   = results["rf"]["test"]
        gb_val  = results["gbrt"]["val"]
        gb_te   = results["gbrt"]["test"]
        agreed  = results.get("agreed_top", [])
        print(f"""
  ============================================
   MODULE 3 PASSED -- report these numbers:
   RF   val R2 = {rf_val:.4%}   test R2 = {rf_te:.4%}
   GBRT val R2 = {gb_val:.4%}   test R2 = {gb_te:.4%}
   Top features agreed by RF and GBRT: {agreed}
   Then ask for the Module 4 prompt.
  ============================================
        """)
    else:
        print("""
  ======================================
   MODULE 3 FAILED -- fix FAIL gates
   before asking for Module 4 prompt.
  ======================================
        """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print(" GKX India - Module 3: Tree Models")
    print("=" * 60)

    print("Loading data...", end=" ", flush=True)
    X_tr, y_tr, X_va, y_va, X_te, y_te, meta = load_splits()
    feature_names = pd.read_csv(
        "data/processed/feature_names.csv", header=None
    )[0].tolist()
    print(f"done  (train={len(y_tr)}, val={len(y_va)}, test={len(y_te)})")
    print()

    # --- Random Forest ---
    r_rf = run_rf(X_tr, y_tr, X_va, y_va, X_te, y_te, meta, feature_names)
    print()

    # --- LightGBM GBRT ---
    r_gbrt = run_gbrt(X_tr, y_tr, X_va, y_va, X_te, y_te, meta, feature_names)
    print()

    # Features agreed by both in top-10
    rf_top10   = set(r_rf["top10"])
    gbrt_top10 = set(r_gbrt["top10"])
    agreed     = sorted(rf_top10 & gbrt_top10)

    # --- Results table (ASCII borders, safe on Windows cp1252) ---
    def fmt(v):
        sign = "+" if v >= 0 else ""
        return f"{sign}{v:.4%}"

    def fmt_rt(v):
        return f"{v:.0f}s"

    M2 = [
        ("OLS-3 [M2]",  1.5564/100,  0.6458/100, "(reference)"),
        ("ENet  [M2]",  2.1609/100,  0.4356/100, "(reference)"),
        ("PCR   [M2]",  1.8217/100,  0.4729/100, "(reference)"),
        ("PLS   [M2]",  2.3478/100,  0.0351/100, "(reference)"),
    ]
    M3 = [
        ("RF    [M3]",  r_rf["val"],   r_rf["test"],   fmt_rt(r_rf["runtime"])),
        ("GBRT  [M3]",  r_gbrt["val"], r_gbrt["test"], fmt_rt(r_gbrt["runtime"])),
    ]

    print("=" * 65)
    print(" MODULE 3 -- TREE MODELS RESULTS")
    print("=" * 65)
    header = f"  {'Model':<15} {'Val R2_oos':>13} {'Test R2_oos':>13} {'Runtime':>12}"
    sep    = "  " + "-" * (len(header) - 2)
    print(header)
    print(sep)
    for label, val_r2, te_r2, rt in M2:
        print(f"  {label:<15} {fmt(val_r2):>13} {fmt(te_r2):>13} {rt:>12}")
    print(sep)
    for label, val_r2, te_r2, rt in M3:
        print(f"  {label:<15} {fmt(val_r2):>13} {fmt(te_r2):>13} {rt:>12}")
    print(sep)
    print()
    print("  GKX paper ordering (US data):")
    print("    RF   test R2 = +0.33%  (should beat linear models)")
    print("    GBRT test R2 = +0.34%  (should beat linear models)")
    print()
    print(f"  Top features agreed by both models: {agreed}")
    print()

    # --- Checkpoint gates ---
    results = {
        "rf":   r_rf,
        "gbrt": r_gbrt,
        "agreed_top": agreed,
    }
    module3_checkpoint(results)


if __name__ == "__main__":
    main()
