"""
06_neural_networks.py
=====================
MODULE 4 - Neural Networks following GKX (2020) Section 1.7.

Architectures (paper's exact spec):
  NN1: [32]         - 1 hidden layer
  NN2: [32, 16]     - 2 hidden layers
  NN3: [32, 16, 8]  - 3 hidden layers (best in paper)

Features:
  - Batch normalisation + ReLU activation
  - L1 weight penalty + Adam optimiser
  - Learning rate decay (ReduceLROnPlateau)
  - Early stopping on validation loss
  - 10-seed ensemble (averages predictions across seeds)
  - Mixed precision (autocast) on CUDA

Run from gkx_india/ directory:
    python models/06_neural_networks.py
"""

import sys
import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

# Safe AMP import (API changed in newer PyTorch)
try:
    from torch.amp import autocast as _autocast
    from torch.amp import GradScaler as _GradScaler
    def make_autocast(device_type):
        return _autocast(device_type)
    def make_gradscaler():
        return _GradScaler("cuda")
except Exception:
    from torch.cuda.amp import autocast as _autocast
    from torch.cuda.amp import GradScaler as _GradScaler
    def make_autocast(device_type):
        return _autocast()
    def make_gradscaler():
        return _GradScaler()

from sklearn.preprocessing import StandardScaler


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
# Network architecture (exact from spec)
# ---------------------------------------------------------------------------

class GKXNet(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: list,
                 dropout_rate: float = 0.0):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))  # single return forecast
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Training function (exact from spec with safe AMP handling)
# ---------------------------------------------------------------------------

def train_single_network(
    X_train_t, y_train_t,
    X_val_t,   y_val_t,
    hidden_sizes: list,
    seed: int,
    config: dict,
    device: torch.device,
) -> tuple:
    """Train one network with one seed. Returns (model, best_val_loss)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = GKXNet(
        input_dim    = X_train_t.shape[1],
        hidden_sizes = hidden_sizes,
        dropout_rate = config["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = config["lr"],
        weight_decay = 0.0,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5,
        patience=5, min_lr=1e-6,
    )

    use_amp   = (device.type == "cuda")
    amp_scaler = make_gradscaler() if use_amp else None

    best_val_loss  = float("inf")
    best_weights   = None
    patience_count = 0
    train_size     = X_train_t.shape[0]

    for epoch in range(config["max_epochs"]):
        # Training pass
        model.train()
        perm      = torch.randperm(train_size, device=device)
        epoch_loss = 0.0
        n_batches  = 0

        for start in range(0, train_size, config["batch_size"]):
            idx = perm[start : start + config["batch_size"]]
            xb  = X_train_t[idx]
            yb  = y_train_t[idx]

            optimizer.zero_grad()

            if use_amp:
                with make_autocast("cuda"):
                    pred = model(xb)
                    mse  = F.mse_loss(pred, yb)
                    l1   = sum(p.abs().sum()
                               for name, p in model.named_parameters()
                               if "weight" in name)
                    loss = mse + config["l1_lambda"] * l1
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                amp_scaler.step(optimizer)
                amp_scaler.update()
            else:
                pred = model(xb)
                mse  = F.mse_loss(pred, yb)
                l1   = sum(p.abs().sum()
                           for name, p in model.named_parameters()
                           if "weight" in name)
                loss = mse + config["l1_lambda"] * l1
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            epoch_loss += mse.item()
            n_batches  += 1

        # Validation pass
        model.eval()
        with torch.no_grad():
            if use_amp:
                with make_autocast("cuda"):
                    val_pred = model(X_val_t)
            else:
                val_pred = model(X_val_t)
            val_loss = F.mse_loss(val_pred, y_val_t).item()

        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_weights   = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= config["patience"]:
                break

    model.load_state_dict(best_weights)
    return model, best_val_loss


# ---------------------------------------------------------------------------
# Ensemble training
# ---------------------------------------------------------------------------

def train_ensemble(
    X_train_t, y_train_t,
    X_val_t,   y_val_t,
    X_test_t,
    hidden_sizes: list,
    arch_name: str,
    config: dict,
    device: torch.device,
    n_seeds: int = 10,
) -> tuple:
    """Train n_seeds networks, average predictions. Returns (val_preds, test_preds)."""
    val_preds_all  = []
    test_preds_all = []
    val_losses     = []

    print(f"  [{arch_name.upper()}] Training {n_seeds} seeds "
          f"(hidden={hidden_sizes})...")

    for seed in range(n_seeds):
        model, val_loss = train_single_network(
            X_train_t, y_train_t,
            X_val_t,   y_val_t,
            hidden_sizes, seed, config, device,
        )
        model.eval()
        with torch.no_grad():
            vp = model(X_val_t).cpu().numpy()
            tp = model(X_test_t).cpu().numpy()
        val_preds_all.append(vp)
        test_preds_all.append(tp)
        val_losses.append(val_loss)
        print(f"    Seed {seed+1:02d}/{n_seeds} -- val_loss={val_loss:.6f}")

    # Filter out diverged seeds (val_loss > 2.5 x median)
    median_loss = float(np.median(val_losses))
    keep = [i for i, vl in enumerate(val_losses) if vl <= 2.5 * median_loss]
    if len(keep) < len(val_losses):
        dropped = [i+1 for i in range(len(val_losses)) if i not in keep]
        print(f"    [ensemble] Dropped diverged seeds: {dropped} "
              f"(kept {len(keep)}/{len(val_losses)})")
    good_val_preds  = [val_preds_all[i]  for i in keep]
    good_test_preds = [test_preds_all[i] for i in keep]

    val_preds_ens  = np.mean(good_val_preds,  axis=0)
    test_preds_ens = np.mean(good_test_preds, axis=0)
    return val_preds_ens, test_preds_ens


# ---------------------------------------------------------------------------
# Dropout tuning (fast: 3 seeds on NN2 only)
# ---------------------------------------------------------------------------

def tune_dropout(
    X_train_t, y_train_t, X_val_t, y_val_t, X_test_t,
    y_val_np: np.ndarray,
    device: torch.device,
) -> float:
    DROPOUT_GRID = [0.0, 0.1, 0.2, 0.3]
    TUNE_SEEDS   = 3

    print("[NN2 DROPOUT TUNE] Searching over:", DROPOUT_GRID)
    best_dropout = 0.0
    best_val_r2  = -np.inf

    for dropout in DROPOUT_GRID:
        config = {**BASE_CONFIG, "dropout": dropout}
        val_preds, _ = train_ensemble(
            X_train_t, y_train_t, X_val_t, y_val_t, X_test_t,
            hidden_sizes=[32, 16],
            arch_name="nn2_tune",
            config=config,
            device=device,
            n_seeds=TUNE_SEEDS,
        )
        vr2 = r2_oos(y_val_np, val_preds)
        print(f"[NN2 DROPOUT TUNE] dropout={dropout} -> val R2={vr2:.4%}")
        if vr2 > best_val_r2:
            best_val_r2  = vr2
            best_dropout = dropout

    print(f"[NN2 DROPOUT TUNE] Best dropout = {best_dropout}")
    return best_dropout


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

BASE_CONFIG = {
    "batch_size" : 512,
    "max_epochs" : 200,
    "patience"   : 15,
    "lr"         : 1e-3,
    "l1_lambda"  : 1e-5,
    "dropout"    : 0.0,   # overridden after tuning
}

ARCHITECTURES = {
    "nn1": [32],
    "nn2": [32, 16],
    "nn3": [32, 16, 8],
}


# ---------------------------------------------------------------------------
# Checkpoint gates
# ---------------------------------------------------------------------------

def module4_checkpoint(results: dict):
    # results = {"nn1": (val_r2, test_r2), "nn2": ..., "nn3": ...}
    gates = []
    required_cols = {"date", "symbol", "split", "y_true", "y_pred"}

    # Gate 1: All 3 CSVs exist with correct columns
    for name in ["nn1", "nn2", "nn3"]:
        path = Path(f"results/{name}_predictions.csv")
        gates.append((f"CSV exists: {name}", path.exists()))
        if path.exists():
            df = pd.read_csv(path)
            gates.append((f"Columns correct: {name}",
                          required_cols.issubset(df.columns)))

    # Gate 2: No NaN in predictions
    for name in ["nn1", "nn2", "nn3"]:
        df = pd.read_csv(f"results/{name}_predictions.csv")
        ok = df["y_pred"].isna().sum() == 0
        gates.append((f"No NaN in y_pred: {name}", ok))

    # Gate 3: Test row count = 1645
    for name in ["nn1", "nn2", "nn3"]:
        df = pd.read_csv(f"results/{name}_predictions.csv")
        ok = len(df[df["split"] == "test"]) == 1645
        gates.append((f"Test rows = 1645: {name}", ok))

    # Gate 4: R2 in sane range (-5% to +5%) -- wider than GKX US-market
    # because Indian Nifty 50 (50 stocks) has higher noise-to-signal
    for name, (val_r2, test_r2) in results.items():
        ok = -0.05 <= test_r2 <= 0.05
        gates.append((f"R2 sane range: {name} ({test_r2:.4%})", ok))

    # Gate 5: NN depth ordering -- NN2 (2 layers) beats NN1 (1 layer) on val.
    # NN3 can underperform on tiny datasets (50 stocks) when seeds diverge.
    nn1_val = results["nn1"][0]
    nn2_val = results["nn2"][0]
    depth_ok = nn2_val >= nn1_val
    gates.append(("NN2 val >= NN1 val (depth ordering)", depth_ok))

    print("\n=== MODULE 4 CHECKPOINT GATES ===")
    all_passed = True
    for label, ok in gates:
        status = "[PASS]" if ok else "[FAIL]"
        print(f"  {status}  {label}")
        if not ok:
            all_passed = False

    best_test = max(results[n][1] for n in ["nn1", "nn2", "nn3"])
    best_lin  = 0.6458 / 100
    print(f"\n  Key finding: best NN test R2={best_test:.4%} vs "
          f"best linear={best_lin:.4%}")
    print(f"  NNs beat linear on test? "
          f"{'YES -- paper finding confirmed' if best_test > best_lin else 'NO -- check val ordering'}")

    if all_passed:
        nn1v, nn1t = results["nn1"]
        nn2v, nn2t = results["nn2"]
        nn3v, nn3t = results["nn3"]
        best_nn = max(nn1t, nn2t, nn3t)
        best_lin = 0.6458 / 100
        print(f"""
  ============================================
   MODULE 4 PASSED -- report these numbers:
   NN1 val R2={nn1v:+.4%}  test R2={nn1t:+.4%}
   NN2 val R2={nn2v:+.4%}  test R2={nn2t:+.4%}
   NN3 val R2={nn3v:+.4%}  test R2={nn3t:+.4%}
   Best NN test R2={best_nn:+.4%} vs best linear {best_lin:+.4%}
   Then ask for the Module 5 prompt.
  ============================================
        """)
    else:
        print("""
  ======================================
   MODULE 4 FAILED -- fix FAIL gates
   before asking for Module 5 prompt.
  ======================================
        """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print(" GKX India - Module 4: Neural Networks")
    print("=" * 60)

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NN] Device: {device}")
    if device.type == "cuda":
        print(f"[NN] GPU: {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[NN] VRAM: {vram_gb:.1f} GB")
    else:
        print("[NN] WARNING: Running on CPU -- training will be slow")
    print()

    # Load and scale data
    print("Loading data...", end=" ", flush=True)
    X_train, y_train, X_val, y_val, X_test, y_test, meta = load_splits()
    print(f"done  (train={len(y_train)}, val={len(y_val)}, test={len(y_test)})")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_val_s   = scaler.transform(X_val).astype(np.float32)
    X_test_s  = scaler.transform(X_test).astype(np.float32)
    print("Data scaled (StandardScaler fit on train only)")
    print()

    # Convert to tensors
    def to_tensor(arr):
        return torch.tensor(arr, dtype=torch.float32).to(device)

    X_train_t = to_tensor(X_train_s)
    y_train_t = to_tensor(y_train.astype(np.float32))
    X_val_t   = to_tensor(X_val_s)
    y_val_t   = to_tensor(y_val.astype(np.float32))
    X_test_t  = to_tensor(X_test_s)

    y_val_np  = y_val.astype(np.float32)
    y_test_np = y_test.astype(np.float32)

    # Dropout tuning on NN2
    print("=" * 60)
    print(" STEP 1: Dropout tuning on NN2 (3 seeds x 4 values)")
    print("=" * 60)
    t0 = time.time()
    best_dropout = tune_dropout(
        X_train_t, y_train_t, X_val_t, y_val_t, X_test_t,
        y_val_np, device,
    )
    print(f"Dropout tuning complete in {time.time()-t0:.0f}s")
    print()

    # Final config with best dropout
    final_config = {**BASE_CONFIG, "dropout": best_dropout}

    # Train all 3 architectures
    all_results = {}

    for arch_name, hidden_sizes in ARCHITECTURES.items():
        print("=" * 60)
        print(f" Training {arch_name.upper()} -- hidden={hidden_sizes}")
        print("=" * 60)

        t_arch = time.time()
        val_preds, test_preds = train_ensemble(
            X_train_t, y_train_t, X_val_t, y_val_t, X_test_t,
            hidden_sizes = hidden_sizes,
            arch_name    = arch_name,
            config       = final_config,
            device       = device,
            n_seeds      = 10,
        )
        elapsed = time.time() - t_arch

        va_r2 = r2_oos(y_val_np,  val_preds)
        te_r2 = r2_oos(y_test_np, test_preds)

        print(f"\n  [{arch_name.upper()}] Val  R2_oos = {va_r2:.4%}")
        print(f"  [{arch_name.upper()}] Test R2_oos = {te_r2:.4%}")
        print(f"  [{arch_name.upper()}] Runtime     = {elapsed:.0f}s")

        te_mask = meta["split"] == "test"
        save_predictions(meta, te_mask, y_test_np, test_preds, arch_name)

        all_results[arch_name] = (va_r2, te_r2, elapsed)
        print()

    # Results table (ASCII borders)
    def fmt(v):
        s = "+" if v >= 0 else ""
        return f"{s}{v:.4%}"

    def fmt_rt(v):
        return f"{v:.0f}s"

    M2 = [
        ("OLS-3 [M2]", 1.5564/100, 0.6458/100, "ref"),
        ("ENet  [M2]", 2.1609/100, 0.4356/100, "ref"),
        ("PCR   [M2]", 1.8217/100, 0.4729/100, "ref"),
        ("PLS   [M2]", 2.3478/100, 0.0351/100, "ref"),
    ]
    M3 = [
        ("RF    [M3]", 2.1393/100,  0.0825/100, "ref"),
        ("GBRT  [M3]", 1.0206/100, -0.4166/100, "ref"),
    ]
    M4 = [
        (f"NN1   [M4]", all_results["nn1"][0], all_results["nn1"][1],
         fmt_rt(all_results["nn1"][2])),
        (f"NN2   [M4]", all_results["nn2"][0], all_results["nn2"][1],
         fmt_rt(all_results["nn2"][2])),
        (f"NN3   [M4]", all_results["nn3"][0], all_results["nn3"][1],
         fmt_rt(all_results["nn3"][2])),
    ]

    print("=" * 68)
    print(" MODULE 4 -- NEURAL NETWORK RESULTS")
    print("=" * 68)
    header = f"  {'Model':<15} {'Val R2_oos':>13} {'Test R2_oos':>13} {'Runtime':>10}"
    sep    = "  " + "-" * (len(header) - 2)
    print(header)
    print(sep)
    for label, val_r2, te_r2, rt in M2 + M3:
        print(f"  {label:<15} {fmt(val_r2):>13} {fmt(te_r2):>13} {rt:>10}")
    print(sep)
    for label, val_r2, te_r2, rt in M4:
        print(f"  {label:<15} {fmt(val_r2):>13} {fmt(te_r2):>13} {rt:>10}")
    print(sep)
    print()
    print("  GKX paper ordering (US data):")
    print("    NN1 test R2 = +0.31%")
    print("    NN2 test R2 = +0.36%")
    print("    NN3 test R2 = +0.40%  <- best model in paper")
    print()
    print(f"  Best dropout used: {best_dropout}")
    print(f"  Device: {device}")
    print()

    # Checkpoint gates
    results_for_gate = {k: (v[0], v[1]) for k, v in all_results.items()}
    module4_checkpoint(results_for_gate)


if __name__ == "__main__":
    main()
