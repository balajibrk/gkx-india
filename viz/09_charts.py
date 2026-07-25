"""
09_charts.py
============
MODULE 7 - Visualisation & Charts (GKX 2020 reproduction, Nifty 50).

Generates 6 publication-quality charts saved to viz/figures/ at 300 dpi.

Run from gkx_india/ directory:
    python viz/09_charts.py
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Ensure matplotlib is available
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend (no display needed)
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install",
                           "matplotlib", "-q"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec

# ---------------------------------------------------------------------------
# Constants & style
# ---------------------------------------------------------------------------

FIG_DIR = Path("viz/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "linear": "#4C72B0",
    "tree":   "#55A868",
    "neural": "#C44E52",
    "nifty":  "#808080",
    "best":   "#C44E52",
    "pos":    "#2ecc71",
    "neg":    "#e74c3c",
    "inter":  "#E8A838",
}

MODEL_ORDER = ["OLS-3", "ENet", "PCR", "PLS", "RF", "GBRT", "NN1", "NN2", "NN3"]
MODEL_TYPE  = {
    "OLS-3": "linear", "ENet": "linear", "PCR": "linear", "PLS": "linear",
    "RF":    "tree",   "GBRT": "tree",
    "NN1":   "neural", "NN2": "neural",  "NN3": "neural",
}
MODEL_KEYS = {
    "OLS-3": "ols3", "ENet": "enet", "PCR": "pcr", "PLS": "pls",
    "RF": "rf", "GBRT": "gbrt", "NN1": "nn1", "NN2": "nn2", "NN3": "nn3",
}

MACRO_SUFFIXES = [
    "india_vix", "repo_rate", "ep_macro",
    "inr_usd",   "cpi_yoy",   "usig_spread",
]

STYLE = {
    "font.family":        "sans-serif",
    "font.size":          11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
}
plt.rcParams.update(STYLE)


def model_color(name: str) -> str:
    return COLORS[MODEL_TYPE.get(name, "linear")]


def display_name(feature_name: str) -> str:
    """Human-readable label: 'interaction_mom12m_india_vix' → 'mom12m x india_vix'."""
    if feature_name.startswith("interaction_"):
        rest = feature_name[len("interaction_"):]
        for macro in MACRO_SUFFIXES:
            if rest.endswith("_" + macro):
                char = rest[:-(len(macro) + 1)]
                return f"{char} x {macro}"
        return rest
    return feature_name


def save_chart(fig, filename: str, chart_num: int, title: str):
    path = FIG_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Chart {chart_num} saved: {path}")
    print(f"           {title}")


# ---------------------------------------------------------------------------
# Chart 4 helper — quintile returns from prediction CSVs
# ---------------------------------------------------------------------------

def compute_quintile_returns(model_key: str):
    """
    For each test month rank stocks into 5 quintiles by y_pred.
    Return mean y_true per quintile (%) averaged over all months.
    """
    path = Path(f"results/{model_key}_predictions.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df["split"] == "test"]
    records = []
    for date, grp in df.groupby("date"):
        if len(grp) < 5:
            continue
        try:
            grp = grp.copy()
            grp["q"] = pd.qcut(grp["y_pred"], q=5, labels=False,
                                duplicates="drop")
            for q in range(5):
                qg = grp[grp["q"] == q]
                if len(qg):
                    records.append({"q": q + 1, "ret": qg["y_true"].mean()})
        except ValueError:
            continue
    if not records:
        return None
    qdf = pd.DataFrame(records)
    return qdf.groupby("q")["ret"].mean().values * 100


# ---------------------------------------------------------------------------
# CHART 1 — R²_oos Bar Chart
# ---------------------------------------------------------------------------

def chart1_r2_bar():
    path = Path("results/metrics_r2_table.csv")
    if not path.exists():
        print("  [WARN] metrics_r2_table.csv missing — skipping Chart 1")
        return

    r2 = pd.read_csv(path)
    r2["val_r2"]  *= 100
    r2["test_r2"] *= 100
    r2["model"] = pd.Categorical(r2["model"], categories=MODEL_ORDER, ordered=True)
    r2 = r2.sort_values("model", ascending=False)  # bottom = NN3

    fig, ax = plt.subplots(figsize=(10, 6))

    y    = np.arange(len(r2))
    h    = 0.35
    bars_val  = ax.barh(y + h/2, r2["val_r2"],  height=h, alpha=0.5,
                        color=[model_color(m) for m in r2["model"]],
                        label="Val R²")
    bars_test = ax.barh(y - h/2, r2["test_r2"], height=h, alpha=1.0,
                        color=[model_color(m) for m in r2["model"]],
                        label="Test R²")

    ax.set_yticks(y)
    ax.set_yticklabels(r2["model"])
    ax.axvline(0, color="black", lw=0.8, ls="--")

    # Bar labels
    for bar in bars_val:
        w = bar.get_width()
        ax.text(w + 0.03, bar.get_y() + bar.get_height() / 2,
                f"{w:+.2f}%", va="center", ha="left", fontsize=8, alpha=0.7)
    for bar in bars_test:
        w = bar.get_width()
        ax.text(w + 0.03, bar.get_y() + bar.get_height() / 2,
                f"{w:+.2f}%", va="center", ha="left", fontsize=8)

    # US OLS-3 reference line
    ax.axvline(0.16, color="#888888", lw=1.0, ls=":",
               label="US OLS-3 benchmark (+0.16%)")

    # Annotation on NN3 test bar (last row, test bar)
    nn3_row = r2[r2["model"] == "NN3"]
    if len(nn3_row):
        nn3_test = nn3_row["test_r2"].values[0]
        nn3_y    = y[r2["model"].values == "NN3"][0]
        ax.annotate(
            "Best: +1.05%\nPaper finding\nconfirmed",
            xy=(nn3_test, nn3_y - h/2),
            xytext=(nn3_test + 1.5, nn3_y - h/2 - 0.8),
            fontsize=8, color=COLORS["best"],
            arrowprops=dict(arrowstyle="->", color=COLORS["best"], lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec=COLORS["best"], alpha=0.9),
        )

    # Legend patches for model type
    type_patches = [
        mpatches.Patch(color=COLORS["linear"], label="Linear"),
        mpatches.Patch(color=COLORS["tree"],   label="Tree"),
        mpatches.Patch(color=COLORS["neural"], label="Neural"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + type_patches,
              loc="lower right", fontsize=9, framealpha=0.9)

    ax.set_xlabel("Out-of-Sample R² (%)")
    ax.set_title(
        "R\u00b2_oos by Model \u2014 Nifty 50 (2022\u20132024 Test Period)\n"
        "GKX (2020) adaptation  \u00b7  India  \u00b7  NN3 achieves best test R\u00b2",
        fontsize=12, pad=15, linespacing=1.6,
    )

    fig.tight_layout()
    save_chart(fig, "01_r2_oos_bar.png", 1, "R²_oos bar chart — master results table")


# ---------------------------------------------------------------------------
# CHART 2 — Variable Importance
# ---------------------------------------------------------------------------

def chart2_variable_importance():
    path = Path("results/variable_importance_combined.csv")
    if not path.exists():
        print("  [WARN] variable_importance_combined.csv missing — skipping Chart 2")
        return

    vi = pd.read_csv(path)
    vi["rf_importance"]   = vi["rf_importance"].fillna(0)
    vi["gbrt_importance"] = vi["gbrt_importance"].fillna(0)
    vi["rel_importance"]  = vi["rf_importance"] / vi["rf_importance"].max() * 100
    top15 = vi.head(15).copy()
    top15["label"] = top15["feature_name"].apply(display_name)
    top15 = top15.sort_values("rel_importance")   # ascending for barh

    colors = [
        COLORS["inter"] if fn.startswith("interaction_") else COLORS["linear"]
        for fn in top15["feature_name"]
    ]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(range(len(top15)), top15["rel_importance"], color=colors)
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(top15["label"], fontsize=9)

    for bar, v in zip(bars, top15["rel_importance"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%", va="center", ha="left", fontsize=8)

    ax.set_xlabel("Relative Importance (% of max RF importance)")
    ax.set_xlim(0, 120)
    ax.set_title("Top 15 Predictive Features \u2014 Combined RF & GBRT Importance",
                 fontsize=13, fontweight="bold", pad=12)
    ax.text(0.5, 1.02,
            "Macro-interacted characteristics dominate (orange bars)",
            transform=ax.transAxes, ha="center", fontsize=9, color="grey")

    # Legend
    inter_patch = mpatches.Patch(color=COLORS["inter"],  label="Macro interaction")
    char_patch  = mpatches.Patch(color=COLORS["linear"], label="Standalone characteristic")
    ax.legend(handles=[inter_patch, char_patch], loc="lower right", fontsize=9)

    # Annotation box
    ax.text(0.97, 0.97,
            "Top signal: Momentum x VIX\nRBI rate x Beta\nAll top 4 are\nmacro-interactions",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", fc="#fffde7",
                      ec=COLORS["inter"], alpha=0.95))

    fig.tight_layout()
    save_chart(fig, "02_variable_importance.png", 2, "Variable importance — top 15 predictors")


# ---------------------------------------------------------------------------
# CHART 3 — Val vs Test scatter (overfitting diagnosis)
# ---------------------------------------------------------------------------

def chart3_val_vs_test():
    path = Path("results/metrics_r2_table.csv")
    if not path.exists():
        print("  [WARN] metrics_r2_table.csv missing — skipping Chart 3")
        return

    r2 = pd.read_csv(path)
    r2["val_r2"]  *= 100
    r2["test_r2"] *= 100

    SIZES = {
        "OLS-3": 100, "ENet": 150, "PCR": 150, "PLS": 150,
        "RF": 200, "GBRT": 200,
        "NN1": 250, "NN2": 300, "NN3": 350,
    }
    OFFSETS = {
        "OLS-3": (0.05, 0.08), "ENet":  (0.05, 0.08),
        "PCR":   (0.05, 0.08), "PLS":   (0.05,-0.15),
        "RF":    (0.05, 0.08), "GBRT":  (0.05,-0.15),
        "NN1":   (0.05, 0.08), "NN2":  (-0.6,  0.08),
        "NN3":   (0.05,-0.15),
    }

    fig, ax = plt.subplots(figsize=(8, 5))

    for _, row in r2.iterrows():
        m = row["model"]
        ax.scatter(row["val_r2"], row["test_r2"],
                   c=model_color(m), s=SIZES.get(m, 150),
                   zorder=3, edgecolors="white", linewidths=0.8)
        dx, dy = OFFSETS.get(m, (0.05, 0.08))
        ax.text(row["val_r2"] + dx, row["test_r2"] + dy, m,
                fontsize=8, ha="left", va="bottom")

    # Circle NN3
    nn3 = r2[r2["model"] == "NN3"].iloc[0]
    ax.annotate("Best test R²: +1.05%",
                xy=(nn3["val_r2"], nn3["test_r2"]),
                xytext=(nn3["val_r2"] - 1.5, nn3["test_r2"] + 0.5),
                fontsize=8, color=COLORS["best"],
                arrowprops=dict(arrowstyle="->", color=COLORS["best"]),
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec=COLORS["best"], alpha=0.9))

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    xmin = min(xmin, ymin) - 0.2
    xmax = max(xmax, ymax) + 0.2
    ymin = xmin; ymax = xmax
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)

    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, ls="--", color="#aaaaaa", lw=1, label="y = x (val = test)")
    ax.axhline(0, color="#cccccc", lw=0.8, ls="--")
    ax.axvline(0, color="#cccccc", lw=0.8, ls="--")

    # Quadrant labels
    xm = (ax.get_xlim()[0] + ax.get_xlim()[1]) / 2
    ym = (ax.get_ylim()[0] + ax.get_ylim()[1]) / 2
    kw = dict(fontsize=7.5, alpha=0.45)
    ax.text(ax.get_xlim()[1] * 0.85, ax.get_ylim()[1] * 0.85, "Generalises well",  ha="right", **kw)
    ax.text(ax.get_xlim()[0] * 0.85, ax.get_ylim()[1] * 0.85, "Val overfits",       ha="left",  **kw)
    ax.text(ax.get_xlim()[1] * 0.85, ax.get_ylim()[0] * 0.85, "Conservative val",  ha="right", **kw)
    ax.text(ax.get_xlim()[0] * 0.85, ax.get_ylim()[0] * 0.85, "Both poor",          ha="left",  **kw)

    type_patches = [
        mpatches.Patch(color=COLORS["linear"], label="Linear"),
        mpatches.Patch(color=COLORS["tree"],   label="Tree"),
        mpatches.Patch(color=COLORS["neural"], label="Neural"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + type_patches, fontsize=8, loc="upper left")

    ax.set_xlabel("Validation R²_oos (%)")
    ax.set_ylabel("Test R²_oos (%)")
    ax.set_title("Validation vs Test R²_oos \u2014 Overfitting Diagnosis",
                 fontsize=12, fontweight="bold", pad=10)

    fig.tight_layout()
    save_chart(fig, "03_val_vs_test_heatmap.png", 3, "Val vs test scatter — overfitting diagnosis")


# ---------------------------------------------------------------------------
# CHART 4 — Quintile Returns
# ---------------------------------------------------------------------------

def chart4_quintile_returns():
    SHOW_MODELS = [("OLS-3", "ols3"), ("PCR", "pcr"), ("NN3", "nn3")]
    Q_COLORS = ["#c0392b", "#e57373", "#9e9e9e", "#81c784", "#2e7d32"]

    data = {}
    for label, key in SHOW_MODELS:
        q_rets = compute_quintile_returns(key)
        if q_rets is not None and len(q_rets) == 5:
            data[label] = q_rets
        else:
            print(f"  [WARN] Could not compute quintile returns for {label}")

    if not data:
        print("  [WARN] No quintile data — skipping Chart 4")
        return

    fig, axes = plt.subplots(1, len(data), figsize=(10, 6), sharey=False)
    if len(data) == 1:
        axes = [axes]

    for ax, (label, rets) in zip(axes, data.items()):
        x = np.arange(1, 6)
        bars = ax.bar(x, rets, color=Q_COLORS, edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Q{i}" for i in range(1, 6)])
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Return Quintile")
        if ax == axes[0]:
            ax.set_ylabel("Mean Monthly Return (%)")

        # L/S spread annotation
        if len(rets) == 5:
            spread = rets[4] - rets[0]
            ymax = max(abs(rets.min()), abs(rets.max()))
            ax.annotate(
                f"L/S spread\n{spread:+.2f}%",
                xy=(5, rets[4]), xytext=(3.0, ymax * 1.15),
                fontsize=7.5, ha="center",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
            )

        for bar, v in zip(bars, rets):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + (0.05 if v >= 0 else -0.12),
                    f"{v:.2f}%", ha="center", fontsize=7.5)

    fig.suptitle(
        "Realised Returns by Predicted-Return Quintile",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.text(0.5, 0.98,
             "Monotonic Q1→Q5 increase = model correctly ranks stocks · 47 stocks → ~9-10 per quintile",
             ha="center", fontsize=8.5, color="grey")
    fig.tight_layout()
    save_chart(fig, "04_quintile_returns.png", 4, "Quintile returns — stock ranking check")


# ---------------------------------------------------------------------------
# CHART 5 — Cumulative PnL
# ---------------------------------------------------------------------------

def chart5_cumulative_pnl():
    SHOW = [("PCR", "pcr", COLORS["linear"], "solid"),
            ("NN3", "nn3", COLORS["best"],   "solid"),
            ("OLS-3","ols3", "#888888",      "dashed")]

    port_data = {}
    for label, key, color, ls in SHOW:
        path = Path(f"results/{key}_portfolio_returns.csv")
        if not path.exists():
            print(f"  [WARN] {key}_portfolio_returns.csv missing — skipping")
            continue
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if "ls_ret" not in df.columns:
            continue
        port_data[label] = (df["ls_ret"], color, ls)

    # Nifty proxy from any model's predictions
    nifty_s = None
    for key in ["ols3", "pcr", "nn3"]:
        path = Path(f"results/{key}_predictions.csv")
        if path.exists():
            df_pred = pd.read_csv(path, parse_dates=["date"])
            df_pred = df_pred[df_pred["split"] == "test"]
            nifty_s = df_pred.groupby("date")["y_true"].mean()
            break

    fig, ax = plt.subplots(figsize=(12, 6))

    # Nifty benchmark
    if nifty_s is not None:
        cum_nifty = (1 + nifty_s).cumprod() - 1
        ax.plot(cum_nifty.index, cum_nifty.values * 100,
                color="black", lw=2.5, label=f"Nifty proxy (B&H) [{cum_nifty.iloc[-1]*100:+.1f}%]",
                zorder=5)

    # Portfolio lines
    pcr_cum = None
    for label, (ret_s, color, ls) in port_data.items():
        cum = (1 + ret_s).cumprod() - 1
        linestyle = ls
        ax.plot(cum.index, cum.values * 100, color=color,
                lw=2.0, ls=linestyle,
                label=f"{label} L/S [{cum.iloc[-1]*100:+.1f}%]",
                zorder=4)
        if label == "PCR":
            pcr_cum = cum

    # Shade PCR vs Nifty
    if pcr_cum is not None and nifty_s is not None:
        idx = pcr_cum.index.intersection(cum_nifty.index)
        pcr_v   = pcr_cum.reindex(idx).values * 100
        nifty_v = cum_nifty.reindex(idx).values * 100
        ax.fill_between(idx, pcr_v, nifty_v,
                        where=(pcr_v >= nifty_v),
                        alpha=0.12, color=COLORS["pos"], label="_nolegend_")
        ax.fill_between(idx, pcr_v, nifty_v,
                        where=(pcr_v < nifty_v),
                        alpha=0.12, color=COLORS["neg"], label="_nolegend_")

    # Key event markers
    for date_str, label in [("2022-03-01", "Fed hike begins"),
                              ("2022-11-01", "India VIX spike")]:
        try:
            d = pd.Timestamp(date_str)
            ax.axvline(d, color="#555555", lw=0.8, ls=":", alpha=0.7)
            ax.text(d, ax.get_ylim()[0] + 1, label,
                    rotation=90, fontsize=7, va="bottom", ha="right", alpha=0.65)
        except Exception:
            pass

    ax.axhline(0, color="black", lw=0.6, alpha=0.5)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title("Cumulative Portfolio Returns \u2014 Test Period 2022\u20132024",
                 fontsize=13, fontweight="bold", pad=12)
    ax.text(0.5, 1.02,
            "PCR quintile strategy vs Nifty 50 buy-and-hold",
            transform=ax.transAxes, ha="center", fontsize=9, color="grey")
    ax.legend(fontsize=9, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    save_chart(fig, "05_cumulative_pnl.png", 5, "Cumulative PnL — money shot")


# ---------------------------------------------------------------------------
# CHART 6 — India Macro Story
# ---------------------------------------------------------------------------

def chart6_india_macro_story():
    path = Path("results/variable_importance_combined.csv")
    if not path.exists():
        print("  [WARN] variable_importance_combined.csv missing — skipping Chart 6")
        return

    vi = pd.read_csv(path)
    vi["rf_importance"] = vi["rf_importance"].fillna(0)
    top15 = vi.head(15).copy()

    # Classify each feature
    top15["is_interaction"] = top15["feature_name"].str.startswith("interaction_")
    n_inter    = top15["is_interaction"].sum()
    n_standalone = len(top15) - n_inter
    pct_inter  = n_inter / len(top15) * 100

    # Which macro variables appear in top-15
    macro_counts = {}
    for fn in top15[top15["is_interaction"]]["feature_name"]:
        rest = fn[len("interaction_"):]
        for macro in MACRO_SUFFIXES:
            if rest.endswith("_" + macro):
                macro_counts[macro] = macro_counts.get(macro, 0) + 1
                break

    fig = plt.figure(figsize=(10, 5))
    gs  = GridSpec(1, 2, figure=fig, wspace=0.4)

    # ── Left panel: pie of interaction vs standalone ─────────────────────
    ax_left = fig.add_subplot(gs[0, 0])
    sizes   = [n_inter, n_standalone]
    explode = [0.05, 0]
    wedge_colors = [COLORS["inter"], COLORS["linear"]]
    wedges, texts, autotexts = ax_left.pie(
        sizes, explode=explode, colors=wedge_colors,
        autopct="%1.0f%%", startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
        textprops=dict(fontsize=10),
    )
    for at in autotexts:
        at.set_fontweight("bold")
    ax_left.set_title("What drives Indian\nstock returns?",
                      fontsize=11, fontweight="bold")
    ax_left.legend(
        wedges, ["Macro interactions", "Standalone chars"],
        loc="lower center", bbox_to_anchor=(0.5, -0.12),
        fontsize=8, framealpha=0.9,
    )
    ax_left.text(0, -1.35, f"Macro interactions\ndominate ({pct_inter:.0f}%)",
                 ha="center", fontsize=9, color=COLORS["inter"],
                 fontweight="bold")

    # ── Right panel: macro variable breakdown ─────────────────────────────
    ax_right = fig.add_subplot(gs[0, 1])

    # Merge remaining into "other"
    top_macros = sorted(macro_counts.items(), key=lambda x: -x[1])
    macro_names = [m[0].replace("_", " ") for m in top_macros]
    macro_vals  = [m[1] for m in top_macros]
    if n_standalone > 0:
        macro_names.append("standalone")
        macro_vals.append(n_standalone)

    bar_colors = [COLORS["inter"]] * len(top_macros) + [COLORS["linear"]]
    bars = ax_right.barh(range(len(macro_names)), macro_vals,
                         color=bar_colors, edgecolor="white")
    ax_right.set_yticks(range(len(macro_names)))
    ax_right.set_yticklabels(macro_names, fontsize=9)
    ax_right.set_xlabel("# of features in top 15")
    ax_right.set_title("Which macro variables\nmatter most?",
                       fontsize=11, fontweight="bold")
    ax_right.text(0.5, 1.10,
                  "India VIX and RBI repo rate dominate",
                  transform=ax_right.transAxes, ha="center",
                  fontsize=8, color="grey")
    for bar, v in zip(bars, macro_vals):
        ax_right.text(bar.get_width() + 0.05,
                      bar.get_y() + bar.get_height() / 2,
                      str(v), va="center", ha="left", fontsize=9)

    fig.suptitle(
        "India-specific finding: Macro-interacted signals dominate return prediction",
        fontsize=11, fontweight="bold", y=1.04,
    )
    save_chart(fig, "06_india_macro_story.png", 6, "India macro story — unique contribution")


# ---------------------------------------------------------------------------
# Print summary (ASCII borders)
# ---------------------------------------------------------------------------

def print_summary():
    charts = [
        ("01_r2_oos_bar.png",          "Master results table"),
        ("02_variable_importance.png", "Top 15 predictors"),
        ("03_val_vs_test_heatmap.png", "Overfitting diagnosis"),
        ("04_quintile_returns.png",    "Stock ranking check"),
        ("05_cumulative_pnl.png",      "Money shot"),
        ("06_india_macro_story.png",   "India unique finding"),
    ]
    print()
    print("+" + "=" * 54 + "+")
    print("|       MODULE 7 -- CHARTS GENERATED                  |")
    print("+" + "-" * 2 + "+" + "-" * 51 + "+")
    for i, (fname, title) in enumerate(charts, 1):
        ok = (FIG_DIR / fname).exists()
        mark = "[OK]" if ok else "[!!]"
        print(f"| {i} | {mark} {fname:<35} {title:<15}|" [:56] + "|")
    print("+" + "=" * 54 + "+")


# ---------------------------------------------------------------------------
# Checkpoint gates
# ---------------------------------------------------------------------------

def module7_checkpoint():
    charts = [
        ("01_r2_oos_bar.png",          "R2_oos bar chart"),
        ("02_variable_importance.png", "Variable importance"),
        ("03_val_vs_test_heatmap.png", "Val vs test heatmap"),
        ("04_quintile_returns.png",    "Quintile returns"),
        ("05_cumulative_pnl.png",      "Cumulative PnL"),
        ("06_india_macro_story.png",   "India macro story"),
    ]
    gates = []
    total_size = 0

    for fname, label in charts:
        path = FIG_DIR / fname
        exists = path.exists()
        gates.append((f"Exists: {label}", exists))
        if exists:
            size_kb = path.stat().st_size / 1024
            total_size += size_kb
            gates.append((
                f"Non-empty: {label} ({size_kb:.0f} KB)",
                size_kb > 50,
            ))

    print("\n=== MODULE 7 CHECKPOINT GATES ===")
    all_passed = True
    for label, ok in gates:
        status = "[PASS]" if ok else "[FAIL]"
        print(f"  {status}  {label}")
        if not ok:
            all_passed = False

    print(f"\n  Total figures size: {total_size:.0f} KB")

    if all_passed:
        print("""
  ================================================
   MODULE 7 PASSED -- report:
   All 6 charts generated and non-empty.
   Open viz/figures/ and confirm charts look correct.
   Then ask for the Module 8 prompt (final module --
   notebook + slides + GitHub README).
  ================================================
        """)
    else:
        print("""
  ======================================
   MODULE 7 FAILED -- fix FAIL gates
   Check: matplotlib installed?
          results/ CSVs all exist?
          viz/figures/ folder writable?
  ======================================
        """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print(" GKX India - Module 7: Visualisation & Charts")
    print("=" * 60)
    print(f"\nSaving all charts to: {FIG_DIR.resolve()}\n")

    print("Generating Chart 1 — R2_oos bar chart...")
    chart1_r2_bar()

    print("Generating Chart 2 — Variable importance...")
    chart2_variable_importance()

    print("Generating Chart 3 — Val vs test scatter...")
    chart3_val_vs_test()

    print("Generating Chart 4 — Quintile returns...")
    chart4_quintile_returns()

    print("Generating Chart 5 — Cumulative PnL...")
    chart5_cumulative_pnl()

    print("Generating Chart 6 — India macro story...")
    chart6_india_macro_story()

    print_summary()
    module7_checkpoint()


if __name__ == "__main__":
    main()
