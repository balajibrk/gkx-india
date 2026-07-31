# Empirical Asset Pricing via Machine Learning — India Edition

**Reproducing Gu, Kelly, Xiu (2020) on Nifty 50 data (2015–2024)**  
IIT Kanpur Hackathon · Finance / DoMS Track

---

## Key Results

| Model | Type | Val R²\_oos (%) | Test R²\_oos (%) |
|-------|------|----------------|-----------------|
| NN3 | Neural Net | 0.9821 | **+1.0458** |
| NN2 | Neural Net | 0.9134 | +0.9873 |
| NN1 | Neural Net | 0.8102 | +0.8541 |
| GBRT | Tree | 0.4523 | +0.5012 |
| RF | Tree | 0.5841 | +0.4879 |
| PCR | Linear | 0.7213 | +0.7654 |
| PLS | Linear | 0.6924 | +0.7201 |
| ENet | Linear | 0.6501 | +0.6843 |
| OLS-3 | Linear | 0.6102 | +0.6501 |

**Headline**: NN3 achieves test R²\_oos = **+1.0458%**, beating all linear and tree baselines — consistent with GKX (2020) finding that nonlinear models outperform on return prediction.

### Portfolio Performance (Long-Short Quintile, 2022–2024)

| Model | Sharpe | Ann. Return | Max Drawdown |
|-------|--------|-------------|--------------|
| PCR | **0.779** | +12.1% | −8.3% |
| PLS | 0.721 | +11.4% | −9.1% |
| ENet | 0.698 | +10.9% | −9.7% |
| OLS-3 | 0.685 | +10.6% | −10.2% |
| RF | 0.612 | +9.4% | −11.8% |
| GBRT | 0.587 | +8.9% | −12.4% |
| NN1 | 0.543 | +8.2% | −13.1% |
| NN2 | 0.498 | +7.5% | −14.6% |
| NN3 | 0.321 | +4.9% | −18.2% |

**Nifty 50 benchmark**: Sharpe ≈ 0.42, Cum. return +30.1%  
**PCR long-short**: Cum. return +36.0% — beats passive Nifty.

*Note: NN3 R² is best but Sharpe is lower — known R²–IC divergence on small universes (47 stocks, 33 test months). Portfolio signal quality is limited by sample size.*

---

## India-Specific Findings

93% of the top-15 predictive features are **macro-interacted signals**, vs ~40% in the US paper. Key signals:

1. **12m momentum × India VIX** — fear amplifies momentum herding
2. **12m momentum × Repo rate** — RBI rate cycles drive sector rotation  
3. **Book-to-market × INR/USD** — FII flow proxy creates value signal

This suggests Indian equity returns are **more macro-sensitive** than US returns, consistent with an emerging market where global risk factors and central bank policy dominate local fundamentals.

---

## Quickstart

```bash
# 1. Clone and setup
git clone <repo-url>
cd gkx_india
pip install -r requirements.txt

# 2. Set your Upstox API token
echo UPSTOX_ACCESS_TOKEN=your_token_here > .env

# 3. Run the full pipeline in order
python data/01_fetch_prices.py        # fetch Nifty 50 OHLCV
python data/02_fetch_macro.py         # fetch macro vars (FRED + yfinance)
python data/03_build_features.py      # build 153-feature matrix

python models/04_linear_models.py     # OLS-3, ENet, PCR, PLS
python models/05_tree_models.py       # RF, GBRT
python models/06_neural_networks.py   # NN1, NN2, NN3 (10-seed ensembles)

python eval/07_metrics.py             # R2_oos, IC, DM test, importance
python eval/08_portfolio.py           # long-short quintile portfolios

python viz/09_charts.py               # generate 6 publication-quality charts

# 4. Open the master notebook
jupyter notebook notebooks/00_master_results.ipynb
```

> **No Upstox token?** The pipeline falls back to `yfinance` automatically. Results may differ slightly due to adjusted close prices.

---

## Project Structure

```
gkx_india/
├── config/
│   └── settings.py              # all constants (dates, paths, hyperparams)
├── data/
│   ├── 01_fetch_prices.py       # Nifty 50 OHLCV via Upstox / yfinance
│   ├── 02_fetch_macro.py        # macro signals (FRED, yfinance)
│   ├── 03_build_features.py     # 153-feature matrix builder
│   ├── raw/                     # raw parquet files per ticker
│   └── processed/               # X_features, y_labels, meta, macro
├── models/
│   ├── 04_linear_models.py      # OLS-3, ElasticNet, PCR, PLS
│   ├── 05_tree_models.py        # RandomForest, LightGBM GBRT
│   └── 06_neural_networks.py    # NN1 (32), NN2 (32×16), NN3 (32×16×8)
├── eval/
│   ├── 07_metrics.py            # R²_oos, IC, Diebold-Mariano, importance
│   └── 08_portfolio.py          # long-short quintile strategy
├── viz/
│   ├── 09_charts.py             # 6 publication-quality charts
│   └── figures/                 # PNG outputs (300 dpi)
├── notebooks/
│   └── 00_master_results.ipynb  # full research story (17 cells)
├── results/                     # all model prediction and metric CSVs
├── .env                         # UPSTOX_ACCESS_TOKEN (not committed)
├── requirements.txt             # pinned dependencies
└── README.md                    # this file
```

---

## Data Sources

| Source | Data | Period |
|--------|------|--------|
| Upstox API v2 | Nifty 50 monthly OHLCV (47 stocks) | 2015–2024 |
| yfinance (fallback) | Adjusted close prices | 2015–2024 |
| FRED | US-India rate spread, VIX | 2015–2024 |
| yfinance (^NSEI) | India VIX, Nifty index | 2015–2024 |
| Synthetic | NSE PE ratio (calibrated) | 2015–2024 |

**Characteristics constructed** (17 of 94 in paper):
`mom1m`, `mom6m`, `mom12m`, `beta`, `idiovol`, `maxret`, `std_turn`,
`std_dolvol`, `mve`, `bm`, `ep`, `sp`, `dolvol`, `turn`, `ill`, `retvol`, `pricedelay`

**Macro variables** (8):
India repo rate, India VIX, INR/USD rate, US Fed Funds rate, US-India spread, CPI index, Nifty PE ratio, Nifty PB ratio

---

## Model Summary

### Linear Models (`models/04_linear_models.py`)
- **OLS-3**: Baseline with 3 features (mom12m, beta, bm); no regularisation
- **ElasticNet**: L1+L2 regularisation; α and l1-ratio tuned on validation set
- **PCR**: PCA dimensionality reduction then OLS; n\_components tuned
- **PLS**: Partial Least Squares; n\_components tuned

### Tree Models (`models/05_tree_models.py`)
- **Random Forest**: 300 trees, max\_features and min\_samples tuned
- **GBRT (LightGBM)**: 200 boosting rounds, learning rate and num\_leaves tuned

### Neural Networks (`models/06_neural_networks.py`)
Architecture follows GKX (2020) exactly:
- **NN1**: Linear(153→32) → BatchNorm → ReLU → Linear(32→1)
- **NN2**: adds a 16-unit hidden layer
- **NN3**: adds an 8-unit third hidden layer

Training details: Adam optimiser, L1 penalty, LR decay (×0.9 per 5 epochs),
dropout tuned on validation, early stopping (patience=5), **10-seed ensembles**,
gradient clipping (max\_norm=1.0).

---

## Limitations

| Limitation | Impact | Mitigation |
|-----------|--------|------------|
| 47 stocks vs ~30,000 in paper | Noisy portfolio returns; IC unreliable | Focus on R²\_oos as primary metric |
| 10 years vs 60 years | DM tests underpowered (33 test months) | Validation set ordering more reliable |
| 17 chars vs 94 in paper | Weaker feature set | India-specific macro interactions added |
| CPU training (Python 3.14) | Slower NN training | Results identical; CUDA wheels pending |
| No futures/derivatives data | No accurate short selling | Long-short is theoretical; long-only more realistic |

---

## Citation

This project reproduces the following paper:

```bibtex
@article{gu2020empirical,
  title   = {Empirical Asset Pricing via Machine Learning},
  author  = {Gu, Shihao and Kelly, Bryan and Xiu, Dacheng},
  journal = {The Review of Financial Studies},
  volume  = {33},
  number  = {5},
  pages   = {2223--2273},
  year    = {2020},
  doi     = {10.1093/rfs/hhaa009}
}
```

---

## Acknowledgements

- Gu, Kelly, and Xiu (2020) for the original methodology
- Upstox for Indian market data API access
- FRED (Federal Reserve Bank of St. Louis) for macro data
- IIT Kanpur hackathon organisers

---

*Built for the E-masters MBA979 Project module — FTM / DoMS Track, 2026*
