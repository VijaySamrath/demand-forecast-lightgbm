# Demand Forecasting with LightGBM

Retail demand forecasting at **SKU × store × day** level with one global LightGBM model, leak-free features, a rolling-origin backtest, a P90 quantile model for safety stock, and MLflow experiment tracking.

> Data is synthetic: 120 SKU-store series with trend, weekly seasonality, a December peak, promotions and price elasticity.

---

## Results

Mean of a 4-fold rolling-origin backtest (14-day folds):

| Metric | LightGBM | Seasonal-naive baseline |
|---|---|---|
| **wMAPE** | **24.2%** | 37.5% |
| **MAE** | **2.99** | 4.64 |
| Pinball loss (P90) | 0.719 | — |
| P90 coverage (target 90%) | 87.8% | — |

The model cuts forecast error by more than a third against the baseline.

## How it works

- **Point-in-time features.** Lags (7/14/28 days), rolling mean and standard deviation, calendar, price and promo. Every feature is shifted by the forecast horizon, so nothing from the future leaks in.
- **One global model** across all series, with a **Poisson objective** because demand is a count.
- **P90 quantile model** (quantile objective, alpha 0.9) for safety stock, scored with pinball loss and coverage.
- **Rolling-origin backtest.** Four walk-forward folds. No random split, because forecasts always predict the future.
- **Baseline.** Seasonal naive (same weekday last week). The model must beat it to be useful.
- **MLflow** logs parameters, metrics and model artifacts for every run.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python forecast.py
```

View the experiments:

```bash
mlflow ui --backend-store-uri sqlite:///$PWD/artifacts/mlflow.db   # http://127.0.0.1:5000
```

Outputs go to `artifacts/`: the generated data, both models, `summary.json` with per-fold metrics, and the MLflow database.

## Why these choices

| Choice | Reason |
|---|---|
| Global model | Shares patterns across series, and handles new or sparse SKUs better than one model per series. |
| Poisson objective | Demand is non-negative count data. |
| Horizon-shifted features | Prevents leakage. The model only sees what would be known at forecast time. |
| Quantile forecast | Inventory decisions need an upper bound, not only an average. |
| wMAPE | Weights errors by volume, so slow movers with tiny sales do not dominate the metric. |

## Next steps

- Hierarchical reconciliation (SKU → category → store → region).
- External signals: weather, holidays, marketing calendar.
- Conformal prediction intervals for guaranteed coverage.

## License

MIT
