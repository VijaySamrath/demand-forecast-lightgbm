"""Demand forecasting for an online shop: SKU x store x day.

Industry pattern:
  - one GLOBAL gradient-boosted model (LightGBM) over all series, not one model per SKU
  - lag / rolling / calendar / price features, built point-in-time (no future leakage)
  - rolling-origin backtest (walk-forward), never a random split
  - metrics: MAE, wMAPE, and pinball loss for a P90 quantile forecast (safety stock)
  - baseline: seasonal naive (same weekday last week). Beat the baseline or do not ship.
  - every run tracked in MLflow (params, metrics, model artifact)
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "artifacts"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(3)
HORIZON = 7  # forecast 7 days ahead


# ---------- 1. synthetic but realistic demand ----------
def make_demand(n_skus=40, n_stores=3, days=420) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    rows = []
    for s in range(n_skus):
        base = RNG.lognormal(2.0, 0.6)           # SKU popularity
        trend = RNG.normal(0, 0.002)             # slow growth / decline per day
        weekly = RNG.uniform(0.1, 0.5)           # weekend lift strength
        for st in range(n_stores):
            store_mult = RNG.uniform(0.6, 1.4)
            price = round(RNG.uniform(5, 60), 2)
            for i, d in enumerate(dates):
                promo = int(RNG.random() < 0.06)
                p = price * (0.8 if promo else 1.0)
                season = 1 + 0.25 * np.sin(2 * np.pi * d.dayofyear / 365)
                wk = 1 + weekly * (d.dayofweek >= 5)
                holiday = 1.8 if d.month == 12 and d.day >= 15 else 1.0
                mu = base * store_mult * (1 + trend * i) * season * wk * holiday * (1.6 if promo else 1.0)
                mu *= (price / p) ** 0.8          # price elasticity
                units = RNG.poisson(max(mu, 0.05))
                rows.append((f"SKU-{s:03d}", f"ST-{st}", d, units, p, promo))
    return pd.DataFrame(rows, columns=["sku", "store", "date", "units", "price", "promo"])


# ---------- 2. point-in-time features ----------
def featurize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["sku", "store", "date"]).copy()
    g = df.groupby(["sku", "store"])["units"]
    # Everything is shifted by HORIZON so a feature at day t only uses data known at t-HORIZON.
    for lag in (7, 14, 28):
        df[f"lag_{lag}"] = g.shift(HORIZON + lag - 7)
    for w in (7, 28):
        df[f"roll_mean_{w}"] = g.transform(lambda s: s.shift(HORIZON).rolling(w).mean())
    df["roll_std_28"] = g.transform(lambda s: s.shift(HORIZON).rolling(28).std())
    df["dow"] = df["date"].dt.dayofweek
    df["doy"] = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month
    df["is_dec_peak"] = ((df["date"].dt.month == 12) & (df["date"].dt.day >= 15)).astype(int)
    df["sku_id"] = df["sku"].astype("category").cat.codes
    df["store_id"] = df["store"].astype("category").cat.codes
    return df.dropna()


FEATURES = ["lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_28", "roll_std_28",
            "dow", "doy", "month", "is_dec_peak", "price", "promo", "sku_id", "store_id"]


# ---------- 3. metrics ----------
def wmape(y, yhat):
    return float(np.abs(y - yhat).sum() / max(np.abs(y).sum(), 1e-9))


def pinball(y, q_hat, q=0.9):
    diff = y - q_hat
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def seasonal_naive(df):
    """Same weekday last week, known at forecast time."""
    return df["lag_7"].values


# ---------- 4. rolling-origin backtest ----------
def backtest(df: pd.DataFrame, n_folds=4, fold_days=14):
    df = df.sort_values("date")
    last = df["date"].max()
    results = []
    for k in range(n_folds, 0, -1):
        cut = last - pd.Timedelta(days=k * fold_days)
        train = df[df["date"] <= cut]
        test = df[(df["date"] > cut) & (df["date"] <= cut + pd.Timedelta(days=fold_days))]
        params = dict(objective="poisson", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40,
                      feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, verbose=-1, seed=1)
        mdl = lgb.train(params, lgb.Dataset(train[FEATURES], train["units"]), num_boost_round=400)
        q_params = {**params, "objective": "quantile", "alpha": 0.9}
        q_mdl = lgb.train(q_params, lgb.Dataset(train[FEATURES], train["units"]), num_boost_round=400)
        y = test["units"].values
        yhat = mdl.predict(test[FEATURES])
        q90 = q_mdl.predict(test[FEATURES])
        base = seasonal_naive(test)
        results.append({
            "fold_end": str((cut + pd.Timedelta(days=fold_days)).date()),
            "mae_model": float(np.mean(np.abs(y - yhat))), "mae_naive": float(np.mean(np.abs(y - base))),
            "wmape_model": wmape(y, yhat), "wmape_naive": wmape(y, base),
            "pinball90_model": pinball(y, q90), "p90_coverage": float(np.mean(y <= q90)),
        })
    return pd.DataFrame(results), mdl, q_mdl


if __name__ == "__main__":
    mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
    mlflow.set_experiment("demand-forecast")
    raw = make_demand()
    raw.to_csv(OUT / "demand.csv", index=False)
    feat = featurize(raw)
    with mlflow.start_run(run_name="lgbm-global-poisson"):
        res, mdl, q_mdl = backtest(feat)
        summary = res.drop(columns="fold_end").mean().round(3).to_dict()
        mlflow.log_params({"model": "lightgbm", "objective": "poisson", "horizon_days": HORIZON,
                           "features": ",".join(FEATURES), "series": int(feat.groupby(["sku", "store"]).ngroups)})
        mlflow.log_metrics(summary)
        mdl.save_model(str(OUT / "lgbm_point.txt"))
        q_mdl.save_model(str(OUT / "lgbm_q90.txt"))
        mlflow.log_artifact(str(OUT / "lgbm_point.txt"))
        imp = sorted(zip(FEATURES, mdl.feature_importance("gain")), key=lambda t: -t[1])[:6]
        print("\nRolling-origin backtest (4 folds x 14 days):")
        print(res.round(3).to_string(index=False))
        print("\nMean over folds:", json.dumps(summary, indent=2))
        print("\nTop features by gain:", [(f, int(g)) for f, g in imp])
        print(f"\nMLflow UI: {OUT.parent.parent / '.venv/bin/mlflow'} ui --backend-store-uri sqlite:///{OUT / 'mlflow.db'}")
        (OUT / "summary.json").write_text(json.dumps({"folds": res.to_dict("records"), "mean": summary}, indent=2))
