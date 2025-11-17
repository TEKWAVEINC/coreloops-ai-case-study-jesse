from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from . import config


FEATURE_COLUMNS: List[str] = [
    "lag_net_1",
    "lag_orders_1",
    "lag_items_1",
    "roll_net_3",
    "roll_net_7",
    "days_since_prev",
]


@dataclass
class TrainedModel:
    model: RandomForestRegressor
    feature_columns: List[str]
    baseline_mean: float
    cutoff_date: str
    val_mae: float


def _add_features_for_customer(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("date").copy()

    group["lag_net_1"] = group["net_gbp"].shift(1)
    group["lag_orders_1"] = group["orders"].shift(1)
    group["lag_items_1"] = group["items"].shift(1)

    group["roll_net_3"] = group["net_gbp"].shift(1).rolling(
        window=3, min_periods=1
    ).mean()
    group["roll_net_7"] = group["net_gbp"].shift(1).rolling(
        window=7, min_periods=1
    ).mean()

    group["days_since_prev"] = group["date"].diff().dt.days
    group["target_next_net_gbp"] = group["net_gbp"].shift(-1)
    return group


def _build_supervised_dataset(metrics: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = metrics.copy()
    df["date"] = pd.to_datetime(df["date"])

    df = (
        df.groupby("customer_id", group_keys=False)
        .apply(_add_features_for_customer)
        .reset_index(drop=True)
    )

    df = df[~df["target_next_net_gbp"].isna()].copy()
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(0.0)

    X = df[FEATURE_COLUMNS]
    y = df["target_next_net_gbp"]
    return df, y


def _time_based_split(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, str]:
    unique_dates = np.sort(df["date"].unique())
    if len(unique_dates) == 0:
        raise ValueError("No records available to create a train/validation split.")

    if len(unique_dates) < 5:
        if len(unique_dates) <= 2:
            cutoff_index = 0
        else:
            cutoff_index = len(unique_dates) - 2
    else:
        cutoff_index = int(len(unique_dates) * 0.8)
        cutoff_index = max(min(cutoff_index, len(unique_dates) - 2), 1)

    cutoff_date = unique_dates[cutoff_index]
    train_mask = df["date"] <= cutoff_date
    val_mask = df["date"] > cutoff_date

    return (
        train_mask.values,
        val_mask.values,
        pd.to_datetime(cutoff_date).strftime("%Y-%m-%d"),
    )


def train_and_save_model() -> TrainedModel:
    metrics = pd.read_csv(config.METRICS_PATH, parse_dates=["date"])

    supervised_df, y = _build_supervised_dataset(metrics)
    X = supervised_df[FEATURE_COLUMNS]

    train_mask, val_mask, cutoff_date = _time_based_split(supervised_df)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    if len(X_val):
        val_pred = model.predict(X_val)
        val_mae = float(mean_absolute_error(y_val, val_pred))
    else:
        val_mae = float("nan")

    baseline_mean = float(y_train.mean()) if len(y_train) else 0.0

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)

    meta = {
        "feature_columns": FEATURE_COLUMNS,
        "baseline_mean": baseline_mean,
        "cutoff_date": cutoff_date,
        "val_mae": val_mae,
    }
    with config.METADATA_PATH.open("w") as f:
        json.dump(meta, f, indent=2)

    return TrainedModel(
        model=model,
        feature_columns=FEATURE_COLUMNS,
        baseline_mean=baseline_mean,
        cutoff_date=cutoff_date,
        val_mae=val_mae,
    )


def load_trained_model() -> TrainedModel:
    model = joblib.load(config.MODEL_PATH)
    with config.METADATA_PATH.open() as f:
        meta = json.load(f)

    return TrainedModel(
        model=model,
        feature_columns=list(meta["feature_columns"]),
        baseline_mean=float(meta["baseline_mean"]),
        cutoff_date=str(meta.get("cutoff_date", "")),
        val_mae=float(meta.get("val_mae", "nan")),
    )


def build_features_for_prediction(
    metrics: pd.DataFrame,
    customer_id: str,
    as_of_date: date,
    feature_columns: List[str],
) -> Tuple[np.ndarray, date]:
    df = metrics.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["customer_id"] == customer_id].copy()

    if df.empty:
        raise ValueError(f"No metrics found for customer_id={customer_id!r}")

    df = (
        df.groupby("customer_id", group_keys=False)
        .apply(_add_features_for_customer)
        .reset_index(drop=True)
    )

    row_mask = df["date"].dt.date == as_of_date
    row = df[row_mask]

    if row.empty:
        raise ValueError(
            f"No metrics row for customer_id={customer_id!r} "
            f"on date={as_of_date}"
        )

    row = row.iloc[0]
    row_features = row[feature_columns].fillna(0.0)

    X = row_features.to_frame().T.values
    prediction_date = as_of_date + timedelta(days=1)
    return X, prediction_date
