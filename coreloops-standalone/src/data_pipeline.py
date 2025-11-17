from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from . import config


def _list_transaction_files(data_dir: Path) -> List[Path]:
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. "
            "Download the daily transaction files into this folder first."
        )
    return files


def _load_transactions(data_dir: Path) -> pd.DataFrame:
    files = _list_transaction_files(data_dir)
    frames = []
    for path in files:
        df = pd.read_csv(path, parse_dates=["timestamp"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _load_fx_rates(path: Path) -> pd.DataFrame:
    fx = pd.read_csv(path, parse_dates=["date"])
    fx["date"] = fx["date"].dt.date
    return fx


def _normalise_transactions(raw: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df = df.drop_duplicates()
    df = df[~df["customer_id"].isna()].copy()

    if "description" in df.columns:
        df["description"] = df["description"].fillna("missing_description")

    if "unit_price" in df.columns:
        missing_price = df["unit_price"].isna()
        if missing_price.any():
            median_price = (
                df.groupby(["product_id", "currency"])["unit_price"]
                .transform("median")
            )
            df.loc[missing_price, "unit_price"] = median_price[missing_price]
        df = df[~df["unit_price"].isna()].copy()

    df["date"] = df["timestamp"].dt.date

    df = df.merge(
        fx,
        how="left",
        left_on=["date", "currency"],
        right_on=["date", "currency"],
        validate="many_to_one",
    )

    if df["rate_to_gbp"].isna().any():
        df = df[~df["rate_to_gbp"].isna()].copy()

    df["unit_price_gbp"] = df["unit_price"] * df["rate_to_gbp"]
    df["line_gbp"] = df["quantity"] * df["unit_price_gbp"]
    return df


def _aggregate_daily_customer_metrics(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    tmp["abs_quantity"] = tmp["quantity"].abs()
    tmp["gross_gbp_line"] = np.where(tmp["quantity"] > 0, tmp["line_gbp"], 0.0)
    tmp["returns_gbp_line"] = np.where(tmp["quantity"] < 0, tmp["line_gbp"], 0.0)

    grouped = (
        tmp.groupby(["date", "customer_id"], as_index=False)
        .agg(
            orders=("invoice_id", "nunique"),
            items=("abs_quantity", "sum"),
            gross_gbp=("gross_gbp_line", "sum"),
            returns_gbp=("returns_gbp_line", "sum"),
        )
        .sort_values(["customer_id", "date"])
    )

    grouped["net_gbp"] = grouped["gross_gbp"] + grouped["returns_gbp"]
    grouped["date"] = pd.to_datetime(grouped["date"])
    return grouped


def build_and_save_daily_customer_metrics() -> Path:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = _load_transactions(config.DATA_DIR)
    fx = _load_fx_rates(config.FX_RATES_PATH)
    normalised = _normalise_transactions(raw, fx)
    metrics = _aggregate_daily_customer_metrics(normalised)
    metrics.to_csv(config.METRICS_PATH, index=False)
    return config.METRICS_PATH
