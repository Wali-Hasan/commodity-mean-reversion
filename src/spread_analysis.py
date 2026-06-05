"""Spread construction and rolling signal calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_spread(price_data: pd.DataFrame, first_col: str, second_col: str) -> pd.DataFrame:
    """Compute raw and hedge-adjusted log spreads for two price series."""

    df = price_data[[first_col, second_col]].dropna().copy()
    df["raw_spread"] = df[first_col] - df[second_col]

    log_first = np.log(df[first_col])
    log_second = np.log(df[second_col])
    hedge_ratio, intercept = np.polyfit(log_second, log_first, 1)

    df["hedge_ratio"] = float(hedge_ratio)
    df["cointegration_intercept"] = float(intercept)
    df["log_spread"] = log_first - hedge_ratio * log_second
    return df.dropna()


def add_rolling_features(spread_data: pd.DataFrame, window: int) -> pd.DataFrame:
    """Add rolling mean, volatility, z-score, and volatility regime labels."""

    df = spread_data.copy()
    spread = df["log_spread"]
    df["rolling_mean"] = spread.rolling(window=window).mean()
    df["rolling_std"] = spread.rolling(window=window).std()
    df["z_score"] = (spread - df["rolling_mean"]) / df["rolling_std"]

    df["spread_return"] = spread.diff()
    df["rolling_volatility"] = df["spread_return"].rolling(window=window).std()
    high_vol_threshold = df["rolling_volatility"].quantile(0.75)
    low_vol_threshold = df["rolling_volatility"].quantile(0.25)
    df["volatility_regime"] = "Normal Volatility"
    df.loc[df["rolling_volatility"] >= high_vol_threshold, "volatility_regime"] = "High Volatility"
    df.loc[df["rolling_volatility"] <= low_vol_threshold, "volatility_regime"] = "Low Volatility"

    return df.replace([np.inf, -np.inf], np.nan).dropna()


def compute_correlation_matrix(price_data: pd.DataFrame) -> pd.DataFrame:
    """Compute return correlation matrix for all selected commodity prices."""

    returns = np.log(price_data).diff().dropna()
    return returns.corr()
