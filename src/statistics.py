"""Econometric tests and mean-reversion diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, coint


def run_adf_test(series: pd.Series) -> dict[str, object]:
    """Run the Augmented Dickey-Fuller stationarity test."""

    clean = series.dropna()
    result = adfuller(clean, autolag="AIC")
    return {
        "test_statistic": float(result[0]),
        "p_value": float(result[1]),
        "lags_used": int(result[2]),
        "observations": int(result[3]),
        "critical_values": {key: float(value) for key, value in result[4].items()},
    }


def adf_interpretation(p_value: float) -> str:
    """Translate ADF p-value into plain English."""

    if p_value < 0.01:
        return "Strong evidence of stationarity at the 1% significance level."
    if p_value < 0.05:
        return "Evidence of stationarity at the 5% significance level."
    if p_value < 0.10:
        return "Weak evidence of stationarity at the 10% significance level."
    return "No statistically significant evidence of stationarity."


def hurst_exponent(series: pd.Series, max_lag: int = 100) -> float:
    """Estimate the Hurst exponent using log-log variance scaling."""

    clean = series.dropna().astype(float)
    max_lag = min(max_lag, max(20, len(clean) // 2))
    lags = range(2, max_lag)
    tau = [np.sqrt(np.std(clean.diff(lag).dropna())) for lag in lags]

    valid = [(lag, value) for lag, value in zip(lags, tau) if value > 0]
    if len(valid) < 2:
        return float("nan")

    valid_lags, valid_tau = zip(*valid)
    slope, _, _, _, _ = stats.linregress(np.log(valid_lags), np.log(valid_tau))
    return float(slope * 2.0)


def classify_hurst(hurst: float) -> str:
    """Classify the time-series behavior implied by the Hurst exponent."""

    if np.isnan(hurst):
        return "Insufficient data"
    if hurst < 0.45:
        return "Mean reverting"
    if hurst > 0.55:
        return "Trending"
    return "Random walk-like"


def fit_ou_mle(series: pd.Series, dt: float = 1.0) -> dict[str, float] | None:
    """Fit an Ornstein-Uhlenbeck process with exact discrete-time MLE.

    The continuous process is dX_t = kappa * (mu - X_t) dt + sigma dW_t.
    Its exact one-step transition is Gaussian:
    X_t = mu + exp(-kappa * dt) * (X_{t-1} - mu) + epsilon_t.
    """

    clean = series.dropna().astype(float)
    if len(clean) < 30 or dt <= 0:
        return None

    x_lag = clean.iloc[:-1].to_numpy()
    x_next = clean.iloc[1:].to_numpy()
    if np.var(x_lag) <= 0:
        return None

    slope, intercept = np.polyfit(x_lag, x_next, 1)
    phi = float(slope)
    if not 0 < phi < 1:
        return None

    mu = float(intercept / (1.0 - phi))
    kappa = float(-np.log(phi) / dt)
    residuals = x_next - (intercept + phi * x_lag)
    transition_variance = float(np.mean(residuals**2))
    if transition_variance <= 0:
        return None

    sigma = float(np.sqrt(transition_variance * 2.0 * kappa / (1.0 - phi**2)))
    half_life = float(np.log(2.0) / kappa)
    log_likelihood = float(
        -0.5
        * len(residuals)
        * (np.log(2.0 * np.pi) + np.log(transition_variance) + 1.0)
    )

    if not all(np.isfinite(value) for value in (mu, kappa, sigma, half_life, log_likelihood)):
        return None

    return {
        "mu": mu,
        "kappa": kappa,
        "sigma": sigma,
        "phi": phi,
        "half_life": half_life,
        "log_likelihood": log_likelihood,
    }


def estimate_half_life(series: pd.Series) -> float | None:
    """Estimate OU half-life from an exact discrete-time MLE fit."""

    ou_fit = fit_ou_mle(series)
    if ou_fit is None:
        return None

    half_life = ou_fit["half_life"]
    if not np.isfinite(half_life) or half_life <= 0:
        return None
    return float(half_life)


def engle_granger_cointegration(first_price: pd.Series, second_price: pd.Series) -> dict[str, object]:
    """Run the Engle-Granger cointegration test on two price series."""

    aligned = pd.concat([np.log(first_price), np.log(second_price)], axis=1).dropna()
    test_stat, p_value, critical_values = coint(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return {
        "test_statistic": float(test_stat),
        "p_value": float(p_value),
        "critical_values": {
            "1%": float(critical_values[0]),
            "5%": float(critical_values[1]),
            "10%": float(critical_values[2]),
        },
    }


def simulate_ou_paths(
    series: pd.Series,
    n_paths: int = 50,
    n_steps: int = 252,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate spread paths from fitted Ornstein-Uhlenbeck parameters."""

    clean = series.dropna().astype(float)
    ou_fit = fit_ou_mle(clean)

    rng = np.random.default_rng(seed)
    if ou_fit is None:
        mu = float(clean.mean())
        kappa = float(np.log(2.0) / 20.0)
        sigma = float(clean.diff().std())
    else:
        mu = ou_fit["mu"]
        kappa = ou_fit["kappa"]
        sigma = ou_fit["sigma"]

    start = clean.iloc[-1]
    phi = np.exp(-kappa)
    transition_std = sigma * np.sqrt((1.0 - phi**2) / (2.0 * kappa))

    paths = np.zeros((n_steps, n_paths))
    paths[0, :] = start
    for step in range(1, n_steps):
        shock = rng.normal(0, transition_std, size=n_paths)
        paths[step, :] = mu + phi * (paths[step - 1, :] - mu) + shock

    index = pd.RangeIndex(start=0, stop=n_steps, name="Step")
    return pd.DataFrame(paths, index=index, columns=[f"Path {i + 1}" for i in range(n_paths)])
