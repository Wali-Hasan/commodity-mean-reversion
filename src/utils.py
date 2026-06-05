"""Shared constants and small helper functions for the research platform."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


DEFAULT_COMMODITIES: dict[str, str] = {
    "WTI Crude": "CL=F",
    "Brent Crude": "BZ=F",
    "Gold": "GC=F",
    "Silver": "SI=F",
    "Natural Gas": "NG=F",
    "Corn": "ZC=F",
    "Wheat": "ZW=F",
    "Gasoline": "RB=F",
}

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class ResearchClassification:
    """Container for the platform's final research label."""

    label: str
    description: str
    color: str


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide safely when the denominator may be zero or NaN."""

    if denominator == 0 or np.isnan(denominator):
        return default
    return float(numerator / denominator)


def max_drawdown(equity_curve: pd.Series) -> tuple[float, pd.Series]:
    """Return maximum drawdown and the full drawdown series."""

    if equity_curve.empty:
        return 0.0, pd.Series(dtype=float)

    running_peak = equity_curve.cummax()
    drawdown = equity_curve / running_peak - 1.0
    return float(drawdown.min()), drawdown


def format_percent(value: float) -> str:
    """Format decimal returns as percentage strings."""

    return f"{value * 100:,.2f}%"


def classify_mean_reversion(
    adf_pvalue: float,
    hurst: float,
    half_life: float | None,
    coint_pvalue: float | None = None,
) -> ResearchClassification:
    """Classify evidence for mean reversion using simple research heuristics."""

    stationarity_score = 0
    if adf_pvalue < 0.01:
        stationarity_score += 2
    elif adf_pvalue < 0.05:
        stationarity_score += 1

    if coint_pvalue is not None and coint_pvalue < 0.05:
        stationarity_score += 1

    hurst_score = 1 if hurst < 0.45 else 0
    half_life_score = 1 if half_life is not None and 1 <= half_life <= 60 else 0
    total_score = stationarity_score + hurst_score + half_life_score

    if total_score >= 4:
        return ResearchClassification(
            "Strong Mean Reversion",
            "The spread shows statistically persuasive stationarity and economically usable reversion speed.",
            "#2ecc71",
        )
    if total_score == 3:
        return ResearchClassification(
            "Moderate Mean Reversion",
            "The spread has meaningful evidence of reversion, though not every diagnostic is decisive.",
            "#f1c40f",
        )
    if total_score == 2:
        return ResearchClassification(
            "Weak Mean Reversion",
            "Some diagnostics point toward reversion, but the evidence is fragile.",
            "#e67e22",
        )
    return ResearchClassification(
        "Not Mean Reverting",
        "The spread does not currently show enough evidence to support a mean-reversion thesis.",
        "#e74c3c",
    )
