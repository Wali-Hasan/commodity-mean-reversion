"""Simple z-score mean-reversion backtesting engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import TRADING_DAYS_PER_YEAR, max_drawdown, safe_divide


def generate_positions(
    z_score: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.0,
) -> pd.Series:
    """Create spread positions from z-score entry and exit rules."""

    position = 0
    positions: list[int] = []

    for z_value in z_score:
        if position == 0:
            if z_value < -entry_threshold:
                position = 1
            elif z_value > entry_threshold:
                position = -1
        elif position == 1 and z_value >= exit_threshold:
            position = 0
        elif position == -1 and z_value <= -exit_threshold:
            position = 0
        positions.append(position)

    return pd.Series(positions, index=z_score.index, name="position")


def backtest_mean_reversion(
    spread_data: pd.DataFrame,
    transaction_cost_bps: float = 2.0,
    entry_threshold: float = 2.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Backtest an equal-weight z-score mean-reversion strategy."""

    df = spread_data.dropna(subset=["log_spread", "z_score"]).copy()
    df["position"] = generate_positions(df["z_score"], entry_threshold=entry_threshold)

    # Shift positions to avoid look-ahead bias: today's signal trades next period.
    df["position_lagged"] = df["position"].shift(1).fillna(0)
    df["spread_change"] = df["log_spread"].diff().fillna(0)
    df["gross_return"] = df["position_lagged"] * df["spread_change"]

    position_change = df["position"].diff().abs().fillna(df["position"].abs())
    cost_decimal = transaction_cost_bps / 10_000
    df["transaction_cost"] = position_change * cost_decimal
    df["strategy_return"] = df["gross_return"] - df["transaction_cost"]
    df["equity_curve"] = (1 + df["strategy_return"]).cumprod()
    _, df["drawdown"] = max_drawdown(df["equity_curve"])

    metrics = calculate_metrics(df)
    return df, metrics


def calculate_metrics(backtest: pd.DataFrame) -> dict[str, float]:
    """Calculate standard trading performance statistics."""

    returns = backtest["strategy_return"].dropna()
    equity = backtest["equity_curve"].dropna()
    max_dd, _ = max_drawdown(equity)

    sharpe = safe_divide(
        returns.mean() * TRADING_DAYS_PER_YEAR,
        returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR),
    )

    trades = identify_trades(backtest)
    win_rate = safe_divide(float((trades["pnl"] > 0).sum()), float(len(trades))) if len(trades) else 0.0

    return {
        "total_return": float(equity.iloc[-1] - 1.0) if len(equity) else 0.0,
        "annualized_return": float(returns.mean() * TRADING_DAYS_PER_YEAR),
        "annualized_volatility": float(returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)),
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(max_dd),
        "win_rate": float(win_rate),
        "trade_count": float(len(trades)),
    }


def identify_trades(backtest: pd.DataFrame) -> pd.DataFrame:
    """Group position periods into completed trades and calculate PnL."""

    df = backtest.copy()
    trade_id = (df["position"] != df["position"].shift()).cumsum()
    active = df[df["position"] != 0].copy()
    if active.empty:
        return pd.DataFrame(columns=["trade_id", "start", "end", "side", "pnl"])

    trades = (
        active.assign(trade_id=trade_id.loc[active.index])
        .groupby("trade_id")
        .agg(
            start=("strategy_return", lambda x: x.index.min()),
            end=("strategy_return", lambda x: x.index.max()),
            side=("position", "first"),
            pnl=("strategy_return", "sum"),
        )
        .reset_index()
    )
    return trades
