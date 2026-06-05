"""Plotly chart builders for the Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PLOT_TEMPLATE = "plotly_white"


def apply_layout(fig: go.Figure, title: str, yaxis_title: str = "") -> go.Figure:
    """Apply a consistent institutional dashboard look."""

    fig.update_layout(
        title=title,
        template=PLOT_TEMPLATE,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title=yaxis_title,
    )
    return fig


def price_chart(price_data: pd.DataFrame) -> go.Figure:
    """Plot both commodity price series."""

    fig = go.Figure()
    for column in price_data.columns:
        fig.add_trace(go.Scatter(x=price_data.index, y=price_data[column], mode="lines", name=column))
    return apply_layout(fig, "Commodity Futures Prices", "Price")


def spread_chart(spread_data: pd.DataFrame) -> go.Figure:
    """Plot hedge-adjusted log spread and rolling mean."""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=spread_data.index, y=spread_data["log_spread"], mode="lines", name="Hedge-Adjusted Spread")
    )
    fig.add_trace(
        go.Scatter(
            x=spread_data.index,
            y=spread_data["rolling_mean"],
            mode="lines",
            name="Rolling Mean",
            line=dict(dash="dash"),
        )
    )
    return apply_layout(fig, "Hedge-Adjusted Log Spread with Rolling Mean", "Spread")


def zscore_chart(spread_data: pd.DataFrame, entry_threshold: float = 2.0) -> go.Figure:
    """Plot rolling z-score with signal thresholds."""

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=spread_data.index, y=spread_data["z_score"], mode="lines", name="Z-Score"))
    for level, color, name in [
        (entry_threshold, "#c0392b", f"+{entry_threshold:g} Entry"),
        (-entry_threshold, "#27ae60", f"-{entry_threshold:g} Entry"),
        (0, "#7f8c8d", "Mean Exit"),
    ]:
        fig.add_hline(y=level, line_dash="dash", line_color=color, annotation_text=name)
    return apply_layout(fig, "Rolling Z-Score Signal", "Z-Score")


def equity_curve_chart(backtest: pd.DataFrame) -> go.Figure:
    """Plot cumulative strategy equity."""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=backtest.index, y=backtest["equity_curve"], mode="lines", name="Strategy Equity")
    )
    return apply_layout(fig, "Backtest Equity Curve", "Growth of $1")


def drawdown_chart(backtest: pd.DataFrame) -> go.Figure:
    """Plot strategy drawdown."""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=backtest.index,
            y=backtest["drawdown"],
            mode="lines",
            fill="tozeroy",
            name="Drawdown",
            line=dict(color="#c0392b"),
        )
    )
    return apply_layout(fig, "Strategy Drawdown", "Drawdown")


def correlation_heatmap(correlation: pd.DataFrame) -> go.Figure:
    """Plot commodity return correlation matrix."""

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    return apply_layout(fig, "Commodity Return Correlation Matrix")


def volatility_regime_chart(spread_data: pd.DataFrame) -> go.Figure:
    """Plot rolling spread volatility and regime shading."""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=spread_data.index,
            y=spread_data["rolling_volatility"],
            mode="lines",
            name="Rolling Volatility",
        )
    )
    return apply_layout(fig, "Rolling Spread Volatility Regimes", "Volatility")


def monte_carlo_chart(paths: pd.DataFrame) -> go.Figure:
    """Plot simulated OU paths with a clean subset for readability."""

    fig = go.Figure()
    for column in paths.columns[:25]:
        fig.add_trace(
            go.Scatter(
                x=paths.index,
                y=paths[column],
                mode="lines",
                name=column,
                opacity=0.35,
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=paths.index,
            y=paths.mean(axis=1),
            mode="lines",
            name="Average Path",
            line=dict(width=3, color="#111111"),
        )
    )
    return apply_layout(fig, "Ornstein-Uhlenbeck Monte Carlo Spread Simulation", "Simulated Spread")
