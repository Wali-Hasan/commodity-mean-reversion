"""Commodity Spread Mean Reversion Research Platform.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.backtester import backtest_mean_reversion
from src.data_loader import download_futures_data, prepare_pair_prices
from src.spread_analysis import add_rolling_features, compute_correlation_matrix, compute_spread
from src.statistics import (
    adf_interpretation,
    classify_hurst,
    engle_granger_cointegration,
    fit_ou_mle,
    hurst_exponent,
    run_adf_test,
    simulate_ou_paths,
)
from src.utils import DEFAULT_COMMODITIES, classify_mean_reversion, format_percent
from src.visualizations import (
    correlation_heatmap,
    drawdown_chart,
    equity_curve_chart,
    monte_carlo_chart,
    price_chart,
    spread_chart,
    volatility_regime_chart,
    zscore_chart,
)


st.set_page_config(
    page_title="Commodity Spread Mean Reversion",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)


def inject_css() -> None:
    """Add subtle styling without fighting Streamlit's native theme support."""

    st.markdown(
        """
        <style>
            .block-container {padding-top: 2rem; padding-bottom: 2rem;}
            div[data-testid="stMetric"] {
                border: 1px solid rgba(128, 128, 128, 0.22);
                border-radius: 14px;
                padding: 14px 16px;
                background: rgba(128, 128, 128, 0.045);
            }
            .research-card {
                border-radius: 18px;
                padding: 1.2rem 1.35rem;
                border: 1px solid rgba(128, 128, 128, 0.24);
                background: linear-gradient(135deg, rgba(30, 64, 175, 0.10), rgba(20, 184, 166, 0.08));
            }
            .small-muted {color: #6b7280; font-size: 0.92rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_research_summary(
    first: str,
    second: str,
    classification_label: str,
    hedge_ratio: float,
    adf_pvalue: float,
    hurst: float,
    half_life: float | None,
) -> str:
    """Generate a research conclusion."""

    half_life_text = (
        f"a half-life of approximately {half_life:.1f} trading days"
        if half_life is not None
        else "no stable positive mean-reversion half-life estimate"
    )
    return (
        f"The {first} / {second} hedge-adjusted log spread is classified as **{classification_label}**. "
        f"The estimated hedge ratio is **{hedge_ratio:.4f}**, so the modeled spread is "
        f"`log({first}) - {hedge_ratio:.4f} * log({second})`. "
        f"The ADF p-value is **{adf_pvalue:.4f}**, the Hurst exponent is **{hurst:.3f}**, "
        f"and the MLE-fitted OU model estimates {half_life_text}. "
        "Lower ADF p-values and Hurst values below 0.5 generally support a mean-reversion thesis."
    )


def main() -> None:
    inject_css()

    st.title("Commodity Spread Mean Reversion Research Platform")
    st.caption(
        "A mini quant research terminal for testing commodity futures spread stationarity, "
        "mean-reversion speed, and simple z-score trading rules."
    )

    with st.sidebar:
        st.header("Research Controls")
        commodity_names = list(DEFAULT_COMMODITIES.keys())
        first = st.selectbox("First commodity", commodity_names, index=0)
        second = st.selectbox("Second commodity", commodity_names, index=1)

        today = date.today()
        start_date = st.date_input("Start date", today - timedelta(days=365 * 5))
        end_date = st.date_input("End date", today)
        rolling_window = st.slider("Rolling z-score window", 20, 180, 60, step=5)
        entry_threshold = st.slider("Entry z-score threshold", 1.0, 3.5, 2.0, step=0.25)
        transaction_cost_bps = st.slider("Transaction cost per position change (bps)", 0.0, 25.0, 2.0, step=0.5)

        st.divider()
        st.caption("Default Yahoo Finance futures universe")
        st.dataframe(
            pd.DataFrame(DEFAULT_COMMODITIES.items(), columns=["Commodity", "Ticker"]),
            hide_index=True,
            use_container_width=True,
        )

    if first == second:
        st.error("Please choose two different commodities.")
        st.stop()

    if start_date >= end_date:
        st.error("Start date must be before end date.")
        st.stop()

    first_ticker = DEFAULT_COMMODITIES[first]
    second_ticker = DEFAULT_COMMODITIES[second]
    all_tickers = tuple(DEFAULT_COMMODITIES.values())

    with st.spinner("Downloading futures data from Yahoo Finance..."):
        price_universe = download_futures_data(all_tickers, str(start_date), str(end_date))

    if price_universe.empty:
        st.error("No price data returned. Try a different date range or check your internet connection.")
        st.stop()

    try:
        pair_prices = prepare_pair_prices(price_universe, first, first_ticker, second, second_ticker)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    if len(pair_prices) < rolling_window + 60:
        st.warning("The selected range has limited data. Try a longer date range for more reliable inference.")

    spread_data = compute_spread(pair_prices, first, second)
    spread_features = add_rolling_features(spread_data, rolling_window)

    if spread_features.empty:
        st.error("Not enough clean observations after rolling-window calculations.")
        st.stop()

    hedge_ratio = float(spread_features["hedge_ratio"].iloc[0])
    adf = run_adf_test(spread_features["log_spread"])
    hurst = hurst_exponent(spread_features["log_spread"])
    ou_fit = fit_ou_mle(spread_features["log_spread"])
    half_life = ou_fit["half_life"] if ou_fit else None
    coint_result = engle_granger_cointegration(pair_prices[first], pair_prices[second])
    classification = classify_mean_reversion(
        adf_pvalue=adf["p_value"],
        hurst=hurst,
        half_life=half_life,
        coint_pvalue=coint_result["p_value"],
    )
    backtest, metrics = backtest_mean_reversion(
        spread_features,
        transaction_cost_bps=transaction_cost_bps,
        entry_threshold=entry_threshold,
    )

    top_cols = st.columns(5)
    top_cols[0].metric("ADF p-value", f"{adf['p_value']:.4f}")
    top_cols[1].metric("Hurst exponent", f"{hurst:.3f}")
    top_cols[2].metric("Half-life", f"{half_life:.1f} days" if half_life else "N/A")
    top_cols[3].metric("Hedge ratio", f"{hedge_ratio:.4f}")
    top_cols[4].metric("Sharpe ratio", f"{metrics['sharpe_ratio']:.2f}")

    tabs = st.tabs(["Overview", "Statistical Tests", "Backtest", "Research Conclusions"])

    with tabs[0]:
        st.subheader("Market Data and Spread Construction")
        st.plotly_chart(price_chart(pair_prices), use_container_width=True)
        st.plotly_chart(spread_chart(spread_features), use_container_width=True)
        st.plotly_chart(zscore_chart(spread_features, entry_threshold), use_container_width=True)

        with st.expander("Correlation heatmap and volatility regimes"):
            available_prices = price_universe.dropna(axis=1, how="all").dropna()
            if len(available_prices) > 5:
                st.plotly_chart(correlation_heatmap(compute_correlation_matrix(available_prices)), use_container_width=True)
            st.plotly_chart(volatility_regime_chart(spread_features), use_container_width=True)
            st.dataframe(
                spread_features[["log_spread", "hedge_ratio", "z_score", "rolling_volatility", "volatility_regime"]].tail(10),
                use_container_width=True,
            )

    with tabs[1]:
        st.subheader("Econometric Diagnostics")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Augmented Dickey-Fuller Test")
            st.write(adf_interpretation(adf["p_value"]))
            st.dataframe(
                pd.DataFrame(
                    {
                        "Metric": ["Test statistic", "p-value", "Lags used", "Observations"],
                        "Value": [
                            f"{adf['test_statistic']:.4f}",
                            f"{adf['p_value']:.4f}",
                            adf["lags_used"],
                            adf["observations"],
                        ],
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.dataframe(
                pd.DataFrame(adf["critical_values"].items(), columns=["Critical level", "Value"]),
                hide_index=True,
                use_container_width=True,
            )

        with col2:
            st.markdown("#### Hurst and Half-Life")
            st.metric("Hurst classification", classify_hurst(hurst))
            st.metric("OU MLE half-life", f"{half_life:.2f} trading days" if half_life else "Not mean reverting")
            if ou_fit:
                st.dataframe(
                    pd.DataFrame(
                        {
                            "OU MLE parameter": ["Long-run mean (mu)", "Mean-reversion speed (kappa)", "Diffusion volatility (sigma)", "Log likelihood"],
                            "Value": [
                                f"{ou_fit['mu']:.4f}",
                                f"{ou_fit['kappa']:.4f}",
                                f"{ou_fit['sigma']:.4f}",
                                f"{ou_fit['log_likelihood']:.2f}",
                            ],
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
            st.info(
                "Half-life is estimated from an exact discrete-time Ornstein-Uhlenbeck MLE fit. "
                "Very short values can be noisy; very long values may be hard to trade."
            )

            st.markdown("#### Engle-Granger Cointegration")
            st.write(
                "Cointegration tests whether two non-stationary price series share a stable long-run relationship."
            )
            st.metric("Cointegration p-value", f"{coint_result['p_value']:.4f}")

    with tabs[2]:
        st.subheader("Z-Score Mean-Reversion Backtest")
        metric_cols = st.columns(5)
        metric_cols[0].metric("Total return", format_percent(metrics["total_return"]))
        metric_cols[1].metric("Max drawdown", format_percent(metrics["max_drawdown"]))
        metric_cols[2].metric("Win rate", format_percent(metrics["win_rate"]))
        metric_cols[3].metric("Trades", f"{metrics['trade_count']:.0f}")
        metric_cols[4].metric("Ann. volatility", format_percent(metrics["annualized_volatility"]))

        st.plotly_chart(equity_curve_chart(backtest), use_container_width=True)
        st.plotly_chart(drawdown_chart(backtest), use_container_width=True)

        with st.expander("Backtest data preview"):
            st.dataframe(
                backtest[["z_score", "position", "strategy_return", "equity_curve", "drawdown"]].tail(20),
                use_container_width=True,
            )

    with tabs[3]:
        st.subheader("Research Conclusions")
        st.markdown(
            f"""
            <div class="research-card">
                <h3 style="margin-top:0; color:{classification.color};">{classification.label}</h3>
                <p>{classification.description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            build_research_summary(first, second, classification.label, hedge_ratio, adf["p_value"], hurst, half_life)
        )

        st.markdown("#### Monte Carlo OU Simulation")
        st.caption("This stress-tests what future spread paths might look like if the fitted OU dynamics persist.")
        ou_paths = simulate_ou_paths(spread_features["log_spread"], n_paths=60, n_steps=252)
        st.plotly_chart(monte_carlo_chart(ou_paths), use_container_width=True)

        st.markdown("#### Limitations")
        st.write(
            "This dashboard is for research and education. It does not include contract rolls, margin, slippage, "
            "liquidity constraints, tax treatment, or professional-grade execution assumptions."
        )


if __name__ == "__main__":
    main()
