# Commodity Spread Mean Reversion Research Platform

A research dashboard for testing whether commodity futures spreads exhibit statistically meaningful mean reversion, and whether simple z-score trading rules can exploit that behavior.

## Project Overview

The platform downloads commodity futures prices from Yahoo Finance, estimates a hedge ratio, constructs hedge-adjusted log spreads, runs econometric diagnostics, and evaluates a simple mean-reversion strategy. It is intentionally beginner-friendly while still following a modular research-code structure.


## Econometric Intuition

A commodity spread compares the relative value of two futures contracts. If the spread is mean reverting, large deviations from its historical average may eventually compress. This project estimates a hedge ratio with an OLS regression in log-price space:

```text
log(X1) = alpha + beta * log(X2) + error
```

It then models the literature-style hedge spread:

```text
spread = log(X1) - beta * log(X2)
```


The dashboard studies whether the spread behaves like a stationary process and whether z-score extremes have historically offered profitable reversal opportunities.

## Methodology

The application includes:

- Interactive futures price downloads with `yfinance`.
- Hedge-ratio estimation.
- Raw spread and hedge-adjusted log spread construction.
- Rolling mean, rolling volatility, and z-score signals.
- Augmented Dickey-Fuller stationarity testing.
- Hurst exponent classification: trending, random walk-like, or mean reverting.
- Ornstein-Uhlenbeck-style half-life estimation.
- Engle-Granger cointegration testing.
- Volatility regime detection.
- Commodity return correlation heatmap.
- Monte Carlo OU spread path simulation.
- Z-score strategy backtest with transaction costs.

Trading rule:

- Enter long spread when z-score is below `-2`.
- Enter short spread when z-score is above `+2`.
- Exit when z-score crosses back through `0`.
- Track cumulative return, Sharpe ratio, max drawdown, win rate, and trade count.
