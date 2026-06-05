"""Data access layer for commodity futures prices."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import yfinance as yf


@st.cache_data(show_spinner=False, ttl=60 * 60)
def download_futures_data(
    tickers: tuple[str, ...],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance.

    Parameters
    ----------
    tickers:
        Futures tickers such as ``("CL=F", "GC=F")``.
    start_date:
        Inclusive start date in YYYY-MM-DD format.
    end_date:
        Exclusive end date in YYYY-MM-DD format.
    """

    if not tickers:
        return pd.DataFrame()

    data = yf.download(
        list(tickers),
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        price_data = data["Close"].copy()
    else:
        price_data = data[["Close"]].copy()
        price_data.columns = list(tickers)

    price_data.index = pd.to_datetime(price_data.index)
    return price_data.sort_index().dropna(how="all")


def prepare_pair_prices(
    price_data: pd.DataFrame,
    first_name: str,
    first_ticker: str,
    second_name: str,
    second_ticker: str,
) -> pd.DataFrame:
    """Clean and label a two-commodity price panel."""

    required = [first_ticker, second_ticker]
    missing = [ticker for ticker in required if ticker not in price_data.columns]
    if missing:
        raise ValueError(f"Missing price data for: {', '.join(missing)}")

    pair = price_data[required].rename(
        columns={first_ticker: first_name, second_ticker: second_name}
    )
    pair = pair.replace([float("inf"), float("-inf")], pd.NA)
    pair = pair.dropna()
    pair = pair[(pair[first_name] > 0) & (pair[second_name] > 0)]
    return pair
