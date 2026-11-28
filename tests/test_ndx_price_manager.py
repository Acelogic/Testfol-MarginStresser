from datetime import datetime, timedelta
from pathlib import Path
import sys

import pandas as pd
import pytest


NDX_SRC = Path(__file__).parents[1] / "data" / "ndx_simulation" / "src"
sys.path.insert(0, str(NDX_SRC))

import price_manager  # noqa: E402


def _write_cache(path, age_days):
    cache_date = pd.Timestamp(datetime.now().date() - timedelta(days=age_days))
    pd.DataFrame(
        {"AAPL": [50.0, 100.0]},
        index=[pd.Timestamp("2000-01-03"), cache_date],
    ).to_pickle(path)


def test_get_price_data_refreshes_stale_cache(tmp_path, monkeypatch):
    cache_file = tmp_path / "prices.pkl"
    _write_cache(cache_file, age_days=10)
    refreshed = pd.DataFrame({"AAPL": [101.0]}, index=[pd.Timestamp.today()])
    calls = []

    monkeypatch.setattr(
        price_manager.config,
        "PRICE_CACHE_FILE",
        str(cache_file),
        raising=False,
    )
    monkeypatch.setenv("NDX_PRICE_CACHE_MAX_AGE_DAYS", "3")

    def fake_download(*args):
        calls.append(args)
        return refreshed

    monkeypatch.setattr(price_manager, "download_and_cache", fake_download)

    result = price_manager.get_price_data(["AAPL"])

    assert result is refreshed
    assert len(calls) == 1


def test_get_price_data_reuses_fresh_cache(tmp_path, monkeypatch):
    cache_file = tmp_path / "prices.pkl"
    _write_cache(cache_file, age_days=1)

    monkeypatch.setattr(
        price_manager.config,
        "PRICE_CACHE_FILE",
        str(cache_file),
        raising=False,
    )
    # The fixture's "yesterday" row can fall on a weekend; this test is about
    # cache age, not the session calendar.
    monkeypatch.setattr(price_manager, "drop_non_market_dates", lambda df: df)

    def unexpected_download(*args):
        raise AssertionError("fresh cache should not be downloaded again")

    monkeypatch.setattr(price_manager, "download_and_cache", unexpected_download)

    result = price_manager.get_price_data(["AAPL"], max_cache_age_days=3)

    assert result.iloc[-1]["AAPL"] == 100.0


def test_get_price_data_drops_non_session_rows_from_old_caches(tmp_path, monkeypatch):
    cache_file = tmp_path / "prices.pkl"
    # Fri, Sat, Sun (interpolated monthly archive only), Mon.
    index = pd.to_datetime(["2001-01-05", "2001-01-06", "2001-01-07", "2001-01-08"])
    cached = pd.DataFrame(
        {"MSFT": [50.0, None, None, 51.0], "WCOM": [10.0, 9.9, 9.8, 9.7]},
        index=index,
    )
    cached.to_pickle(cache_file)
    monkeypatch.setattr(price_manager.config, "PRICE_CACHE_FILE", str(cache_file), raising=False)
    monkeypatch.setattr(price_manager, "merge_free_history_prices", lambda df, adjust_prices=True: df)
    monkeypatch.setattr(price_manager, "merge_wayback_prices", lambda df, adjust_prices=True: df)

    result = price_manager.get_price_data(["MSFT", "WCOM"], start_date="2001-01-05", max_cache_age_days=-1)

    assert list(result.index) == [pd.Timestamp("2001-01-05"), pd.Timestamp("2001-01-08")]
    assert result.loc["2001-01-08", "WCOM"] == 9.7


def test_wayback_fills_are_rescaled_and_bad_copies_repaired(tmp_path, monkeypatch):
    archive_dir = tmp_path / "wayback_prices"
    archive_dir.mkdir()
    dates = pd.bdate_range("2003-09-29", periods=8)
    # Archived pages captured on an older split basis: 6.7x the current scale.
    pd.DataFrame({"Date": dates, "Close": [6.7 * v for v in range(10, 18)]}).to_csv(
        archive_dir / "GENZ.csv", index=False
    )
    prices = pd.DataFrame({"GENZ": [10.0, 11.0, None, 13.0, 14.0, 6.7 * 15, 16.0, 17.0]}, index=dates)
    monkeypatch.setattr(price_manager.config, "ASSETS_DIR", str(tmp_path), raising=False)

    result = price_manager.merge_wayback_prices(prices, adjust_prices=False)

    # The gap is filled on the current scale, and an earlier unscaled copy is repaired.
    assert result["GENZ"].tolist() == pytest.approx([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])
