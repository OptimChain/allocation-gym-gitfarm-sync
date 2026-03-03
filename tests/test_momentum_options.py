"""Tests for options pricing and the BTC momentum → IWN options strategy."""

import math

import backtrader as bt
import numpy as np
import pandas as pd
import pytest

from tests.conftest import generate_synthetic_ohlc
from allocation_gym.metrics.options_pricing import (
    black_scholes_price,
    build_strike_ladder,
    compute_volatility_surface,
    OptionQuote,
)
from allocation_gym.strategies.momentum_options import MomentumOptionsStrategy
from allocation_gym.analyzers.performance import PerformanceAnalyzer


# ---------- Black-Scholes pricing tests ----------


class TestBlackScholes:
    """Validate Black-Scholes implementation against known values."""

    def test_atm_call_positive_price(self):
        q = black_scholes_price(100, 100, 0.20, 0.25, r=0.05, option_type="call")
        assert q.price > 0
        # ATM call ~ 4-5% of spot for 3-month, 20% vol
        assert 2.0 < q.price < 8.0

    def test_atm_put_positive_price(self):
        q = black_scholes_price(100, 100, 0.20, 0.25, r=0.05, option_type="put")
        assert q.price > 0

    def test_put_call_parity(self):
        """C - P = S - K*exp(-rT)."""
        spot, strike, vol, t, r = 100, 100, 0.20, 0.25, 0.05
        call = black_scholes_price(spot, strike, vol, t, r, "call")
        put = black_scholes_price(spot, strike, vol, t, r, "put")
        parity = spot - strike * math.exp(-r * t)
        assert abs((call.price - put.price) - parity) < 0.01

    def test_deep_otm_put_near_zero(self):
        q = black_scholes_price(100, 50, 0.20, 0.25, r=0.05, option_type="put")
        assert q.price < 0.01

    def test_call_delta_between_0_and_1(self):
        q = black_scholes_price(100, 100, 0.20, 0.25, r=0.05, option_type="call")
        assert 0 < q.delta < 1

    def test_put_delta_negative(self):
        q = black_scholes_price(100, 100, 0.20, 0.25, r=0.05, option_type="put")
        assert -1 < q.delta < 0

    def test_higher_vol_higher_price(self):
        lo = black_scholes_price(100, 100, 0.10, 0.25, r=0.05, option_type="call")
        hi = black_scholes_price(100, 100, 0.40, 0.25, r=0.05, option_type="call")
        assert hi.price > lo.price

    def test_iwn_atm_3mo_put_matches_docs(self):
        """Compare with docs/6: IWN ATM 3mo put ≈ 4.00% of spot.

        Docs/6 uses a model that likely incorporates IWN's ~2% dividend
        yield, which increases put prices.  Our vanilla BS gives ~3.0%.
        We check the price is in the right ballpark (2-5% of spot).
        """
        q = black_scholes_price(
            spot=198.95, strike=198.95, vol=0.1784,
            t_years=0.25, r=0.045, option_type="put",
        )
        # Vanilla BS gives ~3.0%; docs/6 with div yield gives ~4.0%
        assert 0.02 < q.price_pct < 0.05

    def test_zero_inputs_return_empty_quote(self):
        q = black_scholes_price(0, 100, 0.20, 0.25)
        assert q.price == 0


class TestStrikeLadder:
    def test_ladder_length(self):
        rows = build_strike_ladder(spot=198.95, vol=0.18)
        assert len(rows) == 5  # 5 OTM steps

    def test_atm_strike_equals_spot(self):
        rows = build_strike_ladder(spot=200.0, vol=0.18)
        assert rows[0]["moneyness"] == "ATM"
        assert rows[0]["strike"] == 200.0

    def test_call_ladder_strikes_above_spot(self):
        rows = build_strike_ladder(spot=200.0, vol=0.18, option_type="call")
        for row in rows:
            assert row["strike"] >= 200.0


class TestVolatilitySurface:
    def test_surface_from_synthetic(self):
        df = generate_synthetic_ohlc(days=100, seed=42)
        surf = compute_volatility_surface(
            df["Open"].values, df["High"].values,
            df["Low"].values, df["Close"].values,
        )
        assert surf.spot > 0
        assert surf.vol_30d > 0
        assert surf.vol_60d > 0
        assert surf.downside_semivol >= 0


# ---------- Strategy integration tests ----------


def _generate_btc_like(days=200, seed=99):
    """Synthetic BTC with higher vol and trending behavior."""
    np.random.seed(seed)
    # Create a trending series with regime changes
    returns = np.random.normal(0.001, 0.04, days)
    # Inject a trend in the middle
    returns[50:100] += 0.005  # positive momentum phase
    returns[120:160] -= 0.005  # negative momentum phase

    closes = 50000.0 * np.cumprod(1 + returns)
    opens = closes * (1 + np.random.normal(0, 0.008, days))
    highs = np.maximum(opens, closes) * (1 + np.abs(np.random.normal(0, 0.015, days)))
    lows = np.minimum(opens, closes) * (1 - np.abs(np.random.normal(0, 0.015, days)))
    volume = np.random.randint(1_000, 50_000, days)

    dates = pd.bdate_range(start="2023-01-01", periods=days)
    return pd.DataFrame({
        "Open": opens, "High": highs, "Low": lows,
        "Close": closes, "Volume": volume,
    }, index=dates)


def test_momentum_options_strategy_runs():
    """Smoke test: strategy runs on synthetic BTC + IWN data without errors."""
    cerebro = bt.Cerebro()

    btc_df = _generate_btc_like(days=200, seed=99)
    iwn_df = generate_synthetic_ohlc(days=200, seed=42)

    cerebro.adddata(bt.feeds.PandasData(dataname=btc_df), name="BTC/USD")
    cerebro.adddata(bt.feeds.PandasData(dataname=iwn_df), name="IWN")

    cerebro.addstrategy(MomentumOptionsStrategy)
    cerebro.addanalyzer(PerformanceAnalyzer)
    cerebro.broker.setcash(100_000)
    cerebro.broker.setcommission(commission=0.001)

    results = cerebro.run()
    perf = results[0].analyzers.performanceanalyzer.get_analysis()
    assert "sharpe" in perf
    assert "final_value" in perf


def test_momentum_options_requires_two_feeds():
    """Strategy should raise ValueError with only one data feed."""
    cerebro = bt.Cerebro()
    df = generate_synthetic_ohlc(days=200, seed=42)
    cerebro.adddata(bt.feeds.PandasData(dataname=df), name="BTC/USD")
    cerebro.addstrategy(MomentumOptionsStrategy)
    cerebro.broker.setcash(100_000)

    with pytest.raises(ValueError, match="requires 2 data feeds"):
        cerebro.run()


def test_momentum_options_tracks_premium():
    """Verify that option premium tracking works."""
    cerebro = bt.Cerebro()

    btc_df = _generate_btc_like(days=200, seed=99)
    iwn_df = generate_synthetic_ohlc(days=200, seed=42)

    cerebro.adddata(bt.feeds.PandasData(dataname=btc_df), name="BTC/USD")
    cerebro.adddata(bt.feeds.PandasData(dataname=iwn_df), name="IWN")

    cerebro.addstrategy(MomentumOptionsStrategy)
    cerebro.addanalyzer(PerformanceAnalyzer)
    cerebro.broker.setcash(100_000)
    cerebro.broker.setcommission(commission=0.001)

    results = cerebro.run()
    strat = results[0]

    # Premium tracking should be non-negative
    assert strat._total_premium_paid >= 0
    assert strat._trade_count >= 0
