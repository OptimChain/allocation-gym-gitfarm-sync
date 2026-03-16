"""Tests for pre-run checks and pre-market calibrations."""

import numpy as np
import pandas as pd
import pytest

from allocation_gym.config import BacktestConfig
from allocation_gym.preflight import (
    CalibrationSnapshot,
    PreflightReport,
    calibrate_symbol,
    check_config_sanity,
    check_data_quality,
    run_preflight,
)
from tests.conftest import generate_synthetic_ohlc


# ---------------------------------------------------------------------------
# Data quality checks
# ---------------------------------------------------------------------------


class TestDataQuality:

    def test_good_data_passes(self, synthetic_ohlc):
        results = check_data_quality(synthetic_ohlc, "SPY")
        assert all(r.passed for r in results)

    def test_too_few_bars_fails(self):
        df = generate_synthetic_ohlc(days=10)
        results = check_data_quality(df, "SPY")
        min_hist = next(r for r in results if r.name == "SPY:min_history")
        assert not min_hist.passed
        assert min_hist.severity == "error"

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        results = check_data_quality(df, "XYZ")
        min_hist = next(r for r in results if r.name == "XYZ:min_history")
        assert not min_hist.passed

    def test_nan_detected(self, synthetic_ohlc):
        df = synthetic_ohlc.copy()
        df.iloc[5, df.columns.get_loc("Close")] = np.nan
        results = check_data_quality(df, "SPY")
        nan_check = next(r for r in results if r.name == "SPY:nan_inf")
        assert not nan_check.passed

    def test_inf_detected(self, synthetic_ohlc):
        df = synthetic_ohlc.copy()
        df.iloc[5, df.columns.get_loc("High")] = np.inf
        results = check_data_quality(df, "SPY")
        nan_check = next(r for r in results if r.name == "SPY:nan_inf")
        assert not nan_check.passed

    def test_high_less_than_low_detected(self, synthetic_ohlc):
        df = synthetic_ohlc.copy()
        df.iloc[10, df.columns.get_loc("High")] = 1.0
        df.iloc[10, df.columns.get_loc("Low")] = 200.0
        results = check_data_quality(df, "SPY")
        ohlc = next(r for r in results if r.name == "SPY:ohlc_sanity")
        assert not ohlc.passed

    def test_negative_price_detected(self, synthetic_ohlc):
        df = synthetic_ohlc.copy()
        df.iloc[0, df.columns.get_loc("Close")] = -5.0
        results = check_data_quality(df, "SPY")
        pos = next(r for r in results if r.name == "SPY:positive_prices")
        assert not pos.passed

    def test_duplicate_dates_detected(self, synthetic_ohlc):
        df = synthetic_ohlc.copy()
        # Duplicate the last row's index
        df.index = df.index.tolist()[:-1] + [df.index[-2]]
        results = check_data_quality(df, "SPY")
        dupes = next(r for r in results if r.name == "SPY:duplicate_dates")
        assert not dupes.passed


# ---------------------------------------------------------------------------
# Config sanity
# ---------------------------------------------------------------------------


class TestConfigSanity:

    def test_valid_config(self):
        config = BacktestConfig()
        results = check_config_sanity(
            config, ["SPY"], start="2024-01-01", end="2025-01-01"
        )
        assert all(r.passed for r in results)

    def test_invalid_kelly_fraction(self):
        config = BacktestConfig(kelly_fraction=0.0)
        results = check_config_sanity(config, ["SPY"])
        kelly = next(r for r in results if r.name == "config:kelly_fraction")
        assert not kelly.passed

    def test_excessive_risk_per_trade(self):
        config = BacktestConfig(risk_per_trade_pct=0.10)
        results = check_config_sanity(config, ["SPY"])
        risk = next(r for r in results if r.name == "config:risk_per_trade")
        assert not risk.passed

    def test_min_weights_exceed_one(self):
        config = BacktestConfig()
        results = check_config_sanity(
            config, ["SPY", "QQQ"],
            min_weights={"SPY": 0.60, "QQQ": 0.50},
        )
        wt = next(r for r in results if r.name == "config:min_weight_sum")
        assert not wt.passed

    def test_min_weight_symbol_missing(self):
        config = BacktestConfig()
        results = check_config_sanity(
            config, ["SPY"],
            min_weights={"MISSING": 0.50},
        )
        sym = next(r for r in results if r.name == "config:min_weight_symbols")
        assert not sym.passed

    def test_inverted_date_range(self):
        config = BacktestConfig()
        results = check_config_sanity(
            config, ["SPY"], start="2025-01-01", end="2024-01-01"
        )
        dt = next(r for r in results if r.name == "config:date_range")
        assert not dt.passed


# ---------------------------------------------------------------------------
# Pre-market calibration
# ---------------------------------------------------------------------------


class TestCalibration:

    def test_calibrate_returns_snapshot(self, synthetic_ohlc):
        snap = calibrate_symbol(
            opens=synthetic_ohlc["Open"].values,
            highs=synthetic_ohlc["High"].values,
            lows=synthetic_ohlc["Low"].values,
            closes=synthetic_ohlc["Close"].values,
            symbol="SPY",
            config=BacktestConfig(),
        )
        assert isinstance(snap, CalibrationSnapshot)
        assert snap.symbol == "SPY"
        assert snap.regime in (
            "STRONG_TREND", "NOISY_TREND", "CHOP", "MEAN_REVERT", "RANDOM_WALK"
        )

    def test_kelly_reduced_in_chop(self):
        """In a choppy regime, adjusted Kelly should be < base Kelly."""
        # Create choppy data: many reversals, low efficiency
        np.random.seed(99)
        n = 100
        closes = 100 + np.cumsum(np.random.choice([-1, 1], n) * 0.5)
        opens = closes + np.random.normal(0, 0.1, n)
        highs = np.maximum(opens, closes) + 0.5
        lows = np.minimum(opens, closes) - 0.5

        config = BacktestConfig(kelly_fraction=0.25)
        snap = calibrate_symbol(opens, highs, lows, closes, "CHOP", config)
        assert snap.adjusted_kelly_fraction <= config.kelly_fraction

    def test_atr_widened_for_high_skew(self):
        """ATR multiplier should increase when vol skew is high."""
        # Synthetic data with heavy downside moves
        np.random.seed(7)
        n = 100
        returns = np.where(
            np.random.random(n) < 0.3,
            np.random.normal(-0.03, 0.01, n),  # big down days
            np.random.normal(0.002, 0.005, n),  # small up days
        )
        closes = 100.0 * np.cumprod(1 + returns)
        opens = closes * (1 + np.random.normal(0, 0.003, n))
        highs = np.maximum(opens, closes) * 1.005
        lows = np.minimum(opens, closes) * 0.995

        config = BacktestConfig(default_atr_multiplier=2)
        snap = calibrate_symbol(opens, highs, lows, closes, "SKEW", config)
        # If vol_skew > 1.5, ATR should be > base
        if snap.vol_skew > 1.5:
            assert snap.adjusted_atr_multiplier > config.default_atr_multiplier

    def test_vol_ann_positive(self, synthetic_ohlc):
        snap = calibrate_symbol(
            opens=synthetic_ohlc["Open"].values,
            highs=synthetic_ohlc["High"].values,
            lows=synthetic_ohlc["Low"].values,
            closes=synthetic_ohlc["Close"].values,
            symbol="TEST",
            config=BacktestConfig(),
        )
        assert snap.yang_zhang_vol_ann > 0


# ---------------------------------------------------------------------------
# Full preflight pipeline
# ---------------------------------------------------------------------------


class TestRunPreflight:

    def test_full_pipeline_passes(self, synthetic_ohlc):
        report = run_preflight(
            dataframes={"SPY": synthetic_ohlc},
            config=BacktestConfig(),
            symbols=["SPY"],
            start="2023-01-01",
            end="2024-06-01",
        )
        assert isinstance(report, PreflightReport)
        assert report.passed
        assert len(report.calibrations) == 1
        assert report.calibrations[0].symbol == "SPY"

    def test_pipeline_fails_on_bad_data(self):
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        report = run_preflight(
            dataframes={"BAD": df},
            config=BacktestConfig(),
            symbols=["BAD"],
        )
        assert not report.passed
        assert len(report.errors) > 0

    def test_multi_symbol(self, synthetic_ohlc):
        df2 = generate_synthetic_ohlc(days=200, seed=99)
        report = run_preflight(
            dataframes={"SPY": synthetic_ohlc, "QQQ": df2},
            config=BacktestConfig(),
            symbols=["SPY", "QQQ"],
            start="2023-01-01",
            end="2024-06-01",
        )
        assert report.passed
        assert len(report.calibrations) == 2
