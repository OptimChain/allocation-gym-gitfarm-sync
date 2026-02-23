"""Tests for the compare_iv_hv module (pure-Python Yang-Zhang and regime)."""

import math

from allocation_gym.compare_iv_hv import (
    _yang_zhang_vol_ann,
    _mean,
    _var,
    _variance_regime,
    _generate_demo_data,
    compute_rolling_hv,
)


# ── Helper tests ──

def test_mean_basic():
    assert _mean([1.0, 2.0, 3.0]) == 2.0
    assert _mean([]) == 0.0


def test_var_basic():
    # Var of [1, 2, 3] with ddof=1 = 1.0
    assert abs(_var([1.0, 2.0, 3.0]) - 1.0) < 1e-10
    assert _var([]) == 0.0
    assert _var([5.0]) == 0.0


# ── Yang-Zhang Vol ──

def test_yz_vol_positive():
    """Yang-Zhang vol should be positive for non-trivial price data."""
    opens = [100.0, 101.0, 100.5, 102.0, 101.5]
    highs = [102.0, 103.0, 102.5, 104.0, 103.5]
    lows = [99.0, 100.0, 99.5, 101.0, 100.5]
    closes = [101.0, 100.5, 102.0, 101.5, 103.0]
    prev_closes = [99.5, 101.0, 100.5, 102.0, 101.5]

    vol = _yang_zhang_vol_ann(opens, highs, lows, closes, prev_closes)
    assert vol > 0
    # For small-cap ETF-like data, annualized vol should be reasonable
    assert vol < 5.0  # Not absurdly high


def test_yz_vol_short_data():
    """Fewer than 3 bars should return 0."""
    assert _yang_zhang_vol_ann([100], [102], [99], [101], [99]) == 0.0
    assert _yang_zhang_vol_ann([100, 101], [102, 103], [99, 100],
                               [101, 102], [99, 101]) == 0.0


def test_yz_vol_scales_with_trading_days():
    """Vol should scale with sqrt(trading_days)."""
    opens = [100.0, 101.0, 100.5, 102.0, 101.5]
    highs = [102.0, 103.0, 102.5, 104.0, 103.5]
    lows = [99.0, 100.0, 99.5, 101.0, 100.5]
    closes = [101.0, 100.5, 102.0, 101.5, 103.0]
    prev_closes = [99.5, 101.0, 100.5, 102.0, 101.5]

    vol_252 = _yang_zhang_vol_ann(opens, highs, lows, closes, prev_closes, 252)
    vol_365 = _yang_zhang_vol_ann(opens, highs, lows, closes, prev_closes, 365)
    # Should scale as sqrt(365/252)
    ratio = vol_365 / vol_252
    expected_ratio = math.sqrt(365 / 252)
    assert abs(ratio - expected_ratio) < 0.01


# ── Variance Regime ──

def test_regime_returns_valid():
    opens = [100.0, 101.0, 100.5, 102.0, 101.5, 103.0]
    highs = [102.0, 103.0, 102.5, 104.0, 103.5, 105.0]
    lows = [99.0, 100.0, 99.5, 101.0, 100.5, 102.0]
    closes = [101.0, 100.5, 102.0, 101.5, 103.0, 104.0]
    prev_closes = [99.5, 101.0, 100.5, 102.0, 101.5, 103.0]

    result = _variance_regime(opens, highs, lows, closes, prev_closes)
    assert result["regime"] in {
        "STRONG_TREND", "NOISY_TREND", "RANDOM_WALK", "CHOP", "MEAN_REVERT",
    }
    assert 0.0 <= result["efficiency_ratio"] <= 1.0
    assert result["variance_ratio"] > 0
    assert result["vol_of_vol"] >= 0


# ── Demo Data Generation ──

def test_demo_data_structure():
    """Demo data should have correct structure and reasonable values."""
    data, opts = _generate_demo_data()

    # Price data
    assert len(data["dates"]) == len(data["Close"])
    assert len(data["dates"]) > 250
    assert all(c > 0 for c in data["Close"])
    assert all(h >= max(o, c) for o, h, c in
               zip(data["Open"], data["High"], data["Close"]))
    assert all(lo <= min(o, c) for o, lo, c in
               zip(data["Open"], data["Low"], data["Close"]))

    # Options data
    assert opts["spot_price"] > 0
    assert len(opts["expirations"]) == 9
    assert all(iv > 0 for iv in opts["atm_iv_mid"])
    assert all(dte > 0 for dte in opts["days_to_exp"])
    assert len(opts["iv_skew"]) == 4


# ── Rolling HV ──

def test_rolling_hv_structure():
    """Rolling HV should have correct length and reasonable values."""
    data, _ = _generate_demo_data()

    hv = compute_rolling_hv(
        data["Open"], data["High"], data["Low"], data["Close"],
        windows=[20, 60],
    )

    assert "hv_20" in hv
    assert "hv_60" in hv
    assert len(hv["hv_20"]) == len(data["Close"])

    # First 20 entries should be None
    assert all(v is None for v in hv["hv_20"][:20])
    # After that, values should be positive annualized vols
    valid = [v for v in hv["hv_20"] if v is not None]
    assert len(valid) > 0
    assert all(0 < v < 2.0 for v in valid)  # Vol between 0% and 200%
