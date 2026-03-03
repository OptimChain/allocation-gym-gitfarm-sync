"""
Options Pricing — Black-Scholes pricing using Yang-Zhang volatility.

Provides IWN volatility metrics and option cost estimates for the
BTC momentum options strategy.  Works standalone with numpy/scipy.
"""

import math
from dataclasses import dataclass

import numpy as np

try:
    from scipy.stats import norm
except ImportError:  # allow running without scipy for basic vol metrics
    norm = None


@dataclass
class OptionQuote:
    """Single option price + greeks."""

    price: float = 0.0
    price_pct: float = 0.0  # price as % of spot
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0


@dataclass
class VolatilitySurface:
    """Summary volatility metrics used for option pricing."""

    spot: float = 0.0
    vol_30d: float = 0.0       # 30-day Yang-Zhang annualised vol
    vol_60d: float = 0.0       # 60-day Yang-Zhang annualised vol
    vol_skew: float = 1.0      # downside / upside semivariance ratio
    vol_of_vol: float = 0.0    # volatility-of-volatility
    downside_semivol: float = 0.0
    upside_semivol: float = 0.0


def black_scholes_price(
    spot: float,
    strike: float,
    vol: float,
    t_years: float,
    r: float = 0.045,
    option_type: str = "call",
) -> OptionQuote:
    """
    Black-Scholes European option price and greeks.

    Parameters
    ----------
    spot : float  – current underlying price
    strike : float  – option strike price
    vol : float  – annualised volatility (e.g. 0.18 for 18%)
    t_years : float  – time to expiry in years
    r : float  – risk-free rate (annualised)
    option_type : str  – "call" or "put"

    Returns
    -------
    OptionQuote with price, price_pct, delta, gamma, theta, vega
    """
    if norm is None:
        raise ImportError("scipy is required for Black-Scholes pricing")

    if spot <= 0 or strike <= 0 or vol <= 0 or t_years <= 0:
        return OptionQuote()

    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * vol ** 2) * t_years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    discount = math.exp(-r * t_years)

    if option_type == "call":
        price = spot * norm.cdf(d1) - strike * discount * norm.cdf(d2)
        delta = norm.cdf(d1)
    else:
        price = strike * discount * norm.cdf(-d2) - spot * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0

    gamma = norm.pdf(d1) / (spot * vol * sqrt_t)
    vega = spot * norm.pdf(d1) * sqrt_t / 100  # per 1% vol move
    theta = (
        -(spot * norm.pdf(d1) * vol) / (2 * sqrt_t)
        - r * strike * discount * norm.cdf(d2 if option_type == "call" else -d2)
        * (1 if option_type == "call" else -1)
    ) / 365  # daily theta

    return OptionQuote(
        price=round(price, 4),
        price_pct=round(price / spot, 6) if spot > 0 else 0.0,
        delta=round(delta, 4),
        gamma=round(gamma, 6),
        theta=round(theta, 4),
        vega=round(vega, 4),
    )


def build_strike_ladder(
    spot: float,
    vol: float,
    r: float = 0.045,
    otm_steps: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20),
    tenors_months: tuple[int, ...] = (1, 3, 6, 9, 12),
    option_type: str = "put",
) -> list[dict]:
    """
    Build a strike-by-tenor pricing grid (mirrors docs/6 format).

    Returns list of dicts with keys:
        strike, moneyness, <tenor>_pct, <tenor>_price for each tenor.
    """
    rows = []
    for step in otm_steps:
        if option_type == "put":
            strike = spot * (1 - step)
        else:
            strike = spot * (1 + step)

        row = {
            "strike": round(strike, 4),
            "moneyness": "ATM" if step == 0 else f"{int(step*100)}% OTM",
        }
        for m in tenors_months:
            t = m / 12.0
            q = black_scholes_price(spot, strike, vol, t, r, option_type)
            row[f"put_{m}mo_pct" if option_type == "put" else f"call_{m}mo_pct"] = q.price_pct
            row[f"put_{m}mo_price" if option_type == "put" else f"call_{m}mo_price"] = q.price

        rows.append(row)
    return rows


def compute_volatility_surface(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trading_days: int = 252,
) -> VolatilitySurface:
    """
    Compute IWN-style volatility surface from OHLC arrays.

    Uses Yang-Zhang variance at 30-day and 60-day lookbacks plus
    semivariance decomposition for skew-adjusted pricing.
    """
    from allocation_gym.metrics.variance_metrics import VarianceMetrics

    spot = float(closes[-1]) if len(closes) > 0 else 0.0

    # 30-day vol
    vm30 = VarianceMetrics.compute(
        opens, highs, lows, closes,
        period=min(30, len(closes) - 1),
        trading_days=trading_days,
    )

    # 60-day vol
    vm60 = VarianceMetrics.compute(
        opens, highs, lows, closes,
        period=min(60, len(closes) - 1),
        trading_days=trading_days,
    )

    return VolatilitySurface(
        spot=spot,
        vol_30d=vm30.yang_zhang_vol_ann,
        vol_60d=vm60.yang_zhang_vol_ann,
        vol_skew=vm30.vol_skew,
        vol_of_vol=vm30.vol_of_vol,
        downside_semivol=vm30.downside_semivol,
        upside_semivol=vm30.upside_semivol,
    )
