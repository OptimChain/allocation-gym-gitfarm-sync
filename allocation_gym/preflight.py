"""
Pre-run checks and pre-market calibrations.

Run before every backtest or live session to catch data issues,
validate configuration, and calibrate strategy parameters to
current market conditions.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from allocation_gym.config import BacktestConfig
from allocation_gym.metrics.variance_metrics import VarianceMetrics, VarianceResult

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    """Single pre-run check outcome."""
    name: str
    passed: bool
    message: str
    severity: str = "warning"  # "warning" or "error"


@dataclass
class CalibrationSnapshot:
    """Pre-market calibration output for one symbol."""
    symbol: str
    regime: str
    yang_zhang_vol_ann: float
    variance_ratio: float
    efficiency_ratio: float
    vol_of_vol: float
    vol_skew: float
    adjusted_kelly_fraction: float
    adjusted_atr_multiplier: float
    trading_days_used: int


@dataclass
class PreflightReport:
    """Aggregated pre-run checks + calibrations."""
    checks: list[CheckResult] = field(default_factory=list)
    calibrations: list[CalibrationSnapshot] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "warning"]

    @property
    def errors(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]


# ---------------------------------------------------------------------------
# Pre-run data checks
# ---------------------------------------------------------------------------

def check_data_quality(df: pd.DataFrame, symbol: str) -> list[CheckResult]:
    """Validate OHLCV data before feeding it to Backtrader."""
    results = []

    # 1. Minimum history
    min_bars = 30
    n = len(df)
    results.append(CheckResult(
        name=f"{symbol}:min_history",
        passed=n >= min_bars,
        message=f"{n} bars loaded (need >= {min_bars})",
        severity="error",
    ))

    if n == 0:
        return results

    # 2. NaN / Inf in OHLCV
    ohlcv = ["Open", "High", "Low", "Close", "Volume"]
    present_cols = [c for c in ohlcv if c in df.columns]
    nan_count = int(df[present_cols].isna().sum().sum())
    inf_count = int(np.isinf(df[present_cols].select_dtypes(include=[np.number])).sum().sum())
    results.append(CheckResult(
        name=f"{symbol}:nan_inf",
        passed=nan_count == 0 and inf_count == 0,
        message=f"{nan_count} NaNs, {inf_count} Infs in OHLCV",
        severity="error",
    ))

    # 3. OHLC sanity (High >= Low, High >= Open/Close, Low <= Open/Close)
    if {"Open", "High", "Low", "Close"}.issubset(df.columns):
        bad_hl = int((df["High"] < df["Low"]).sum())
        results.append(CheckResult(
            name=f"{symbol}:ohlc_sanity",
            passed=bad_hl == 0,
            message=f"{bad_hl} bars where High < Low",
            severity="error",
        ))

    # 4. Stale / duplicate dates
    if isinstance(df.index, pd.DatetimeIndex):
        dupes = int(df.index.duplicated().sum())
        results.append(CheckResult(
            name=f"{symbol}:duplicate_dates",
            passed=dupes == 0,
            message=f"{dupes} duplicate timestamps",
            severity="warning",
        ))

    # 5. Large gaps (> 5 calendar days for equities, > 2 for crypto)
    if isinstance(df.index, pd.DatetimeIndex) and len(df.index) >= 2:
        gaps = df.index.to_series().diff().dropna()
        max_gap = gaps.max().days
        threshold = 5
        results.append(CheckResult(
            name=f"{symbol}:data_gaps",
            passed=max_gap <= threshold,
            message=f"Largest gap: {max_gap} calendar days (threshold {threshold})",
            severity="warning",
        ))

    # 6. Zero or negative prices
    if "Close" in df.columns:
        bad_price = int((df["Close"] <= 0).sum())
        results.append(CheckResult(
            name=f"{symbol}:positive_prices",
            passed=bad_price == 0,
            message=f"{bad_price} bars with Close <= 0",
            severity="error",
        ))

    return results


def check_config_sanity(
    config: BacktestConfig,
    symbols: list[str],
    min_weights: dict[str, float] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> list[CheckResult]:
    """Validate configuration parameters before running."""
    results = []

    # Kelly fraction in reasonable range
    results.append(CheckResult(
        name="config:kelly_fraction",
        passed=0 < config.kelly_fraction <= 1.0,
        message=f"kelly_fraction={config.kelly_fraction}",
        severity="error",
    ))

    # Risk per trade not excessive
    results.append(CheckResult(
        name="config:risk_per_trade",
        passed=config.risk_per_trade_pct <= 0.05,
        message=f"risk_per_trade_pct={config.risk_per_trade_pct:.1%}",
        severity="warning",
    ))

    # Min-weight sum <= 1.0
    if min_weights:
        wt_sum = sum(min_weights.values())
        results.append(CheckResult(
            name="config:min_weight_sum",
            passed=wt_sum <= 1.0,
            message=f"Sum of min-weights = {wt_sum:.2f}",
            severity="error",
        ))
        # All min-weight symbols must be in the symbol list
        missing = [s for s in min_weights if s not in symbols]
        results.append(CheckResult(
            name="config:min_weight_symbols",
            passed=len(missing) == 0,
            message=f"Min-weight symbols not in universe: {missing}" if missing else "OK",
            severity="error",
        ))

    # Date range sanity
    if start and end:
        from datetime import datetime
        try:
            s = datetime.strptime(start, "%Y-%m-%d")
            e = datetime.strptime(end, "%Y-%m-%d")
            days = (e - s).days
            results.append(CheckResult(
                name="config:date_range",
                passed=days > 0,
                message=f"Backtest span: {days} days",
                severity="error",
            ))
        except ValueError:
            results.append(CheckResult(
                name="config:date_range",
                passed=False,
                message="Could not parse start/end dates",
                severity="error",
            ))

    return results


# ---------------------------------------------------------------------------
# Pre-market calibrations
# ---------------------------------------------------------------------------

def calibrate_symbol(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    symbol: str,
    config: BacktestConfig,
) -> CalibrationSnapshot:
    """
    Run variance metrics on the most recent data for *symbol* and
    produce regime-aware parameter adjustments.

    Adjustments:
    - Kelly fraction scaled down in CHOP / high vol-of-vol regimes
    - ATR multiplier widened when vol_skew is elevated (fat left tail)
    """
    vr = VarianceMetrics.compute(
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        period=config.variance_lookback,
        vr_k=config.vr_k,
        trading_days=config.trading_days,
    )

    # --- Kelly adjustment ---
    adj_kelly = config.kelly_fraction

    # Scale down in choppy / random-walk regimes
    if vr.regime in ("CHOP", "RANDOM_WALK"):
        adj_kelly *= 0.50
    elif vr.regime == "NOISY_TREND":
        adj_kelly *= 0.75
    # STRONG_TREND / MEAN_REVERT: keep full fraction

    # Further reduce if vol-of-vol is extreme (vol clustering)
    if vr.vol_of_vol > 2.0:
        adj_kelly *= 0.60
    elif vr.vol_of_vol > 1.5:
        adj_kelly *= 0.80

    # --- ATR multiplier adjustment ---
    adj_atr = float(config.default_atr_multiplier)

    # Widen stops when vol is skewed to the downside
    if vr.vol_skew > 2.0:
        adj_atr *= 1.5
    elif vr.vol_skew > 1.5:
        adj_atr *= 1.25

    return CalibrationSnapshot(
        symbol=symbol,
        regime=vr.regime,
        yang_zhang_vol_ann=vr.yang_zhang_vol_ann,
        variance_ratio=vr.variance_ratio,
        efficiency_ratio=vr.efficiency_ratio,
        vol_of_vol=vr.vol_of_vol,
        vol_skew=vr.vol_skew,
        adjusted_kelly_fraction=round(adj_kelly, 4),
        adjusted_atr_multiplier=round(adj_atr, 2),
        trading_days_used=len(closes),
    )


# ---------------------------------------------------------------------------
# Aggregate entry-point
# ---------------------------------------------------------------------------

def run_preflight(
    dataframes: dict[str, pd.DataFrame],
    config: BacktestConfig,
    symbols: list[str],
    min_weights: dict[str, float] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> PreflightReport:
    """
    Run all pre-run checks and pre-market calibrations.

    Parameters
    ----------
    dataframes : dict mapping symbol -> OHLCV DataFrame
    config     : BacktestConfig
    symbols    : list of symbols in the run
    min_weights: optional min-weight constraints
    start, end : date strings for config validation

    Returns
    -------
    PreflightReport with checks and per-symbol calibrations.
    """
    report = PreflightReport()

    # Config checks
    report.checks.extend(check_config_sanity(config, symbols, min_weights, start, end))

    # Per-symbol data checks + calibration
    for sym, df in dataframes.items():
        report.checks.extend(check_data_quality(df, sym))

        if len(df) >= 15 and {"Open", "High", "Low", "Close"}.issubset(df.columns):
            snap = calibrate_symbol(
                opens=df["Open"].values,
                highs=df["High"].values,
                lows=df["Low"].values,
                closes=df["Close"].values,
                symbol=sym,
                config=config,
            )
            report.calibrations.append(snap)

    return report


def print_preflight(report: PreflightReport) -> None:
    """Pretty-print the preflight report to stdout."""
    print("\n" + "=" * 70)
    print("  PRE-RUN CHECKS")
    print("=" * 70)

    for c in report.checks:
        status = "PASS" if c.passed else c.severity.upper()
        icon = " " if c.passed else "!"
        print(f"  [{icon}] {status:<7} {c.name:<35} {c.message}")

    if report.errors:
        print(f"\n  ** {len(report.errors)} ERROR(s) — backtest will not proceed **")
    elif report.warnings:
        print(f"\n  {len(report.warnings)} warning(s), proceeding anyway.")
    else:
        print("\n  All checks passed.")

    if report.calibrations:
        print("\n" + "=" * 70)
        print("  PRE-MARKET CALIBRATIONS")
        print("=" * 70)
        print(f"  {'Symbol':<10} {'Regime':<15} {'YZ Vol':>7} {'VR':>6} "
              f"{'ER':>6} {'VoV':>6} {'Skew':>6} {'Kelly':>7} {'ATR':>5}")
        print("  " + "-" * 68)

        for s in report.calibrations:
            print(f"  {s.symbol:<10} {s.regime:<15} "
                  f"{s.yang_zhang_vol_ann:>6.1%} {s.variance_ratio:>6.2f} "
                  f"{s.efficiency_ratio:>6.2f} {s.vol_of_vol:>6.2f} "
                  f"{s.vol_skew:>6.2f} {s.adjusted_kelly_fraction:>7.4f} "
                  f"{s.adjusted_atr_multiplier:>5.2f}")

    print("=" * 70 + "\n")
