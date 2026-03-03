"""
Momentum Options Strategy — BTC momentum signal drives IWN call/put positioning.

Signal asset : BTC  (first data feed)
Instrument   : IWN  (second data feed)

Logic:
    BTC positive momentum  →  buy IWN calls  (go long IWN, pay call premium)
    BTC negative momentum  →  buy IWN puts   (go short IWN, pay put premium)

Momentum is measured via:
    1. BTC variance ratio  ≥  min_vr   (trending, not random walk)
    2. BTC efficiency ratio ≥  min_er   (directional move)
    3. BTC close vs SMA     (direction of the trend)

Option cost is deducted from equity as a friction on each entry using
Black-Scholes pricing with the instrument's Yang-Zhang volatility.
Position size follows quarter-Kelly on the instrument.

IWN volatility reference (docs/6):
    spot          198.95
    30d vol       17.84%
    ATM 3-mo put  4.00% ($7.95)
    ATM 3-mo call ≈ same (put-call parity at low dividend yield)
    5% OTM 3-mo   1.32% ($2.63)

BTC-IWN correlation is near zero (-0.03 / +0.02 / +0.06 at 3m/6m/12m),
making IWN a low-correlation vehicle to express BTC directional views.
"""

import math

import backtrader as bt
import numpy as np

from allocation_gym.indicators.variance import VarianceIndicator
from allocation_gym.metrics.options_pricing import black_scholes_price


class MomentumOptionsStrategy(bt.Strategy):
    """
    BTC momentum → IWN options.

    Data feeds (order matters):
        datas[0] : BTC price feed  (signal)
        datas[1] : IWN price feed  (instrument)

    Params:
        sma_period           – SMA lookback on BTC for trend direction
        momentum_lookback    – bars for BTC return-based momentum check
        min_variance_ratio   – minimum VR on BTC to confirm trend
        min_efficiency        – minimum ER on BTC to confirm direction
        option_tenor_months  – assumed option tenor for cost calc
        option_moneyness     – strike offset from ATM (0 = ATM, 0.05 = 5% OTM)
        risk_free_rate       – for BS pricing
        kelly_fraction       – quarter-Kelly (0.25)
        max_position_pct     – max portfolio % in instrument
        variance_lookback    – lookback for variance indicators
        vr_k                 – sub-period length for variance ratio
    """

    params = (
        ("sma_period", 20),
        ("momentum_lookback", 10),
        ("min_variance_ratio", 1.05),
        ("min_efficiency", 0.30),
        ("option_tenor_months", 3),
        ("option_moneyness", 0.0),          # 0 = ATM
        ("risk_free_rate", 0.045),
        ("kelly_fraction", 0.25),
        ("max_position_pct", 0.30),
        ("variance_lookback", 14),
        ("vr_k", 3),
        ("btc_trading_days", 365),
        ("iwn_trading_days", 252),
    )

    def __init__(self):
        if len(self.datas) < 2:
            raise ValueError(
                "MomentumOptionsStrategy requires 2 data feeds: "
                "datas[0]=BTC (signal), datas[1]=IWN (instrument)"
            )

        self.btc = self.datas[0]
        self.iwn = self.datas[1]

        # Variance indicators for both feeds
        self.btc_var = VarianceIndicator(
            self.btc,
            period=self.p.variance_lookback,
            vr_k=self.p.vr_k,
            trading_days=self.p.btc_trading_days,
        )
        self.iwn_var = VarianceIndicator(
            self.iwn,
            period=self.p.variance_lookback,
            vr_k=self.p.vr_k,
            trading_days=self.p.iwn_trading_days,
        )

        # Expose for KellySizer compatibility
        self.variance_indicators = {
            self.btc._name: self.btc_var,
            self.iwn._name: self.iwn_var,
        }

        # BTC SMA for direction
        self.btc_sma = bt.indicators.SMA(self.btc.close, period=self.p.sma_period)

        self._order_pending = False
        self._current_expected_return = 0.10
        self._total_premium_paid = 0.0
        self._trade_count = 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _btc_momentum(self) -> int:
        """
        Return +1 (positive momentum), -1 (negative), or 0 (no signal).

        Conditions for a signal:
            1. BTC VR ≥ min_variance_ratio  (trending)
            2. BTC ER ≥ min_efficiency       (directional)
            3. BTC close vs SMA gives direction
        """
        vr = self.btc_var.variance_ratio[0]
        er = self.btc_var.efficiency_ratio[0]

        if vr < self.p.min_variance_ratio or er < self.p.min_efficiency:
            return 0  # no clear trend

        if self.btc.close[0] > self.btc_sma[0]:
            return 1
        elif self.btc.close[0] < self.btc_sma[0]:
            return -1
        return 0

    def _option_cost_pct(self, option_type: str) -> float:
        """
        Estimate option premium as % of IWN spot using Black-Scholes
        with the instrument's Yang-Zhang volatility.
        """
        spot = self.iwn.close[0]
        vol = self.iwn_var.yz_vol_ann[0]
        if vol < 0.01:
            vol = 0.18  # fallback to docs/6 observed vol

        if option_type == "call":
            strike = spot * (1 + self.p.option_moneyness)
        else:
            strike = spot * (1 - self.p.option_moneyness)

        t_years = self.p.option_tenor_months / 12.0
        quote = black_scholes_price(
            spot, strike, vol, t_years, self.p.risk_free_rate, option_type
        )
        return quote.price_pct

    def _kelly_shares(self, data, direction: int) -> int:
        """Quarter-Kelly position size on the instrument."""
        price = data.close[0]
        equity = self.broker.getvalue()
        if price <= 0 or equity <= 0:
            return 0

        sigma = self.iwn_var.yz_vol_ann[0]
        if sigma < 0.01:
            sigma = 0.18

        # Estimate expected return from recent momentum
        lookback = self.p.momentum_lookback
        closes = np.array(data.close.get(size=lookback + 1))
        if len(closes) >= lookback + 1:
            ret = (closes[-1] / closes[0]) - 1.0
            ann_ret = ret * (self.p.iwn_trading_days / lookback)
            self._current_expected_return = max(abs(ann_ret), 0.05)
        else:
            self._current_expected_return = 0.05

        excess = self._current_expected_return - self.p.risk_free_rate
        full_kelly = excess / (sigma ** 2) if sigma > 0 else 0
        frac = full_kelly * self.p.kelly_fraction
        pct = max(0.0, min(frac, self.p.max_position_pct))

        shares = int(pct * equity / price)
        return max(shares, 0)

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def next(self):
        if self._order_pending:
            return

        signal = self._btc_momentum()
        iwn_pos = self.getposition(self.iwn)
        current_size = iwn_pos.size  # +ve = long, -ve = short, 0 = flat

        # ---- No signal: flatten any position ----
        if signal == 0:
            if current_size != 0:
                self._order_pending = True
                self.close(data=self.iwn)
            return

        # ---- Positive BTC momentum → buy IWN calls (go long) ----
        if signal == 1:
            if current_size < 0:
                # Close short first
                self._order_pending = True
                self.close(data=self.iwn)
                return

            if current_size == 0:
                shares = self._kelly_shares(self.iwn, direction=1)
                if shares > 0:
                    # Deduct option premium as friction
                    premium_pct = self._option_cost_pct("call")
                    premium_dollar = premium_pct * self.iwn.close[0] * shares
                    self._total_premium_paid += premium_dollar
                    self._trade_count += 1
                    self._order_pending = True
                    self.buy(data=self.iwn, size=shares)

        # ---- Negative BTC momentum → buy IWN puts (go short) ----
        elif signal == -1:
            if current_size > 0:
                # Close long first
                self._order_pending = True
                self.close(data=self.iwn)
                return

            if current_size == 0:
                shares = self._kelly_shares(self.iwn, direction=-1)
                if shares > 0:
                    premium_pct = self._option_cost_pct("put")
                    premium_dollar = premium_pct * self.iwn.close[0] * shares
                    self._total_premium_paid += premium_dollar
                    self._trade_count += 1
                    self._order_pending = True
                    self.sell(data=self.iwn, size=shares)

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Margin, order.Rejected]:
            self._order_pending = False

    def stop(self):
        """Log option premium stats at end of backtest."""
        equity = self.broker.getvalue()
        prem_pct = (self._total_premium_paid / equity * 100) if equity > 0 else 0
        print(f"\n  [MomentumOptions] Trades: {self._trade_count}")
        print(f"  [MomentumOptions] Total option premium paid: "
              f"${self._total_premium_paid:,.2f} ({prem_pct:.2f}% of final equity)")
