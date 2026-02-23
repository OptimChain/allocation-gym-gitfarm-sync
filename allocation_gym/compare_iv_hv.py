"""
IWN Implied vs Historical Volatility comparison.

Fetches IWN (iShares Russell 2000 Value ETF) data via Yahoo Finance HTTP API
and compares:
  - Rolling historical volatility (Yang-Zhang) at multiple windows
  - Current ATM implied volatility from the options chain across expirations
  - IV-HV spread and vol risk premium analysis

No third-party dependencies beyond ``requests``.

Usage:
    python -m allocation_gym.compare_iv_hv [--days 365] [--csv output.csv]
    python -m allocation_gym.compare_iv_hv --demo          # offline sample data
"""

import argparse
import csv
import json
import math
import random
import time
from datetime import datetime, timedelta, date

import requests


_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}

TRADING_DAYS = 252


# ── Pure-Python Yang-Zhang Vol ─────────────────────────────────────────────

def _yang_zhang_vol_ann(
    opens: list,
    highs: list,
    lows: list,
    closes: list,
    prev_closes: list,
    trading_days: int = 252,
) -> float:
    """
    Compute annualized Yang-Zhang volatility from aligned OHLC + prev_close.

    Each input list has length n (the window size). prev_closes[i] is the
    close of the bar before bar i.
    """
    n = len(closes)
    if n < 3:
        return 0.0

    log_oc = [math.log(closes[i] / opens[i]) for i in range(n)]
    log_overnight = [math.log(opens[i] / prev_closes[i]) for i in range(n)]
    log_hc = [math.log(highs[i] / closes[i]) for i in range(n)]
    log_ho = [math.log(highs[i] / opens[i]) for i in range(n)]
    log_lc = [math.log(lows[i] / closes[i]) for i in range(n)]
    log_lo = [math.log(lows[i] / opens[i]) for i in range(n)]

    sigma2_overnight = _var(log_overnight)
    sigma2_oc = _var(log_oc)
    sigma2_rs = _mean(
        [log_hc[i] * log_ho[i] + log_lc[i] * log_lo[i] for i in range(n)]
    )

    k = 0.34 / (1.34 + (n + 1) / (n - 1)) if n > 1 else 0.34
    yz_var = sigma2_overnight + k * sigma2_oc + (1 - k) * sigma2_rs
    yz_var = max(yz_var, 1e-12)

    return math.sqrt(yz_var * trading_days)


def _mean(xs: list) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _var(xs: list) -> float:
    """Sample variance (ddof=1)."""
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _variance_regime(
    opens: list,
    highs: list,
    lows: list,
    closes: list,
    prev_closes: list,
    vr_k: int = 3,
) -> dict:
    """Compute variance ratio, efficiency ratio, vol-of-vol, vol skew, regime."""
    n = len(closes)
    log_returns = [math.log(closes[i] / prev_closes[i]) for i in range(n)]

    # Variance ratio
    var_1 = _var(log_returns) if len(log_returns) > 1 else 1e-12
    vr = 1.0
    if len(log_returns) >= vr_k:
        k_returns = [
            sum(log_returns[i:i + vr_k])
            for i in range(len(log_returns) - vr_k + 1)
        ]
        var_k = _var(k_returns) if len(k_returns) > 1 else var_1 * vr_k
        vr = var_k / (vr_k * var_1) if var_1 > 0 else 1.0

    # Efficiency ratio
    er = 0.0
    if n >= 2:
        net_move = abs(closes[-1] - closes[0])
        total_path = sum(abs(closes[i] - closes[i - 1]) for i in range(1, n))
        er = net_move / total_path if total_path > 0 else 0.0

    # Vol of vol
    vov = 0.0
    if len(log_returns) >= 5:
        daily_vars = [r ** 2 for r in log_returns]
        mean_var = _mean(daily_vars)
        std_var = math.sqrt(_var(daily_vars)) if len(daily_vars) > 1 else 0.0
        vov = std_var / mean_var if mean_var > 0 else 0.0

    # Semivariance / vol skew
    neg = [r ** 2 for r in log_returns if r < 0]
    pos = [r ** 2 for r in log_returns if r > 0]
    down_var = _mean(neg) if neg else 1e-12
    up_var = _mean(pos) if pos else 1e-12
    vol_skew = down_var / up_var if up_var > 0 else 1.0

    # Regime
    if vr > 1.10 and er > 0.60:
        regime = "STRONG_TREND"
    elif vr > 1.10:
        regime = "NOISY_TREND"
    elif vr < 0.90 and er < 0.30:
        regime = "CHOP"
    elif vr < 0.90:
        regime = "MEAN_REVERT"
    else:
        regime = "RANDOM_WALK"

    return {
        "variance_ratio": vr,
        "efficiency_ratio": er,
        "vol_of_vol": vov,
        "vol_skew": vol_skew,
        "regime": regime,
    }


# ── Data Loading ────────────────────────────────────────────────────────────

def load_iwn_daily(days: int = 365) -> dict:
    """
    Fetch daily OHLCV for IWN from Yahoo Finance chart API.

    Returns dict with lists: dates, Open, High, Low, Close, Volume.
    """
    end_ts = int(time.time())
    start_ts = end_ts - int(days * 1.6 * 86400)

    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/IWN"
        f"?period1={start_ts}&period2={end_ts}&interval=1d"
        f"&includeAdjustedClose=true"
    )
    resp = requests.get(url, headers=_HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    result = data["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]

    dates = []
    opens = []
    highs = []
    lows = []
    closes = []
    volume = []

    for i, ts in enumerate(timestamps):
        o = quote["open"][i]
        h = quote["high"][i]
        lo = quote["low"][i]
        c = quote["close"][i]
        v = quote["volume"][i]
        if o is None or h is None or lo is None or c is None:
            continue
        dates.append(datetime.utcfromtimestamp(ts))
        opens.append(float(o))
        highs.append(float(h))
        lows.append(float(lo))
        closes.append(float(c))
        volume.append(float(v) if v is not None else 0.0)

    # Trim to requested calendar days
    cutoff = datetime.now() - timedelta(days=days)
    trimmed = {
        "dates": [], "Open": [], "High": [], "Low": [], "Close": [], "Volume": [],
    }
    for i, d in enumerate(dates):
        if d >= cutoff:
            trimmed["dates"].append(d)
            trimmed["Open"].append(opens[i])
            trimmed["High"].append(highs[i])
            trimmed["Low"].append(lows[i])
            trimmed["Close"].append(closes[i])
            trimmed["Volume"].append(volume[i])

    if not trimmed["dates"]:
        raise RuntimeError("No IWN data returned from Yahoo Finance")

    return trimmed


def _yahoo_crumb_and_session() -> tuple:
    """Get Yahoo Finance crumb + session cookies for options API."""
    session = requests.Session()
    session.headers.update(_HEADERS)
    session.get("https://fc.yahoo.com/", timeout=15, allow_redirects=True)
    crumb_resp = session.get(
        "https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=15,
    )
    crumb = crumb_resp.text.strip()
    return crumb, session


def load_iwn_options() -> dict:
    """
    Fetch current IWN options chain from Yahoo Finance and extract ATM
    implied vol per expiration.
    """
    crumb, session = _yahoo_crumb_and_session()

    url = (
        f"https://query2.finance.yahoo.com/v7/finance/options/IWN"
        f"?crumb={crumb}"
    )
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    chain_data = data["optionChain"]["result"][0]
    spot = chain_data["quote"]["regularMarketPrice"]
    exp_timestamps = chain_data.get("expirationDates", [])

    today = datetime.now().date()

    results = {
        "expirations": [],
        "days_to_exp": [],
        "atm_iv_call": [],
        "atm_iv_put": [],
        "atm_iv_mid": [],
        "spot_price": spot,
        "iv_skew": {},
    }

    for exp_ts in exp_timestamps[:15]:
        exp_date = datetime.utcfromtimestamp(exp_ts).date()
        dte = (exp_date - today).days
        if dte < 7 or dte > 730:
            continue

        exp_url = (
            f"https://query2.finance.yahoo.com/v7/finance/options/IWN"
            f"?date={exp_ts}&crumb={crumb}"
        )
        try:
            exp_resp = session.get(exp_url, timeout=30)
            exp_resp.raise_for_status()
            exp_data = exp_resp.json()
        except Exception:
            continue

        options = exp_data["optionChain"]["result"][0].get("options", [])
        if not options:
            continue

        calls = options[0].get("calls", [])
        puts = options[0].get("puts", [])
        if not calls or not puts:
            continue

        # Find ATM strike
        call_strikes = [c["strike"] for c in calls]
        best_idx = min(
            range(len(call_strikes)), key=lambda j: abs(call_strikes[j] - spot)
        )
        atm_strike = call_strikes[best_idx]

        atm_call = [c for c in calls if c["strike"] == atm_strike]
        atm_put = [p for p in puts if p["strike"] == atm_strike]
        if not atm_call or not atm_put:
            continue

        call_iv = atm_call[0].get("impliedVolatility", 0)
        put_iv = atm_put[0].get("impliedVolatility", 0)
        if call_iv < 0.01 or put_iv < 0.01:
            continue

        results["expirations"].append(exp_date)
        results["days_to_exp"].append(dte)
        results["atm_iv_call"].append(call_iv)
        results["atm_iv_put"].append(put_iv)
        results["atm_iv_mid"].append((call_iv + put_iv) / 2)

        # Capture skew for nearest 4 expirations
        if len(results["iv_skew"]) < 4:
            call_map = {
                c["strike"]: c.get("impliedVolatility") for c in calls
            }
            put_map = {
                p["strike"]: p.get("impliedVolatility") for p in puts
            }
            all_strikes = sorted(
                set(list(call_map.keys()) + list(put_map.keys()))
            )

            skew = {"strikes": [], "call_iv": [], "put_iv": []}
            for s in all_strikes:
                if s < spot * 0.85 or s > spot * 1.15:
                    continue
                skew["strikes"].append(s)
                skew["call_iv"].append(call_map.get(s))
                skew["put_iv"].append(put_map.get(s))

            results["iv_skew"][exp_date.strftime("%Y-%m-%d")] = skew

        time.sleep(0.3)

    return results


# ── Demo / Sample Data ─────────────────────────────────────────────────────

def _generate_demo_data() -> tuple:
    """
    Generate realistic IWN sample data for offline demonstration.

    Simulates ~252 trading days of OHLCV with GBM + realistic IV surface.
    Based on IWN characteristics: price ~$160-200, annual vol ~20-25%.
    """
    rng = random.Random(42)
    n_days = 280  # ~1 year + buffer for 252-day HV window

    # GBM simulation
    mu_daily = 0.10 / 252  # ~10% annual drift
    sigma_daily = 0.22 / math.sqrt(252)  # ~22% annual vol
    price = 160.0

    dates = []
    opens = []
    highs = []
    lows = []
    closes = []
    volumes = []

    base_date = datetime(2025, 3, 1)
    day_offset = 0

    for i in range(n_days):
        # Skip weekends
        while (base_date + timedelta(days=day_offset)).weekday() >= 5:
            day_offset += 1
        d = base_date + timedelta(days=day_offset)
        day_offset += 1

        # Add volatility clustering
        vol_mult = 1.0
        if 60 < i < 90:
            vol_mult = 1.8  # High-vol period
        elif 180 < i < 210:
            vol_mult = 1.5  # Another vol spike

        ret = mu_daily + sigma_daily * vol_mult * rng.gauss(0, 1)
        new_price = price * math.exp(ret)

        # Generate OHLC from close-to-close
        intraday_vol = sigma_daily * vol_mult * 0.6
        o = price * math.exp(rng.gauss(0, intraday_vol * 0.3))
        h = max(o, new_price) * (1 + abs(rng.gauss(0, intraday_vol)))
        lo = min(o, new_price) * (1 - abs(rng.gauss(0, intraday_vol)))
        c = new_price

        # Ensure OHLC consistency
        h = max(h, o, c)
        lo = min(lo, o, c)

        dates.append(d)
        opens.append(round(o, 2))
        highs.append(round(h, 2))
        lows.append(round(lo, 2))
        closes.append(round(c, 2))
        volumes.append(int(rng.gauss(900_000, 200_000)))

        price = new_price

    data = {
        "dates": dates,
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": volumes,
    }

    # Generate realistic IV term structure
    spot = closes[-1]
    today = dates[-1].date()

    # IWN typically trades with IV in the 18-28% range
    # Term structure typically upward-sloping for value ETFs
    iv_base = 0.24
    opts = {
        "expirations": [],
        "days_to_exp": [],
        "atm_iv_call": [],
        "atm_iv_put": [],
        "atm_iv_mid": [],
        "spot_price": spot,
        "iv_skew": {},
    }

    dte_list = [14, 28, 45, 60, 90, 120, 180, 270, 365]
    for dte in dte_list:
        exp_date = today + timedelta(days=dte)

        # IV term structure: slight contango, with variance increasing by sqrt(t)
        term_adj = 1.0 + 0.02 * math.log(dte / 30)
        call_iv = iv_base * term_adj + rng.gauss(0, 0.005)
        put_iv = call_iv + 0.01 + rng.gauss(0, 0.003)  # Put-call skew
        mid_iv = (call_iv + put_iv) / 2

        opts["expirations"].append(exp_date)
        opts["days_to_exp"].append(dte)
        opts["atm_iv_call"].append(round(call_iv, 4))
        opts["atm_iv_put"].append(round(put_iv, 4))
        opts["atm_iv_mid"].append(round(mid_iv, 4))

        # IV smile for nearest 4 expirations
        if len(opts["iv_skew"]) < 4:
            skew = {"strikes": [], "call_iv": [], "put_iv": []}
            for pct in range(-15, 16, 1):
                strike = round(spot * (1 + pct / 100), 2)
                moneyness = strike / spot
                # Typical skew: higher IV for OTM puts (lower strikes)
                smile = 0.04 * (moneyness - 1.0) ** 2
                skew_tilt = -0.08 * (moneyness - 1.0)  # Downside skew
                c_iv = call_iv + smile + skew_tilt + rng.gauss(0, 0.002)
                p_iv = put_iv + smile + skew_tilt + rng.gauss(0, 0.002)
                skew["strikes"].append(strike)
                skew["call_iv"].append(round(max(c_iv, 0.05), 4))
                skew["put_iv"].append(round(max(p_iv, 0.05), 4))
            opts["iv_skew"][exp_date.strftime("%Y-%m-%d")] = skew

    return data, opts


# ── Historical Volatility ──────────────────────────────────────────────────

def compute_rolling_hv(
    opens: list,
    highs: list,
    lows: list,
    closes: list,
    windows: list = None,
) -> dict:
    """
    Compute rolling Yang-Zhang historical vol at multiple windows.

    Returns dict mapping 'hv_20', 'hv_60', etc. to lists of floats (annualized).
    None where insufficient data.
    """
    if windows is None:
        windows = [20, 40, 60, 120, 252]

    n = len(closes)
    hv_data = {}

    for w in windows:
        col = f"hv_{w}"
        vals = []
        for i in range(n):
            if i < w:
                vals.append(None)
                continue
            o = opens[i - w + 1:i + 1]
            h = highs[i - w + 1:i + 1]
            lo = lows[i - w + 1:i + 1]
            c = closes[i - w + 1:i + 1]
            pc = closes[i - w:i]
            vals.append(_yang_zhang_vol_ann(o, h, lo, c, pc, TRADING_DAYS))
        hv_data[col] = vals

    return hv_data


# ── Summary Statistics ─────────────────────────────────────────────────────

def print_summary(data: dict, hv_data: dict, opts: dict):
    """Print IV vs HV comparison table."""
    spot = opts["spot_price"]
    dates = data["dates"]
    dash = "\u2500"

    print(f"\n{'=' * 72}")
    print(f"  IWN IMPLIED vs HISTORICAL VOLATILITY")
    print(f"  Spot: ${spot:.2f}  |  {dates[-1]:%Y-%m-%d}")
    print(f"{'=' * 72}")

    # ── Current HV at various windows ──
    print(f"\n{dash*2} Realized Historical Volatility (Yang-Zhang) {dash*2}")
    print(f"  {'Window':<12} {'HV (ann)':>10} {'Daily vol':>10}")
    print(f"  {dash*12} {dash*10} {dash*10}")

    hv_windows = [20, 40, 60, 120, 252]
    current_hvs = {}
    for w in hv_windows:
        col = f"hv_{w}"
        if col in hv_data:
            vals = [v for v in hv_data[col] if v is not None]
            if vals:
                ann = vals[-1]
                daily = ann / math.sqrt(252)
                current_hvs[w] = ann
                print(f"  {w:>3}d          {ann:>9.1%}  {daily:>9.2%}")

    # ── Current IV term structure ──
    if opts["atm_iv_mid"]:
        print(f"\n{dash*2} ATM Implied Volatility (Options Chain) {dash*2}")
        print(f"  {'Expiry':<12} {'DTE':>5} {'Call IV':>9} {'Put IV':>9} "
              f"{'Mid IV':>9} {'IV-HV Spread':>13}")
        print(f"  {dash*12} {dash*5} {dash*9} {dash*9} "
              f"{dash*9} {dash*13}")

        for i, exp in enumerate(opts["expirations"]):
            dte = opts["days_to_exp"][i]
            c_iv = opts["atm_iv_call"][i]
            p_iv = opts["atm_iv_put"][i]
            m_iv = opts["atm_iv_mid"][i]

            spread_str = ""
            closest_w = min(hv_windows, key=lambda w: abs(w - dte))
            if closest_w in current_hvs:
                spread = m_iv - current_hvs[closest_w]
                spread_str = f"{spread:+.1%} vs {closest_w}d"

            exp_str = exp.strftime("%Y-%m-%d") if hasattr(exp, "strftime") else str(exp)
            print(f"  {exp_str:<12} {dte:>5} {c_iv:>9.1%} "
                  f"{p_iv:>9.1%} {m_iv:>9.1%} {spread_str:>13}")

        # ── Volatility risk premium ──
        print(f"\n{dash*2} Volatility Risk Premium {dash*2}")
        nearest_iv = opts["atm_iv_mid"][0]
        nearest_dte = opts["days_to_exp"][0]
        hv_20 = current_hvs.get(20, None)
        hv_60 = current_hvs.get(60, None)

        if hv_20 is not None:
            vrp_20 = nearest_iv - hv_20
            tag = "IV > HV (overpriced)" if vrp_20 > 0 else "IV < HV (underpriced)"
            print(f"  Near-term IV ({nearest_dte}d) vs HV 20d:  "
                  f"{nearest_iv:.1%} - {hv_20:.1%} = {vrp_20:+.1%}  ({tag})")

        if hv_60 is not None:
            vrp_60 = nearest_iv - hv_60
            tag = "IV > HV (overpriced)" if vrp_60 > 0 else "IV < HV (underpriced)"
            print(f"  Near-term IV ({nearest_dte}d) vs HV 60d:  "
                  f"{nearest_iv:.1%} - {hv_60:.1%} = {vrp_60:+.1%}  ({tag})")

        # HV percentile context
        col_20 = "hv_20"
        if col_20 in hv_data:
            valid = [v for v in hv_data[col_20] if v is not None]
            if valid:
                current = valid[-1]
                below = sum(1 for v in valid if v < current)
                pctl = below / len(valid) * 100
                print(f"\n  Current HV 20d ({current:.1%}) is at "
                      f"{pctl:.0f}th percentile over the lookback period")

    # ── Regime from latest 20 bars ──
    n = len(data["Close"])
    w = min(20, n - 1)
    if w >= 3:
        o = data["Open"][n - w:]
        h = data["High"][n - w:]
        lo = data["Low"][n - w:]
        c = data["Close"][n - w:]
        pc = data["Close"][n - w - 1:n - 1]
        regime = _variance_regime(o, h, lo, c, pc)
        print(f"\n{dash*2} Variance Regime (20d) {dash*2}")
        print(f"  Regime:           {regime['regime']}")
        print(f"  Variance Ratio:   {regime['variance_ratio']:.3f}")
        print(f"  Efficiency Ratio: {regime['efficiency_ratio']:.3f}")
        print(f"  Vol-of-Vol:       {regime['vol_of_vol']:.3f}")
        print(f"  Vol Skew (D/U):   {regime['vol_skew']:.3f}")

    # ── IV smile summary ──
    if opts["iv_skew"]:
        print(f"\n{dash*2} IV Smile (nearest expiration) {dash*2}")
        first_exp = list(opts["iv_skew"].keys())[0]
        skew = opts["iv_skew"][first_exp]
        print(f"  Expiry: {first_exp}  |  Strikes near ATM (${spot:.2f})")
        print(f"  {'Strike':>8} {'Moneyness':>10} {'Call IV':>9} {'Put IV':>9}")
        print(f"  {dash*8} {dash*10} {dash*9} {dash*9}")
        for j in range(len(skew["strikes"])):
            s = skew["strikes"][j]
            m = s / spot
            civ = skew["call_iv"][j]
            piv = skew["put_iv"][j]
            civ_str = f"{civ:.1%}" if civ is not None else "  N/A"
            piv_str = f"{piv:.1%}" if piv is not None else "  N/A"
            marker = " <-- ATM" if abs(m - 1.0) < 0.015 else ""
            print(f"  {s:>8.2f} {m:>10.3f} {civ_str:>9} {piv_str:>9}{marker}")

    print()


# ── CSV Export ─────────────────────────────────────────────────────────────

def export_csv(data: dict, hv_data: dict, opts: dict, path: str):
    """Export rolling HV time series and current IV snapshot to CSV."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)

        # Section 1: Rolling HV
        writer.writerow(["# Rolling Historical Volatility (Yang-Zhang, annualized)"])
        hv_cols = sorted(hv_data.keys(), key=lambda c: int(c.split("_")[1]))
        writer.writerow(["date"] + hv_cols)
        for i, d in enumerate(data["dates"]):
            row = [d.strftime("%Y-%m-%d")]
            for col in hv_cols:
                v = hv_data[col][i]
                row.append(f"{v:.6f}" if v is not None else "")
            writer.writerow(row)

        writer.writerow([])

        # Section 2: IV term structure
        writer.writerow(["# ATM Implied Volatility Term Structure"])
        writer.writerow(
            ["expiration", "dte", "atm_call_iv", "atm_put_iv", "atm_mid_iv"]
        )
        for i in range(len(opts["expirations"])):
            exp = opts["expirations"][i]
            exp_str = exp.strftime("%Y-%m-%d") if hasattr(exp, "strftime") else str(exp)
            writer.writerow([
                exp_str,
                opts["days_to_exp"][i],
                f"{opts['atm_iv_call'][i]:.6f}",
                f"{opts['atm_iv_put'][i]:.6f}",
                f"{opts['atm_iv_mid'][i]:.6f}",
            ])

        writer.writerow([])

        # Section 3: IV skew
        for exp_str, skew in opts["iv_skew"].items():
            writer.writerow([f"# IV Smile: {exp_str}"])
            writer.writerow(["strike", "moneyness", "call_iv", "put_iv"])
            for j in range(len(skew["strikes"])):
                s = skew["strikes"][j]
                civ = skew["call_iv"][j]
                piv = skew["put_iv"][j]
                writer.writerow([
                    f"{s:.2f}",
                    f"{s / opts['spot_price']:.4f}",
                    f"{civ:.6f}" if civ is not None else "",
                    f"{piv:.6f}" if piv is not None else "",
                ])
            writer.writerow([])

    print(f"Exported data to {path}")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compare IWN implied vs historical volatility"
    )
    parser.add_argument(
        "--days", type=int, default=365,
        help="Calendar days of price history (default: 365)",
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Export data to CSV file",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run with synthetic sample data (no network access required)",
    )
    args = parser.parse_args()

    if args.demo:
        print("Running in demo mode with synthetic IWN data...")
        data, opts = _generate_demo_data()
        dates = data["dates"]
        print(f"Generated {len(dates)} daily bars: "
              f"{dates[0]:%Y-%m-%d} -> {dates[-1]:%Y-%m-%d}")
    else:
        print("Loading IWN daily price data...")
        data = load_iwn_daily(args.days)
        dates = data["dates"]
        print(f"Loaded {len(dates)} daily bars: "
              f"{dates[0]:%Y-%m-%d} -> {dates[-1]:%Y-%m-%d}")

        print("Fetching IWN options chain for implied volatility...")
        opts = load_iwn_options()

    print(f"Spot: ${opts['spot_price']:.2f}  |  "
          f"{len(opts['expirations'])} option expirations")

    print("Computing rolling historical volatility (Yang-Zhang)...")
    hv_data = compute_rolling_hv(
        data["Open"], data["High"], data["Low"], data["Close"],
    )

    print_summary(data, hv_data, opts)

    csv_path = args.csv or "iwn_iv_hv_data.csv"
    export_csv(data, hv_data, opts, csv_path)


if __name__ == "__main__":
    main()
