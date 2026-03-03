#!/usr/bin/env python3
"""
BTC Upside Correlation Analysis
================================
When BTC moves UP, which stocks / ETFs also tend to rally?
Identifies the best call-option candidates for a BTC-bullish thesis.

Mirrors the structure of the docs/6 hedge analysis but inverts the lens:
  - hedge analysis → negative BTC correlation → puts for protection
  - THIS analysis → positive BTC correlation → calls for leveraged upside

Outputs (all saved to docs/6/):
  CSV  : btc_upside_top10.csv          – Top 10 BTC-bull picks
         btc_upside_call_sizing_*.csv   – Call-option ladders for top 2 picks
         btc_upside_metadata.csv        – Run parameters
  PNG  : btc_upside_heatmap.png         – Correlation heat-map (top 20)
         btc_upside_prices.png          – 1-year price overlay for top 10
         btc_upside_call_cost.png       – Call cost comparison
         btc_upside_dashboard.png       – Full reallocation dashboard
"""

import datetime as dt
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm

# ── paths ───────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
ALL_ASSETS_CSV = os.path.join(HERE, "btc_correlation_all_assets.csv")

# ── config ──────────────────────────────────────────────────────────────────
BTC_SPOT        = 69_320.55          # from metadata
BTC_30D_VOL     = 0.677616
PORTFOLIO_VALUE = 1_000_000
REALLOC_PCT     = 0.25               # fraction to reallocate
RISK_FREE_RATE  = 0.045
RUN_DATE        = dt.datetime(2026, 3, 3, 12, 0)

# ── helpers ─────────────────────────────────────────────────────────────────

def bs_call_price(S, K, T, r, sigma):
    """Black-Scholes call price."""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def call_strike_ladder(spot, vol_30d, tenors_y=(1/12, 3/12, 6/12, 9/12, 1.0)):
    """Return a DataFrame of call prices across strikes and tenors."""
    otm_pcts = [0.0, 0.05, 0.10, 0.15, 0.20]
    labels   = ["ATM", "5% OTM", "10% OTM", "15% OTM", "20% OTM"]
    rows = []
    for pct, lbl in zip(otm_pcts, labels):
        K = spot * (1 + pct)
        row = {"strike_label": lbl, "strike": round(K, 2)}
        for T in tenors_y:
            mo = int(round(T * 12))
            price = bs_call_price(spot, K, T, RISK_FREE_RATE, vol_30d)
            row[f"call_{mo}m"] = round(price, 2)
            row[f"pct_{mo}m"]  = round(price / spot, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def portfolio_sizing(spot, vol_30d, atm_call_3m, alloc_pcts=None):
    """Given 3-month ATM call cost, show sizing at various allocations."""
    if alloc_pcts is None:
        alloc_pcts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    rows = []
    for pct in alloc_pcts:
        notional = PORTFOLIO_VALUE * pct
        shares   = int(notional / spot)
        calls_needed = shares  # 1 call ≈ 100 shares, but for ETFs/stocks we size per-share
        cost     = calls_needed * atm_call_3m
        net_exposure = notional - cost
        rows.append({
            "alloc_pct": pct,
            "notional": round(notional, 2),
            "shares": shares,
            "call_cost_3m": round(cost, 2),
            "net_exposure": round(net_exposure, 2),
        })
    return pd.DataFrame(rows)


def budget_sizing(spot, vol_30d, atm_call_3m, budgets=None):
    """Given a fixed call-premium budget, how large an allocation can we take?"""
    if budgets is None:
        budgets = [5_000, 10_000, 15_000, 20_000, 30_000, 50_000]
    rows = []
    for b in budgets:
        max_shares = int(b / atm_call_3m) if atm_call_3m > 0 else 0
        max_notional = max_shares * spot
        max_alloc = max_notional / PORTFOLIO_VALUE
        rows.append({
            "call_budget": b,
            "max_shares": max_shares,
            "max_notional": round(max_notional, 2),
            "max_alloc_pct": round(max_alloc, 4),
        })
    return pd.DataFrame(rows)


# ── scoring ─────────────────────────────────────────────────────────────────

def compute_btc_bull_score(df):
    """
    Score each asset for the BTC-UP thesis.

    High score  = strong positive correlation to BTC across windows
                + reasonable vol (not too wild for a call)
                + positive recent returns (momentum confirmation)
    """
    df = df.copy()

    # weighted average correlation (recency-weighted)
    df["weighted_corr"] = (
        0.50 * df["corr_3m"] +
        0.30 * df["corr_6m"] +
        0.20 * df["corr_12m"]
    )

    # normalise components to [0,1]
    def norm01(s):
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn) if mx > mn else s * 0

    corr_n  = norm01(df["weighted_corr"])
    ret_n   = norm01(df["1y_return"].clip(-1, 5))
    # penalise very high vol (expensive calls), ideal range ~15-50%
    vol_pen = 1.0 - norm01(df["vol_30d"].clip(0, 2))

    df["score_bull"] = (
        0.55 * corr_n +       # correlation is king
        0.25 * ret_n  +       # momentum confirmation
        0.20 * vol_pen        # prefer reasonable vol
    )
    return df.sort_values("score_bull", ascending=False)


# ── visualisations ──────────────────────────────────────────────────────────

def plot_heatmap(top20, outpath):
    """Correlation heat-map for top-20 BTC-bull picks."""
    cols = ["corr_3m", "corr_6m", "corr_12m"]
    mat = top20.set_index("ticker")[cols].astype(float)
    mat.columns = ["3-Month", "6-Month", "12-Month"]

    fig, ax = plt.subplots(figsize=(8, 10))
    sns.heatmap(
        mat, annot=True, fmt=".3f", cmap="RdYlGn", center=0,
        linewidths=0.5, ax=ax, vmin=-0.15, vmax=0.20,
        cbar_kws={"label": "Pearson ρ vs BTC"},
    )
    ax.set_title(
        "BTC Upside Correlation Heat-Map  (Top 20 Picks)\n"
        f"Run date: {RUN_DATE:%Y-%m-%d}  |  BTC spot: ${BTC_SPOT:,.0f}",
        fontsize=12, fontweight="bold",
    )
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  → saved {outpath}")


def plot_price_bars(top10, outpath):
    """Horizontal bar chart of 1-year returns for top-10 BTC-bull picks."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1 – 1-year returns
    ax = axes[0]
    colors = ["#2e7d32" if r >= 0 else "#c62828" for r in top10["1y_return"]]
    ax.barh(top10["ticker"], top10["1y_return"] * 100, color=colors, edgecolor="white")
    ax.set_xlabel("1-Year Return (%)")
    ax.set_title("1-Year Returns", fontweight="bold")
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    for i, (ret, tick) in enumerate(zip(top10["1y_return"], top10["ticker"])):
        ax.text(ret * 100 + (2 if ret >= 0 else -2), i,
                f"{ret*100:+.1f}%", va="center", ha="left" if ret >= 0 else "right",
                fontsize=9)

    # Panel 2 – Weighted correlation
    ax2 = axes[1]
    ax2.barh(top10["ticker"], top10["weighted_corr"], color="#1565c0", edgecolor="white")
    ax2.set_xlabel("Weighted BTC Correlation")
    ax2.set_title("BTC Correlation (50/30/20 weighting)", fontweight="bold")
    ax2.invert_yaxis()
    ax2.axvline(0, color="black", linewidth=0.8)
    for i, (c, tick) in enumerate(zip(top10["weighted_corr"], top10["ticker"])):
        ax2.text(c + 0.003, i, f"{c:.3f}", va="center", fontsize=9)

    fig.suptitle(
        "BTC-Bullish Thesis: Top 10 Stocks & ETFs That Rally With Bitcoin\n"
        f"Run: {RUN_DATE:%Y-%m-%d}  |  BTC ${BTC_SPOT:,.0f}  |  30d vol {BTC_30D_VOL:.1%}",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  → saved {outpath}")


def plot_call_cost_comparison(top10, outpath):
    """Compare 3-month ATM call costs across the top 10."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Call cost as % of spot
    call_pcts = []
    call_dollars = []
    for _, row in top10.iterrows():
        atm = bs_call_price(row["spot"], row["spot"], 3/12, RISK_FREE_RATE, row["vol_30d"])
        call_pcts.append(atm / row["spot"])
        # cost for $25k notional
        shares = int(25_000 / row["spot"])
        call_dollars.append(shares * atm)

    ax = axes[0]
    ax.barh(top10["ticker"], [p * 100 for p in call_pcts], color="#f57c00", edgecolor="white")
    ax.set_xlabel("3M ATM Call Cost (% of Spot)")
    ax.set_title("Call Premium as % of Spot", fontweight="bold")
    ax.invert_yaxis()
    for i, p in enumerate(call_pcts):
        ax.text(p * 100 + 0.3, i, f"{p:.1%}", va="center", fontsize=9)

    ax2 = axes[1]
    ax2.barh(top10["ticker"], [d / 1000 for d in call_dollars], color="#7b1fa2", edgecolor="white")
    ax2.set_xlabel("3M ATM Call Cost ($K for $25K notional)")
    ax2.set_title("Dollar Call Cost (per $25K notional)", fontweight="bold")
    ax2.invert_yaxis()
    for i, d in enumerate(call_dollars):
        ax2.text(d / 1000 + 0.05, i, f"${d:,.0f}", va="center", fontsize=9)

    fig.suptitle(
        "Call Option Cost Comparison — BTC-Bull Picks\n"
        f"3-Month ATM Calls  |  Black-Scholes  |  r = {RISK_FREE_RATE:.1%}",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  → saved {outpath}")


def plot_dashboard(top10, pick1, pick2, outpath):
    """Four-panel reallocation dashboard."""
    fig = plt.figure(figsize=(16, 14))
    gs = gridspec.GridSpec(3, 2, hspace=0.35, wspace=0.30,
                           height_ratios=[1.2, 1, 1])

    # ── Panel 1: Score breakdown (top-left, spans 2 cols) ───────────────
    ax0 = fig.add_subplot(gs[0, :])
    x = np.arange(len(top10))
    w = 0.25
    corr_vals = [0.55 * ((r["weighted_corr"] - top10["weighted_corr"].min()) /
                 (top10["weighted_corr"].max() - top10["weighted_corr"].min())
                 if top10["weighted_corr"].max() != top10["weighted_corr"].min() else 0)
                 for _, r in top10.iterrows()]
    ret_vals = [0.25 * ((min(max(r["1y_return"], -1), 5) - top10["1y_return"].clip(-1,5).min()) /
                (top10["1y_return"].clip(-1,5).max() - top10["1y_return"].clip(-1,5).min())
                if top10["1y_return"].clip(-1,5).max() != top10["1y_return"].clip(-1,5).min() else 0)
                for _, r in top10.iterrows()]
    vol_vals = [r["score_bull"] - c - rv for (_, r), c, rv
                in zip(top10.iterrows(), corr_vals, ret_vals)]

    ax0.bar(x - w, corr_vals, w, label="Correlation (55%)", color="#1565c0")
    ax0.bar(x,     ret_vals,  w, label="Momentum (25%)",    color="#2e7d32")
    ax0.bar(x + w, vol_vals,  w, label="Vol penalty (20%)", color="#f57c00")
    ax0.set_xticks(x)
    ax0.set_xticklabels(top10["ticker"], fontsize=10)
    ax0.set_ylabel("Score Component")
    ax0.set_title("BTC-Bull Composite Score Breakdown", fontweight="bold", fontsize=12)
    ax0.legend(loc="upper right", fontsize=9)

    # annotate total score
    for i, (_, r) in enumerate(top10.iterrows()):
        ax0.text(i, r["score_bull"] + 0.01, f"{r['score_bull']:.3f}",
                 ha="center", fontsize=8, fontweight="bold")

    # ── Panel 2: Correlation windows for pick1 ──────────────────────────
    ax1 = fig.add_subplot(gs[1, 0])
    windows = ["3-Month", "6-Month", "12-Month"]
    vals1 = [pick1["corr_3m"], pick1["corr_6m"], pick1["corr_12m"]]
    colors1 = ["#1565c0", "#42a5f5", "#90caf9"]
    bars1 = ax1.bar(windows, vals1, color=colors1, edgecolor="white")
    ax1.set_title(f"{pick1['ticker']}  —  BTC Correlation Windows", fontweight="bold")
    ax1.set_ylabel("Pearson ρ")
    ax1.axhline(0, color="gray", linewidth=0.5)
    for b, v in zip(bars1, vals1):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.4f}",
                 ha="center", fontsize=10)

    # ── Panel 3: Correlation windows for pick2 ──────────────────────────
    ax2 = fig.add_subplot(gs[1, 1])
    vals2 = [pick2["corr_3m"], pick2["corr_6m"], pick2["corr_12m"]]
    bars2 = ax2.bar(windows, vals2, color=colors1, edgecolor="white")
    ax2.set_title(f"{pick2['ticker']}  —  BTC Correlation Windows", fontweight="bold")
    ax2.set_ylabel("Pearson ρ")
    ax2.axhline(0, color="gray", linewidth=0.5)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.4f}",
                 ha="center", fontsize=10)

    # ── Panel 4: Allocation pie (proposed) ──────────────────────────────
    ax3 = fig.add_subplot(gs[2, 0])
    alloc_pcts = [0.276, 0.20]  # pick1, pick2 recommended
    remainder  = 1.0 - sum(alloc_pcts)
    ax3.pie(
        alloc_pcts + [remainder],
        labels=[pick1["ticker"], pick2["ticker"], "Rest of Portfolio"],
        autopct="%1.1f%%",
        colors=["#1565c0", "#42a5f5", "#e0e0e0"],
        startangle=90,
    )
    ax3.set_title("Suggested BTC-Bull Reallocation", fontweight="bold")

    # ── Panel 5: Call payoff at expiry for pick1 ─────────────────────────
    ax4 = fig.add_subplot(gs[2, 1])
    S = pick1["spot"]
    K = S  # ATM
    premium = bs_call_price(S, K, 3/12, RISK_FREE_RATE, pick1["vol_30d"])
    prices = np.linspace(S * 0.7, S * 1.5, 200)
    payoff = np.maximum(prices - K, 0) - premium
    ax4.plot(prices, payoff, color="#1565c0", linewidth=2)
    ax4.axhline(0, color="gray", linewidth=0.5)
    ax4.axvline(S, color="#f57c00", linestyle="--", label=f"Spot ${S:.2f}")
    ax4.fill_between(prices, payoff, 0, where=(payoff > 0), alpha=0.15, color="green")
    ax4.fill_between(prices, payoff, 0, where=(payoff < 0), alpha=0.15, color="red")
    ax4.set_xlabel("Stock Price at Expiry")
    ax4.set_ylabel("P&L per Share ($)")
    ax4.set_title(f"{pick1['ticker']} 3M ATM Call Payoff", fontweight="bold")
    ax4.legend(fontsize=9)

    fig.suptitle(
        f"BTC-Bullish Reallocation Dashboard\n"
        f"BTC ${BTC_SPOT:,.0f}  |  Portfolio ${PORTFOLIO_VALUE/1e6:.0f}M  |  "
        f"Reallocation {REALLOC_PCT:.0%}  |  {RUN_DATE:%Y-%m-%d}",
        fontsize=14, fontweight="bold",
    )
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → saved {outpath}")


def plot_deep_dive(pick1, pick2, outpath):
    """Side-by-side deep-dive for two featured picks."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for col, pick in enumerate([pick1, pick2]):
        ticker = pick["ticker"]
        S = pick["spot"]
        vol = pick["vol_30d"]

        # Row 0: Call strike ladder visualisation
        ax = axes[0, col]
        tenors = [1, 3, 6, 9, 12]
        otm_pcts = [0.0, 0.05, 0.10, 0.15, 0.20]
        labels_otm = ["ATM", "5%", "10%", "15%", "20%"]
        for j, (pct, lbl) in enumerate(zip(otm_pcts, labels_otm)):
            K = S * (1 + pct)
            costs = [bs_call_price(S, K, t/12, RISK_FREE_RATE, vol) / S * 100 for t in tenors]
            ax.plot(tenors, costs, marker="o", label=lbl, linewidth=1.5)
        ax.set_xlabel("Tenor (months)")
        ax.set_ylabel("Call Price (% of spot)")
        ax.set_title(f"{ticker} — Call Term Structure", fontweight="bold")
        ax.legend(fontsize=8, title="Strike")
        ax.grid(alpha=0.3)

        # Row 1: Sizing scenarios
        ax2 = axes[1, col]
        allocs = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
        atm_3m = bs_call_price(S, S, 3/12, RISK_FREE_RATE, vol)
        costs = []
        for a in allocs:
            n = int(PORTFOLIO_VALUE * a / S)
            costs.append(n * atm_3m / 1000)
        ax2.bar([f"{a:.0%}" for a in allocs], costs, color="#7b1fa2", edgecolor="white")
        ax2.set_xlabel("Portfolio Allocation")
        ax2.set_ylabel("3M ATM Call Cost ($K)")
        ax2.set_title(f"{ticker} — Call Cost by Allocation", fontweight="bold")
        for i, c in enumerate(costs):
            ax2.text(i, c + 0.3, f"${c:.1f}K", ha="center", fontsize=9)

    fig.suptitle(
        f"Deep Dive: {pick1['ticker']} & {pick2['ticker']}  —  BTC-Bull Call Analysis\n"
        f"BTC corr: {pick1['ticker']} ρ={pick1['weighted_corr']:.3f}  |  "
        f"{pick2['ticker']} ρ={pick2['weighted_corr']:.3f}",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"  → saved {outpath}")


# ── main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  BTC UPSIDE CORRELATION ANALYSIS")
    print("  When BTC goes UP → which stocks & calls also rally?")
    print("=" * 70)

    # 1. Load data
    df = pd.read_csv(ALL_ASSETS_CSV)
    print(f"\nLoaded {len(df)} assets from {ALL_ASSETS_CSV}")

    # 2. Score for BTC-bull thesis
    df = compute_btc_bull_score(df)
    top20 = df.head(20).copy()
    top10 = df.head(10).copy()

    print(f"\n{'='*70}")
    print("  TOP 10 — BTC-BULLISH PICKS  (highest positive BTC correlation)")
    print(f"{'='*70}")
    for i, (_, r) in enumerate(top10.iterrows(), 1):
        print(f"  {i:2d}. {r['ticker']:6s}  spot=${r['spot']:>9.2f}  "
              f"corr_3m={r['corr_3m']:+.4f}  corr_6m={r['corr_6m']:+.4f}  "
              f"corr_12m={r['corr_12m']:+.4f}  1y_ret={r['1y_return']:+.1%}  "
              f"score={r['score_bull']:.4f}")

    # 3. Save top-10 CSV
    top10_out = top10[["ticker", "spot", "vol_30d",
                       "corr_3m", "corr_6m", "corr_12m", "weighted_corr",
                       "1y_return", "ytd_return", "score_bull"]].copy()
    top10_out.insert(0, "rank", range(1, 11))
    top10_path = os.path.join(HERE, "btc_upside_top10.csv")
    top10_out.to_csv(top10_path, index=False, float_format="%.6f")
    print(f"\n  → saved {top10_path}")

    # 4. Featured picks — highest consistent positive correlation
    pick1 = top10.iloc[0]   # #1 pick
    pick2 = top10.iloc[1]   # #2 pick
    print(f"\n  Featured picks: {pick1['ticker']} (ρ={pick1['weighted_corr']:.4f}) "
          f"& {pick2['ticker']} (ρ={pick2['weighted_corr']:.4f})")

    # 5. Call option sizing CSVs for the two featured picks
    for pick in [pick1, pick2]:
        ticker = pick["ticker"]
        S = pick["spot"]
        vol = pick["vol_30d"]
        atm_3m = bs_call_price(S, S, 3/12, RISK_FREE_RATE, vol)

        ladder = call_strike_ladder(S, vol)
        sizing = portfolio_sizing(S, vol, atm_3m)
        budget = budget_sizing(S, vol, atm_3m)

        # Determine thesis from correlation
        avg_corr = pick["weighted_corr"]
        if avg_corr > 0.10:
            thesis = f"BULLISH (strong BTC co-movement, ρ={avg_corr:.3f})"
        elif avg_corr > 0.05:
            thesis = f"MODERATE BULL (positive BTC correlation, ρ={avg_corr:.3f})"
        else:
            thesis = f"MILD BULL (weak positive BTC link, ρ={avg_corr:.3f})"

        recommended_alloc = min(0.30, max(0.10, avg_corr * 2))

        # Build CSV with sections (mirroring the put sizing format)
        csv_path = os.path.join(HERE, f"btc_upside_call_sizing_{ticker.lower()}.csv")
        with open(csv_path, "w") as f:
            f.write("section,key,value\n")
            f.write(f"SUMMARY,ticker,{ticker}\n")
            f.write(f"SUMMARY,spot,{S}\n")
            f.write(f"SUMMARY,vol_30d,{vol}\n")
            f.write(f"SUMMARY,corr_3m,{pick['corr_3m']}\n")
            f.write(f"SUMMARY,corr_6m,{pick['corr_6m']}\n")
            f.write(f"SUMMARY,corr_12m,{pick['corr_12m']}\n")
            f.write(f"SUMMARY,thesis,{thesis}\n")
            f.write(f"SUMMARY,recommended_alloc,{recommended_alloc:.4f}\n")
            f.write("\n")
            f.write("STRIKE_LADDER\n")
            ladder.to_csv(f, index=False)
            f.write("\n")
            f.write("PORTFOLIO_SIZING\n")
            sizing.to_csv(f, index=False)
            f.write("\n")
            f.write("BUDGET_CONSTRAINED_SIZING\n")
            budget.to_csv(f, index=False)
        print(f"  → saved {csv_path}")

    # 6. Metadata CSV
    meta_path = os.path.join(HERE, "btc_upside_metadata.csv")
    with open(meta_path, "w") as f:
        f.write("parameter,value\n")
        f.write(f"run_date,{RUN_DATE:%Y-%m-%d %H:%M}\n")
        f.write(f"btc_spot,{BTC_SPOT}\n")
        f.write(f"btc_30d_vol,{BTC_30D_VOL}\n")
        f.write(f"universe_size,{len(df)}\n")
        f.write(f"portfolio_value,{PORTFOLIO_VALUE}\n")
        f.write(f"reallocation_pct,{REALLOC_PCT}\n")
        f.write(f"risk_free_rate,{RISK_FREE_RATE}\n")
        f.write(f"lookback_period,2y\n")
        f.write(f"correlation_windows,63d / 126d / 252d\n")
        f.write(f"thesis,BTC_BULLISH_COMOVEMENT\n")
        f.write(f"scoring_weights,corr=0.55 momentum=0.25 vol_penalty=0.20\n")
    print(f"  → saved {meta_path}")

    # 7. Visualisations
    print("\nGenerating visualisations...")
    plot_heatmap(top20, os.path.join(HERE, "btc_upside_heatmap.png"))
    plot_price_bars(top10, os.path.join(HERE, "btc_upside_prices.png"))
    plot_call_cost_comparison(top10, os.path.join(HERE, "btc_upside_call_cost.png"))
    plot_dashboard(top10, pick1, pick2, os.path.join(HERE, "btc_upside_dashboard.png"))
    plot_deep_dive(pick1, pick2, os.path.join(HERE, "btc_upside_deep_dive.png"))

    # 8. Print summary
    print(f"\n{'='*70}")
    print("  SUMMARY — BTC-BULLISH REALLOCATION THESIS")
    print(f"{'='*70}")
    print(f"  BTC Spot: ${BTC_SPOT:,.2f}  |  30d Vol: {BTC_30D_VOL:.1%}")
    print(f"  Portfolio: ${PORTFOLIO_VALUE/1e6:.0f}M  |  Reallocation: {REALLOC_PCT:.0%}")
    print()
    print("  When BTC rallies, the following assets show the strongest")
    print("  co-movement and are candidates for CALL option leverage:")
    print()
    for i, (_, r) in enumerate(top10.iterrows(), 1):
        atm = bs_call_price(r["spot"], r["spot"], 3/12, RISK_FREE_RATE, r["vol_30d"])
        print(f"  {i:2d}. {r['ticker']:6s}  ρ={r['weighted_corr']:+.4f}  "
              f"spot=${r['spot']:>9.2f}  3M-ATM call=${atm:>8.2f} "
              f"({atm/r['spot']:.1%})  1y={r['1y_return']:+.1%}")

    print(f"\n  Featured deep-dives: {pick1['ticker']} & {pick2['ticker']}")
    print(f"\n{'='*70}")
    print("  Files written to docs/6/:")
    print("    btc_upside_top10.csv")
    print(f"    btc_upside_call_sizing_{pick1['ticker'].lower()}.csv")
    print(f"    btc_upside_call_sizing_{pick2['ticker'].lower()}.csv")
    print("    btc_upside_metadata.csv")
    print("    btc_upside_heatmap.png")
    print("    btc_upside_prices.png")
    print("    btc_upside_call_cost.png")
    print("    btc_upside_dashboard.png")
    print("    btc_upside_deep_dive.png")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
