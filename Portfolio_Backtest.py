"""
Momentum + Risk Parity strategy with monthly rebalance.
SPY, QQQ, TLT, GLD

At each month-end, rank assets by 6-month return. Only assets with positive
momentum qualify. The top-K are weighted by inverse volatility. 

Drawdown control: trend filter (SPY vs 10-month MA), equity concentration
cap and vol targeting that scales the book down into cash when realised vol
exceeds a target.

Data is fetched from stooq.com (free, no API key). Outputs go into an
`output/` folder.
"""

import warnings
warnings.filterwarnings("ignore")

import subprocess
import sys


def _install_if_missing(*packages):
    for pkg in packages:
        module = pkg.split("==")[0].replace("-", "_")
        try:
            __import__(module)
        except ImportError:
            print(f"Installing {pkg} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])


_install_if_missing("openpyxl", "numpy", "pandas", "matplotlib")

import io
import os
import urllib.request
from datetime import date

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# Configuration
TICKERS = ["SPY", "QQQ", "TLT", "GLD"]
INCLUDE_VXUS = False
START_DATE = "2010-01-01"
BENCHMARK = "SPY"

#Momentum signal
MOM_LOOKBACK_M = 6     # months
TOP_K = 2           #assets selected per period

#inverse-vol weighting
VOL_LOOKBACK_DAYS = 63

#risk-free rate (annualised) used for Sharpe and cash return
RF_RATE = 0.0

# Vol-targeting overlay
USE_VOL_TARGET = True
TARGET_VOL = 0.12
VOL_SCALE_WINDOW = 63   #days used to estimate realised vol

#Trend filter, go defensive when SPY < its rolling monthly MA
USE_TREND_FILTER = True
TREND_MA_MONTHS = 10
DEFENSIVE_ASSETS = ["TLT", "GLD"]

#Equity concentration cap
USE_EQUITY_CAP = True
EQUITY_CAP = 0.70
EQUITY_TICKERS = {"SPY", "QQQ"}

# Google Sheets export (optional
EXPORT_TO_SHEETS = False
CREDENTIALS_FILE = "service_account.json"
SHEET_TITLE = "Portfolio Analytics — Momentum Risk Parity"

#Chart colours
_C = {
    "port":    "#2C4770",
    "bench":   "#B5651D",
    "neg":     "#8B1A1A",
    "pos":     "#1A5276",
    "neutral": "#7F8C8D",
    "grid":    "#E8E8E8",
    "spine":   "#CCCCCC",
}

_ASSET_COLORS = {
    "SPY":  "#2C4770",
    "QQQ":  "#5B4A72",
    "TLT":  "#1A6655",
    "GLD":  "#7D6608",
    "VXUS": "#5D6D7E",
    "CASH": "#AAB7B8",
}

#helpers
def _month_end_resample(obj):
    """Resample to month-end, compatible with older and newer pandas."""
    try:
        return obj.resample("ME")
    except ValueError:
        return obj.resample("M")


def build_tickers(tickers, include_vxus):
    result = list(tickers)
    if include_vxus and "VXUS" not in result:
        result.append("VXUS")
    if BENCHMARK not in result:
        result.insert(0, BENCHMARK)
    if "CASH" not in result:
        result.append("CASH")
    return result

# Data download
def _fetch_stooq(ticker, start, end):
    """Download daily adjusted close from stooq.com for one ticker."""
    stooq_ticker = ticker.lower() + ".us"
    url = (
        f"https://stooq.com/q/d/l/?s={stooq_ticker}"
        f"&d1={start.replace('-', '')}&d2={end.replace('-', '')}&i=d"
    )
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as exc:
        raise ConnectionError(f"Could not reach stooq for {ticker}: {exc}")

    if "No data" in raw or len(raw.strip()) < 50:
        raise ValueError(f"stooq returned no data for '{ticker}'.")

    df = pd.read_csv(io.StringIO(raw), parse_dates=["Date"])
    df = df.sort_values("Date").set_index("Date")

    if "Close" not in df.columns:
        raise ValueError(
            f"Unexpected columns from stooq for {ticker}: {df.columns.tolist()}"
        )
    return df["Close"].rename(ticker)


def download_data(tickers, start, end):
    real = [t for t in tickers if t != "CASH"]
    frames = {}
    for t in real:
        try:
            s = _fetch_stooq(t, start, end)
            frames[t] = s
            print(f"  {t}  ({len(s)} rows,  {s.index[0].date()} - {s.index[-1].date()})")
        except Exception as exc:
            print(f"  WARNING: skipping {t} - {exc}")

    if not frames:
        raise ValueError("No data downloaded.")

    prices = pd.DataFrame(frames)
    prices.index = pd.to_datetime(prices.index)
    prices.sort_index(inplace=True)
    prices = prices.ffill(limit=1).dropna(how="all")
    print(f"\n  {prices.shape[0]} trading days, {prices.shape[1]} tickers loaded")
    return prices

# Signals and weights
def compute_momentum_signals(prices, mom_lookback_m, top_k):
    """
    At each month-end, compute 6-month returns and flag the top-k assets
    with positive momentum. Assets with negative momentum are excluded even
    if they rank in the top-k — the portfolio prefers cash over a falling
    asset.
    """
    real_cols = [c for c in prices.columns if c != "CASH"]
    monthly = _month_end_resample(prices[real_cols]).last()

    reb_dates = []
    signals = {}

    for i in range(mom_lookback_m, len(monthly)):
        dt = monthly.index[i]
        p_now = monthly.iloc[i]
        p_prev = monthly.iloc[i - mom_lookback_m]

        valid = p_now.notna() & p_prev.notna() & (p_prev > 0)
        if valid.sum() == 0:
            continue

        mom = (p_now[valid] / p_prev[valid]) - 1.0
        top = mom[mom > 0].nlargest(min(top_k, (mom > 0).sum())).index.tolist()

        reb_dates.append(dt)
        row = {t: (t in top) for t in real_cols}
        row["CASH"] = False
        signals[dt] = row

    if not reb_dates:
        raise ValueError("No rebalance dates generated.")

    signals_df = pd.DataFrame(signals).T.astype(bool)
    signals_df.index.name = "rebalance_date"
    return signals_df, pd.DatetimeIndex(reb_dates)


def compute_weights(prices, signals_df, reb_dates, vol_lookback, all_tickers):
    """
    Convert signals into portfolio weights at each rebalance date.

    Order of operations:
      1. Trend filter - redirect to best defensive asset if SPY < MA.
      2. Inverse-vol weighting across selected assets.
      3. If only one asset qualifies, split 50/50 with cash.
      4. Equity cap - cap SPY+QQQ combined at EQUITY_CAP, overflow to TLT.
    """
    real_cols = [t for t in all_tickers if t != "CASH"]
    daily_ret = prices[real_cols].pct_change()
    spy_monthly = _month_end_resample(prices["SPY"]).last()
    weights_dict = {}

    for dt in reb_dates:

        #Trend filter
        if USE_TREND_FILTER:
            spy_hist = spy_monthly.loc[:dt]
            if len(spy_hist) >= TREND_MA_MONTHS + 1:
                spy_sma = spy_hist.iloc[-TREND_MA_MONTHS:].mean()
                if spy_hist.iloc[-1] < spy_sma:
                    def_assets = [t for t in DEFENSIVE_ASSETS if t in prices.columns]
                    if def_assets:
                        hist_m = _month_end_resample(prices[def_assets]).last().loc[:dt]
                        if len(hist_m) >= MOM_LOOKBACK_M + 1:
                            def_mom = (hist_m.iloc[-1] / hist_m.iloc[-MOM_LOOKBACK_M - 1]) - 1
                            best_def = def_mom.idxmax()
                        else:
                            best_def = def_assets[0]
                        weights_dict[dt] = {
                            t: (1.0 if t == best_def else 0.0) for t in all_tickers
                        }
                        continue

        selected = [t for t in real_cols if signals_df.loc[dt, t]]
        if not selected:
            weights_dict[dt] = {t: (1.0 if t == "CASH" else 0.0) for t in all_tickers}
            continue

        #Inverse-vol weighting
        vols = {}
        for t in selected:
            hist = daily_ret.loc[:dt, t].dropna()
            if len(hist) >= vol_lookback:
                v = hist.iloc[-vol_lookback:].std() * np.sqrt(252)
            else:
                hist_m = _month_end_resample(prices[t]).last().pct_change().dropna().loc[:dt]
                v = hist_m.iloc[-3:].std() * np.sqrt(12) if len(hist_m) >= 3 else np.nan
            if v and not (np.isnan(v) or v <= 0):
                vols[t] = v

        if vols:
            inv = {t: 1.0 / v for t, v in vols.items()}
            total = sum(inv.values())
            asset_w = {t: iv / total for t, iv in inv.items()}
        else:
            asset_w = {t: 1.0 / len(selected) for t in selected}

        # Cash sleeve when only one asset qualifies
        cash_w = 0.0
        if len(selected) == 1:
            cash_w = 0.50
            asset_w = {t: w * 0.50 for t, w in asset_w.items()}

        # Equity cap
        if USE_EQUITY_CAP:
            equity_w = sum(asset_w.get(t, 0.0) for t in EQUITY_TICKERS)
            if equity_w > EQUITY_CAP:
                overflow = equity_w - EQUITY_CAP
                scale = EQUITY_CAP / equity_w
                for t in EQUITY_TICKERS:
                    if t in asset_w:
                        asset_w[t] *= scale
                if "TLT" in real_cols and "TLT" not in asset_w:
                    asset_w["TLT"] = overflow
                else:
                    cash_w += overflow

        row = {t: 0.0 for t in all_tickers}
        row.update(asset_w)
        row["CASH"] = cash_w
        weights_dict[dt] = row

    weights_df = pd.DataFrame(weights_dict).T
    weights_df.index.name = "rebalance_date"
    weights_df = weights_df.div(weights_df.sum(axis=1), axis=0)
    return weights_df


def apply_vol_targeting(weights_df, prices, all_tickers):
    """
    Scale the portfolio down into cash when realised vol exceeds TARGET_VOL.
    The scale factor is capped at 1.0, so this never adds leverage.
    """
    if not USE_VOL_TARGET:
        return weights_df

    real_cols = [t for t in all_tickers if t != "CASH"]
    daily_ret = prices[real_cols].pct_change()
    daily_ret["CASH"] = 0.0
    scaled = weights_df.copy()

    for dt in weights_df.index:
        w = weights_df.loc[dt]
        hist = daily_ret.loc[:dt].iloc[-VOL_SCALE_WINDOW:]
        held = [t for t in all_tickers if t in hist.columns and w[t] > 0]

        if len(hist) < 20 or not held:
            continue

        port_hist = (hist[held] * w[held].values).sum(axis=1)
        realised_vol = port_hist.std() * np.sqrt(252)

        if realised_vol <= 0 or np.isnan(realised_vol):
            continue

        scale = min(1.0, TARGET_VOL / realised_vol)
        if scale >= 0.99:
            continue

        risky_w = w.drop("CASH")
        scaled.loc[dt, risky_w.index] = (risky_w * scale).values
        scaled.loc[dt, "CASH"] = 1.0 - (risky_w * scale).sum()

    scaled = scaled.div(scaled.sum(axis=1), axis=0)
    return scaled

# Backtest

def run_backtest(prices, weights_df, all_tickers, benchmark):
    """
    Simulate day-by-day returns.

    Weights are stamped on the execution date (the first trading day after the
    month-end signal date) and then shifted one day forward before multiplying
    by returns. This prevents same-day look-ahead bias entirely.
    """
    daily_ret = prices.pct_change().fillna(0.0)
    trading_days = daily_ret.index
    daily_ret["CASH"] = RF_RATE / 252.0

    # Map each signal date to the next available trading day
    exec_dates = {}
    for rd in weights_df.index:
        future = trading_days[trading_days > rd]
        if len(future) > 0:
            exec_dates[rd] = future[0]

    if not exec_dates:
        raise ValueError("No valid execution dates - check price/weight overlap.")

    dw = pd.DataFrame(0.0, index=trading_days, columns=all_tickers)
    for rd, ed in exec_dates.items():
        if ed in dw.index:
            dw.loc[ed] = weights_df.loc[rd].values

    dw = dw.replace(0.0, np.nan).ffill().fillna(0.0)

    first_exec = min(exec_dates.values())
    dw = dw.loc[first_exec:]
    dr = daily_ret.loc[first_exec:]

    held = [t for t in all_tickers if t in dr.columns]
    port_ret = (dw.shift(1).fillna(0.0)[held] * dr[held]).sum(axis=1)
    bm_ret = dr[benchmark]

    return pd.DataFrame({
        "portfolio_return": port_ret,
        "portfolio_value":  100.0 * (1 + port_ret).cumprod(),
        "benchmark_return": bm_ret,
        "benchmark_value":  100.0 * (1 + bm_ret).cumprod(),
    })

# Metrics
def compute_metrics(return_series, rf=0.0):
    r = return_series.dropna()
    n_years = len(r) / 252.0
    cagr = (1 + r).prod() ** (1 / n_years) - 1 if n_years > 0 else np.nan
    ann_vol = r.std() * np.sqrt(252)
    sharpe = (cagr - rf) / ann_vol if ann_vol > 0 else np.nan
    cum = (1 + r).cumprod()
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    monthly = _month_end_resample((1 + r)).prod() - 1
    return {
        "CAGR":                cagr,
        "Ann. Volatility":     ann_vol,
        "Sharpe Ratio":        sharpe,
        "Max Drawdown":        max_dd,
        "Best Month":          monthly.max(),
        "Worst Month":         monthly.min(),
        "Hit Ratio (Monthly)": (monthly > 0).mean(),
    }


def print_metrics_table(port_m, bm_m, corr):
    pct_keys = {
        "CAGR", "Ann. Volatility", "Max Drawdown",
        "Best Month", "Worst Month", "Hit Ratio (Monthly)",
    }
    fmt = "{:<25} {:>15} {:>15}"
    sep = "-" * 58
    print(f"\n{sep}")
    print(f"{'PERFORMANCE SUMMARY':^58}")
    print(sep)
    print(fmt.format("Metric", "Portfolio", f"Benchmark ({BENCHMARK})"))
    print(sep)
    for k, pv in port_m.items():
        bv = bm_m.get(k, np.nan)
        fmt_val = lambda v, k=k: f"{v*100:.2f}%" if k in pct_keys else f"{v:.4f}"
        print(fmt.format(k, fmt_val(pv), fmt_val(bv)))
    print(fmt.format("Corr vs SPY (Monthly)", f"{corr:.4f}", "1.0000"))
    print(f"{sep}\n")

# Charts
def _apply_style():
    plt.rcParams.update({
        "figure.facecolor":   "white",
        "axes.facecolor":     "white",
        "axes.grid":          True,
        "grid.color":         _C["grid"],
        "grid.linewidth":     0.6,
        "grid.linestyle":     "-",
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.spines.left":   True,
        "axes.spines.bottom": True,
        "axes.edgecolor":     _C["spine"],
        "axes.linewidth":     0.8,
        "axes.titlesize":     12,
        "axes.titleweight":   "bold",
        "axes.titlepad":      12,
        "axes.labelsize":     10,
        "axes.labelcolor":    "#2C2C2C",
        "xtick.labelsize":    9,
        "ytick.labelsize":    9,
        "xtick.color":        "#555555",
        "ytick.color":        "#555555",
        "xtick.major.size":   3,
        "ytick.major.size":   3,
        "legend.fontsize":    9,
        "legend.frameon":     True,
        "legend.framealpha":  0.95,
        "legend.edgecolor":   _C["spine"],
        "legend.borderpad":   0.5,
        "font.family":        "DejaVu Sans",
        "font.size":          10,
    })


def _save(fig, filename, charts_dir="charts"):
    os.makedirs(charts_dir, exist_ok=True)
    path = os.path.join(charts_dir, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", edgecolor="none")
    print(f"  Saved -> {path}")
    plt.close(fig)


def _fmt_date_axis(ax, years=2):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(years))
    ax.tick_params(axis="x", rotation=0)


def _polish_spines(ax):
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_C["spine"])


def chart_equity_curve(results):
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(results.index, results["portfolio_value"],
            color=_C["port"], lw=2.0, label="Portfolio", zorder=3)
    ax.plot(results.index, results["benchmark_value"],
            color=_C["bench"], lw=1.6, ls="--",
            label=f"Benchmark ({BENCHMARK})", zorder=2)

    # Shade periods where portfolio leads the benchmark
    ax.fill_between(
        results.index,
        results["portfolio_value"], results["benchmark_value"],
        where=(results["portfolio_value"] >= results["benchmark_value"]),
        color=_C["port"], alpha=0.07, zorder=1,
    )

    last = results.index[-1]
    for col, color, lbl in [
        ("portfolio_value", _C["port"],  "Portfolio"),
        ("benchmark_value", _C["bench"], BENCHMARK),
    ]:
        val = results[col].iloc[-1]
        ax.text(last, val, f"  {val:.0f}", color=color,
                fontsize=8.5, va="center", clip_on=False)

    ax.axhline(100, color=_C["neutral"], lw=0.7, ls=":", zorder=0)
    ax.set_title("Cumulative Performance (Indexed to 100)")
    ax.set_ylabel("Portfolio Value ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(loc="upper left")
    _fmt_date_axis(ax)
    _polish_spines(ax)
    fig.tight_layout()
    _save(fig, "equity_curve.png")


def chart_drawdown(results):
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 5))

    def drawdown(values):
        return (values - values.cummax()) / values.cummax() * 100

    port_dd = drawdown(results["portfolio_value"])
    bm_dd = drawdown(results["benchmark_value"])

    ax.fill_between(results.index, port_dd, 0, color=_C["neg"], alpha=0.18, zorder=1)
    ax.plot(results.index, port_dd, color=_C["neg"], lw=1.6, label="Portfolio", zorder=2)
    ax.plot(results.index, bm_dd, color=_C["bench"], lw=1.4, ls="--",
            label=f"Benchmark ({BENCHMARK})", zorder=3)
    ax.axhline(0, color=_C["spine"], lw=0.8, zorder=0)

    for dd, color, lbl in [(port_dd, _C["neg"], "Portfolio"), (bm_dd, _C["bench"], BENCHMARK)]:
        idx = dd.idxmin()
        ax.annotate(
            f"{lbl}\n{dd.min():.1f}%",
            xy=(idx, dd.min()), xytext=(0, -30), textcoords="offset points",
            ha="center", fontsize=8, color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
        )

    ax.set_title("Drawdown from Peak")
    ax.set_ylabel("Drawdown (%)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.legend(loc="lower left")
    _fmt_date_axis(ax)
    _polish_spines(ax)
    fig.tight_layout()
    _save(fig, "drawdown_curve.png")


def chart_monthly_heatmap(results):
    """
    Calendar heatmap of monthly portfolio returns.
    Years run newest-to-oldest top-to-bottom; the right margin shows
    the compounded annual total for each year.
    """
    _apply_style()

    monthly = (_month_end_resample(1 + results["portfolio_return"]).prod() - 1) * 100
    years = sorted(monthly.index.year.unique())
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    matrix = np.full((len(years), 12), np.nan)
    for dt, val in monthly.items():
        matrix[years.index(dt.year), dt.month - 1] = val

    # Newest year at top
    matrix = matrix[::-1]
    years_plot = list(reversed(years))

    annual = {
        y: (1 + monthly[monthly.index.year == y] / 100).prod() - 1
        for y in years
        if (monthly.index.year == y).any()
    }

    fig, ax = plt.subplots(figsize=(13, max(5, len(years) * 0.48)))
    im = ax.imshow(matrix, cmap=plt.cm.RdYlGn, vmin=-6, vmax=6,
                   aspect="auto", interpolation="nearest")

    for r, y in enumerate(years_plot):
        for c in range(12):
            val = matrix[r, c]
            if np.isnan(val):
                continue
            text_color = "white" if abs(val) > 3.5 else "#1a1a1a"
            ax.text(c, r, f"{val:+.1f}%", ha="center", va="center",
                    fontsize=7.5, color=text_color)

    # Annual totals on a twin axis to the right
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(range(len(years_plot)))
    ax2.set_yticklabels(
        [f"{annual.get(y, np.nan)*100:+.1f}%" for y in years_plot], fontsize=8
    )
    for sp in ("top", "left", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_color(_C["spine"])
    ax2.tick_params(axis="y", length=0)

    ax.set_xticks(range(12))
    ax.set_xticklabels(month_labels, fontsize=9)
    ax.set_yticks(range(len(years_plot)))
    ax.set_yticklabels(years_plot, fontsize=9)
    ax.tick_params(length=0)

    # White cell borders via minor gridlines
    ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(years_plot), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.grid(which="major", visible=False)
    ax.spines[:].set_visible(False)

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                        fraction=0.025, pad=0.08, aspect=40)
    cbar.set_label("Monthly Return (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_title("Monthly Returns Heatmap  (right column = annual total)", pad=14)
    fig.tight_layout()
    _save(fig, "monthly_returns.png")


def chart_asset_allocation(weights_df, all_tickers):
    """
    Paired horizontal bar chart showing average weight and % of periods held
    for each asset. More legible than a stacked area for a summary view.
    """
    _apply_style()

    active = [t for t in all_tickers if weights_df[t].sum() > 0]
    avg_w = [weights_df[t].mean() * 100 for t in active]
    time_held = [(weights_df[t] > 0.005).mean() * 100 for t in active]

    n = len(active)
    y = np.arange(n)
    h = 0.35

    fig, ax = plt.subplots(figsize=(9, max(4, n * 0.7 + 1.5)))
    colors = [_ASSET_COLORS.get(t, "#9E9E9E") for t in active]

    bars_w = ax.barh(y + h / 2, avg_w, height=h, label="Average weight (%)",
                     color=colors, alpha=0.92, zorder=2)
    bars_t = ax.barh(y - h / 2, time_held, height=h, label="% of periods held",
                     color=colors, alpha=0.45, zorder=2)

    for bar in bars_w:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%", va="center", fontsize=8.5, color=_C["port"])
    for bar in bars_t:
        w = bar.get_width()
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%", va="center", fontsize=8.5, color=_C["neutral"])

    ax.set_yticks(y)
    ax.set_yticklabels(active, fontsize=10)
    ax.set_xlabel("Percent (%)")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_xlim(0, max(max(avg_w), max(time_held)) * 1.20)
    ax.axvline(0, color=_C["spine"], lw=0.8)
    ax.grid(axis="x", color=_C["grid"], linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Asset Allocation Summary\n"
        r"$\bf{Solid}$: average portfolio weight  |  "
        r"$\bf{Faded}$: % of rebalance periods held"
    )
    ax.legend(loc="lower right", fontsize=8.5)
    _polish_spines(ax)
    fig.tight_layout()
    _save(fig, "asset_allocation.png")


def build_charts(results, weights_df, all_tickers):
    print("\nGenerating charts ...")
    chart_equity_curve(results)
    chart_drawdown(results)
    chart_monthly_heatmap(results)
    chart_asset_allocation(weights_df, all_tickers)
    print("  All charts saved to charts/\n")

# Excel export
def _xl_header_style():
    return {
        "font":      Font(name="Arial", bold=True, color="FFFFFF", size=11),
        "fill":      PatternFill("solid", fgColor="1D3557"),
        "alignment": Alignment(horizontal="center", vertical="center", wrap_text=True),
        "border":    Border(bottom=Side(style="medium", color="1D3557")),
    }


def _xl_subheader_style():
    return {
        "font":      Font(name="Arial", bold=True, color="1D3557", size=10),
        "fill":      PatternFill("solid", fgColor="D6E4F0"),
        "alignment": Alignment(horizontal="center", vertical="center"),
    }


def _xl_data_style(even=False):
    return {
        "font":      Font(name="Arial", size=10),
        "fill":      PatternFill("solid", fgColor="F0F4F8" if even else "FFFFFF"),
        "alignment": Alignment(horizontal="center", vertical="center"),
    }


def _apply_xl_style(cell, style):
    for attr, val in style.items():
        setattr(cell, attr, val)


def _set_col_width(ws, col, width):
    ws.column_dimensions[get_column_letter(col)].width = width


def _write_xl_section_header(ws, row, title, col_count, start_col=1):
    ws.merge_cells(
        start_row=row, start_column=start_col,
        end_row=row, end_column=start_col + col_count - 1,
    )
    cell = ws.cell(row=row, column=start_col, value=title)
    _apply_xl_style(cell, _xl_header_style())
    ws.row_dimensions[row].height = 22
    return row + 1


def build_summary_sheet(ws, port_m, bm_m, corr, all_tickers, weights_df, results):
    pct_keys = {
        "CAGR", "Ann. Volatility", "Max Drawdown",
        "Best Month", "Worst Month", "Hit Ratio (Monthly)",
    }
    _set_col_width(ws, 1, 32)
    _set_col_width(ws, 2, 20)
    _set_col_width(ws, 3, 20)
    r = 1

    #Strategy config section
    r = _write_xl_section_header(ws, r, "STRATEGY CONFIGURATION", 2)
    config_rows = [
        ("Tickers",           ", ".join(t for t in all_tickers if t != "CASH")),
        ("Start Date",        START_DATE),
        ("End Date",          str(date.today())),
        ("Momentum Lookback", f"{MOM_LOOKBACK_M} months"),
        ("Vol Lookback",      f"{VOL_LOOKBACK_DAYS} trading days"),
        ("Top K",             TOP_K),
        ("Vol Target",        f"{int(TARGET_VOL*100)}%  (ON)" if USE_VOL_TARGET else "OFF"),
        ("Trend Filter",      f"SPY vs {TREND_MA_MONTHS}m SMA  (ON)" if USE_TREND_FILTER else "OFF"),
        ("Equity Cap",        f"{int(EQUITY_CAP*100)}%  (ON)" if USE_EQUITY_CAP else "OFF"),
    ]
    for lbl, val in config_rows:
        s = _xl_data_style(r % 2 == 0)
        s_bold = {**s, "font": Font(name="Arial", size=10, bold=True)}
        _apply_xl_style(ws.cell(row=r, column=1, value=lbl), s_bold)
        _apply_xl_style(ws.cell(row=r, column=2, value=val), s)
        r += 1

    r += 1

    # Performance metrics section
    r = _write_xl_section_header(ws, r, "PERFORMANCE METRICS", 3)
    for col, txt in enumerate(["Metric", "Portfolio", f"Benchmark ({BENCHMARK})"], 1):
        _apply_xl_style(ws.cell(row=r, column=col, value=txt), _xl_subheader_style())
    r += 1

    metric_rows = list(port_m.items()) + [("Corr vs SPY (Monthly)", corr)]
    for i, (k, pv) in enumerate(metric_rows):
        bv = bm_m.get(k, 1.0 if "Corr" in k else np.nan)
        s = _xl_data_style(i % 2 == 0)
        s_left = {**s, "alignment": Alignment(horizontal="left", vertical="center"),
                  "font": Font(name="Arial", size=10)}
        fmt = lambda v, k=k: f"{v*100:.2f}%" if k in pct_keys else f"{v:.4f}"
        _apply_xl_style(ws.cell(row=r, column=1, value=k), s_left)
        _apply_xl_style(ws.cell(row=r, column=2, value=fmt(pv)), s)
        _apply_xl_style(
            ws.cell(row=r, column=3, value="1.0000" if "Corr" in k else fmt(bv)), s
        )
        r += 1

    r += 1

    # Allocation section
    active = [t for t in all_tickers if weights_df[t].sum() > 0]
    r = _write_xl_section_header(ws, r, "AVERAGE ALLOCATION PER ASSET", 3)
    for col, txt in enumerate(["Asset", "Average Weight", "% Months Held"], 1):
        _apply_xl_style(ws.cell(row=r, column=col, value=txt), _xl_subheader_style())
    r += 1
    for i, t in enumerate(active):
        s = _xl_data_style(i % 2 == 0)
        _apply_xl_style(ws.cell(row=r, column=1, value=t), s)
        _apply_xl_style(ws.cell(row=r, column=2, value=f"{weights_df[t].mean()*100:.1f}%"), s)
        _apply_xl_style(
            ws.cell(row=r, column=3, value=f"{(weights_df[t] > 0.005).mean()*100:.1f}%"), s
        )
        r += 1

    r += 1

    #Turnover section
    w = weights_df[active]
    turnover = (w.diff().abs().sum(axis=1) / 2).iloc[1:]
    r = _write_xl_section_header(ws, r, "TURNOVER SUMMARY", 2)
    for col, txt in enumerate(["Metric", "Value"], 1):
        _apply_xl_style(ws.cell(row=r, column=col, value=txt), _xl_subheader_style())
    r += 1
    turnover_rows = [
        ("Mean Monthly Turnover",   f"{turnover.mean()*100:.1f}%"),
        ("Median Monthly Turnover", f"{turnover.median()*100:.1f}%"),
        ("Max Monthly Turnover",    f"{turnover.max()*100:.1f}%"),
        ("Min Monthly Turnover",    f"{turnover.min()*100:.1f}%"),
    ]
    for i, (lbl, val) in enumerate(turnover_rows):
        s = _xl_data_style(i % 2 == 0)
        s_bold = {**s, "font": Font(name="Arial", size=10, bold=True)}
        _apply_xl_style(ws.cell(row=r, column=1, value=lbl), s_bold)
        _apply_xl_style(ws.cell(row=r, column=2, value=val), s)
        r += 1


def build_weights_sheet(ws, weights_df, all_tickers):
    active = [t for t in all_tickers if weights_df[t].sum() > 0]
    header = ["Rebalance Date"] + active
    _set_col_width(ws, 1, 18)
    for i in range(2, len(header) + 1):
        _set_col_width(ws, i, 14)
    for col, txt in enumerate(header, 1):
        _apply_xl_style(ws.cell(row=1, column=col, value=txt), _xl_subheader_style())
    for i, (dt, row) in enumerate(weights_df[active].iterrows()):
        r = i + 2
        s = _xl_data_style(i % 2 == 0)
        _apply_xl_style(ws.cell(row=r, column=1, value=str(dt.date())), s)
        for col, v in enumerate(row.values, 2):
            _apply_xl_style(ws.cell(row=r, column=col, value=f"{v*100:.1f}%"), s)


def build_daily_sheet(ws, results):
    df = results.copy()
    df.index = df.index.strftime("%Y-%m-%d")
    header = ["Date", "Portfolio Value", "Portfolio Return (%)",
              "Benchmark Value", "Benchmark Return (%)"]
    _set_col_width(ws, 1, 14)
    for i in range(2, len(header) + 1):
        _set_col_width(ws, i, 20)
    for col, txt in enumerate(header, 1):
        _apply_xl_style(ws.cell(row=1, column=col, value=txt), _xl_subheader_style())
    for i, (dt, row) in enumerate(df.iterrows()):
        r = i + 2
        s = _xl_data_style(i % 2 == 0)
        vals = [
            dt,
            round(row["portfolio_value"], 4),
            f"{row['portfolio_return']*100:.4f}%",
            round(row["benchmark_value"], 4),
            f"{row['benchmark_return']*100:.4f}%",
        ]
        for col, v in enumerate(vals, 1):
            _apply_xl_style(ws.cell(row=r, column=col, value=v), s)


def build_monthly_sheet(ws, results):
    port_monthly = _month_end_resample((1 + results["portfolio_return"])).prod() - 1
    bm_monthly = _month_end_resample((1 + results["benchmark_return"])).prod() - 1
    port_cum = _month_end_resample(results["portfolio_value"]).last()
    bm_cum = _month_end_resample(results["benchmark_value"]).last()

    header = ["Month", "Portfolio Return", "Benchmark Return",
              "Portfolio Value", "Benchmark Value", "Excess Return"]
    _set_col_width(ws, 1, 14)
    for i in range(2, len(header) + 1):
        _set_col_width(ws, i, 18)
    for col, txt in enumerate(header, 1):
        _apply_xl_style(ws.cell(row=1, column=col, value=txt), _xl_subheader_style())

    for i, dt in enumerate(port_monthly.index):
        r = i + 2
        pr = port_monthly.loc[dt]
        br = bm_monthly.loc[dt]
        exc = pr - br
        vals = [str(dt.date()), f"{pr*100:.2f}%", f"{br*100:.2f}%",
                round(port_cum.loc[dt], 2), round(bm_cum.loc[dt], 2), f"{exc*100:.2f}%"]
        for col, v in enumerate(vals, 1):
            cell = ws.cell(row=r, column=col, value=v)
            style = _xl_data_style(i % 2 == 0)
            if col == 6:
                style["font"] = Font(
                    name="Arial", size=10, color="166534" if exc >= 0 else "991B1B"
                )
            _apply_xl_style(cell, style)


def export_excel(port_m, bm_m, corr, all_tickers, weights_df, results,
                 filename="portfolio_analytics.xlsx"):
    print("Building Excel workbook ...")
    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "Summary"
    ws_monthly = wb.create_sheet("Monthly Returns")
    ws_weights = wb.create_sheet("Monthly Weights")
    ws_daily = wb.create_sheet("Daily Performance")

    print("  Writing Summary ...")
    build_summary_sheet(ws_summary, port_m, bm_m, corr, all_tickers, weights_df, results)
    print("  Writing Monthly Returns ...")
    build_monthly_sheet(ws_monthly, results)
    print("  Writing Monthly Weights ...")
    build_weights_sheet(ws_weights, weights_df, all_tickers)
    print("  Writing Daily Performance ...")
    build_daily_sheet(ws_daily, results)

    ws_summary.sheet_properties.tabColor = "1D3557"
    ws_monthly.sheet_properties.tabColor = "457B9D"
    ws_weights.sheet_properties.tabColor = "A8DADC"
    ws_daily.sheet_properties.tabColor = "E8E8E8"

    path = os.path.join(OUTPUT_DIR, filename)
    wb.save(path)
    print(f"  Excel saved -> {path}\n")
    return path


def export_csvs(results, weights_df, all_tickers, port_m, bm_m):
    weights_df[all_tickers].to_csv(os.path.join(OUTPUT_DIR, "weights_monthly.csv"))
    results.to_csv(os.path.join(OUTPUT_DIR, "portfolio_daily.csv"))
    rows = [{"label": "Portfolio", **port_m},
            {"label": f"Benchmark_{BENCHMARK}", **bm_m}]
    pd.DataFrame(rows).set_index("label").to_csv(
        os.path.join(OUTPUT_DIR, "metrics_summary.csv")
    )
    print(f"CSVs saved to {OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# Google Sheets export (optional)
# ---------------------------------------------------------------------------

def export_to_google_sheets(port_m, bm_m, corr, all_tickers, weights_df, results):
    if not EXPORT_TO_SHEETS:
        return
    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError:
        print("Google Sheets skipped - run: pip install gspread google-auth")
        return

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    try:
        creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
        client = gspread.authorize(creds)
    except FileNotFoundError:
        print(f"Google Sheets skipped - credentials file not found: {CREDENTIALS_FILE!r}")
        return
    except Exception as exc:
        print(f"Google Sheets auth failed: {exc}")
        return

    print("Exporting to Google Sheets ...")
    sh = client.create(SHEET_TITLE)
    sh.sheet1.update_title("Summary")
    print(f"  Sheet URL: https://docs.google.com/spreadsheets/d/{sh.id}")


#Entry point
OUTPUT_DIR = "."  

def main():
    global OUTPUT_DIR
    script_dir = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(script_dir, "output")
    os.makedirs(os.path.join(OUTPUT_DIR, "charts"), exist_ok=True)

    end_date = str(date.today())
    all_tickers = build_tickers(TICKERS, INCLUDE_VXUS)

    vol_str = f"ON ({int(TARGET_VOL*100)}%)" if USE_VOL_TARGET else "OFF"
    trend_str = f"ON (SPY vs {TREND_MA_MONTHS}m MA)" if USE_TREND_FILTER else "OFF"
    cap_str = f"ON ({int(EQUITY_CAP*100)}%)" if USE_EQUITY_CAP else "OFF"
    print(f"Universe     : {all_tickers}")
    print(f"Period       : {START_DATE} to {end_date}")
    print(f"Vol target   : {vol_str}")
    print(f"Trend filter : {trend_str}")
    print(f"Equity cap   : {cap_str}")
    print(f"Output       : {OUTPUT_DIR}\n")

    print("Downloading data ...")
    prices = download_data(all_tickers, START_DATE, end_date)
    print()

    print("Computing momentum signals ...")
    signals_df, reb_dates = compute_momentum_signals(prices, MOM_LOOKBACK_M, TOP_K)
    print(f"  {len(reb_dates)} rebalance dates ({reb_dates[0].date()} - {reb_dates[-1].date()})\n")

    print("Computing weights ...")
    weights_df = compute_weights(prices, signals_df, reb_dates, VOL_LOOKBACK_DAYS, all_tickers)

    print("Applying vol targeting ...")
    weights_df = apply_vol_targeting(weights_df, prices, all_tickers)
    print(f"  Mean cash weight: {weights_df['CASH'].mean()*100:.1f}%\n")

    print("Running backtest ...")
    results = run_backtest(prices, weights_df, all_tickers, BENCHMARK)
    print(f"  {results.index[0].date()} - {results.index[-1].date()}\n")

    print("Computing metrics ...")
    port_m = compute_metrics(results["portfolio_return"], RF_RATE)
    bm_m = compute_metrics(results["benchmark_return"], RF_RATE)
    pm = _month_end_resample(1 + results["portfolio_return"]).prod() - 1
    bm = _month_end_resample(1 + results["benchmark_return"]).prod() - 1
    corr = pm.corr(bm)
    print_metrics_table(port_m, bm_m, corr)

    orig_dir = os.getcwd()
    os.chdir(OUTPUT_DIR)
    build_charts(results, weights_df, all_tickers)
    os.chdir(orig_dir)

    export_excel(port_m, bm_m, corr, all_tickers, weights_df, results)
    export_csvs(results, weights_df, all_tickers, port_m, bm_m)
    export_to_google_sheets(port_m, bm_m, corr, all_tickers, weights_df, results)


if __name__ == "__main__":
    main()
