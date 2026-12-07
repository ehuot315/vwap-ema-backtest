"""
vwap_ema_study.py
Does a VWAP + 9 EMA "reclaim" day-trading strategy have an edge after costs?
Signals are computed on bar closes and filled on the next 5-minute bar's open.
"""
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta, timezone
from typing import Optional
import os
import numpy as np
import pandas as pd

NY = "America/New_York"


@dataclass(frozen=True)
class Params:
    ema_len: int = 9               # EMA on the signal chart
    trend_len: int = 9             # EMA on the hourly chart (direction filter)
    lookback: int = 6              # bars: price must have closed on the wrong side this recently
    rr: float = 2.0                # target distance = rr x risk
    stop_buffer: float = 0.02      # $ beyond the VWAP/EMA band
    min_risk_pct: float = 0.0003   # skip trades whose stop is closer than 0.03% of price
    cost_per_share: float = 0.02   # $ round trip (spread + slippage)
    last_entry: time = time(15, 0)
    switch_time: Optional[time] = time(11, 0)   # 5-min signals until then, 15-min after; None = 5-min all day


# ---------------------------------------------------------------- data

def clean(raw):
    df = raw[["open", "high", "low", "close", "volume"]].tz_convert(NY).sort_index()
    return df.between_time("09:30", "15:55")


def load_yf(symbol="SPY"):
    """About a month of 5-minute bars. Smoke test only."""
    import yfinance as yf
    raw = yf.download(symbol, period="1mo", interval="5m", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [c.lower() for c in raw.columns]
    return clean(raw)


def load_alpaca(symbol="SPY", start="2016-01-01", cache_dir="data"):
    """Years of 5-minute bars. Needs ALPACA_KEY and ALPACA_SECRET in the environment.
    Prices are unadjusted: fine for SPY/QQQ, add a split adjustment for stocks that have split."""
    path = os.path.join(cache_dir, f"{symbol}_5m.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    client = StockHistoricalDataClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"])
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(amount=5, unit=TimeFrameUnit.Minute),
        start=pd.Timestamp(start, tz="UTC").to_pydatetime(),
        end=datetime.now(timezone.utc) - timedelta(days=1),   # free plan excludes the most recent data
        feed=DataFeed.SIP,                                    # full-market volume, needed for a real VWAP
    )
    df = clean(client.get_stock_bars(request).df.droplevel("symbol"))
    os.makedirs(cache_dir, exist_ok=True)
    df.to_parquet(path)
    return df


# ---------------------------------------------------------------- signals

def make_signals(bars, p, bar_minutes):
    """Reclaim signals on one timeframe, stamped with the time the signal bar CLOSES,
    which is the earliest moment anyone could act on it."""
    day = bars.index.normalize()
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3
    vwap = (typical * bars["volume"]).groupby(day).cumsum() / bars["volume"].groupby(day).cumsum()
    ema = bars["close"].ewm(span=p.ema_len, adjust=False).mean()
    top, bot = np.maximum(vwap, ema), np.minimum(vwap, ema)
    above = (bars["close"] > top).astype(float)
    below = (bars["close"] < bot).astype(float)

    def prev(s):      # previous bar, same day only
        return s.groupby(day).shift(1).fillna(0)

    def recent(s):    # true on any of the previous `lookback` bars, same day only
        return s.groupby(day).transform(
            lambda x: x.shift(1).rolling(p.lookback, min_periods=1).max()).fillna(0)

    long = (above == 1) & (prev(above) == 0) & (recent(below) == 1)
    short = (below == 1) & (prev(below) == 0) & (recent(above) == 1)
    out = pd.DataFrame({
        "side": long.astype(int) - short.astype(int),
        "stop": np.where(long, bot - p.stop_buffer, top + p.stop_buffer),
    })
    out.index = bars.index + pd.Timedelta(minutes=bar_minutes)
    return out[out["side"] != 0]


def prepare(df, p):
    """Attach to each 5-minute bar what is known at its OPEN: a pending signal, its stop, the hourly trend."""
    sig = make_signals(df, p, 5)
    if p.switch_time is not None:
        agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        bars15 = df.resample("15min").agg(agg).dropna(subset=["close"])
        slow = make_signals(bars15, p, 15)
        sig = pd.concat([sig[sig.index.time <= p.switch_time],
                         slow[slow.index.time > p.switch_time]]).sort_index()
    out = df.copy()
    out["side"] = sig["side"].reindex(out.index).fillna(0).astype(int)
    out["stop"] = sig["stop"].reindex(out.index)
    # Hourly bars labelled by their closing time, so only completed hours are ever used.
    h_close = df["close"].resample("60min", label="right", closed="left").last().dropna()
    trend = np.sign(h_close - h_close.ewm(span=p.trend_len, adjust=False).mean())
    out["trend"] = trend.reindex(out.index, method="ffill").fillna(0)
    return out


# ---------------------------------------------------------------- execution

def simulate_exit(side, entry, stop, target, o, h, l, c, start):
    """Walk forward bar by bar. Stop is checked first: the worst case if both hit in one bar."""
    for j in range(start, len(c)):
        if side == 1:
            if l[j] <= stop:   return j, min(o[j], stop)
            if h[j] >= target: return j, target
        else:
            if h[j] >= stop:   return j, max(o[j], stop)
            if l[j] <= target: return j, target
    return len(c) - 1, c[-1]   # still open at the last bar: exit at the close


def backtest(df, p):
    prepared, trades = prepare(df, p), []
    for _, d in prepared.groupby(prepared.index.normalize()):
        o, h, l, c, side, stop, trend = (d[k].to_numpy() for k in
                                         ("open", "high", "low", "close", "side", "stop", "trend"))
        times, k = d.index.time, 0
        while k < len(c):
            s = side[k]
            if s == 0 or s != trend[k] or times[k] > p.last_entry:
                k += 1
                continue
            entry = o[k]
            risk = (entry - stop[k]) * s
            if risk < p.min_risk_pct * entry:
                k += 1
                continue
            j, exit_px = simulate_exit(s, entry, stop[k], entry + s * p.rr * risk, o, h, l, c, k)
            trades.append({"entry_time": d.index[k], "exit_time": d.index[j], "side": s,
                           "entry": entry, "exit": exit_px, "risk_pct": risk / entry,
                           "R": ((exit_px - entry) * s - p.cost_per_share) / risk})
            k = j + 1          # one position at a time
    return pd.DataFrame(trades)


# ---------------------------------------------------------------- evaluation

def random_baseline(df, trades, p, n_sims=500, seed=0):
    """Same sides, same stop distances, same exits and costs, but random entry times.
    Returns the average R of each simulated run. Takes a minute or so on years of data."""
    rng = np.random.default_rng(seed)
    days = []
    for _, d in df.groupby(df.index.normalize()):
        ok = np.flatnonzero(d.index.time <= p.last_entry)
        days.append((d["open"].to_numpy(), d["high"].to_numpy(),
                     d["low"].to_numpy(), d["close"].to_numpy(), ok))
    sides, risks = trades["side"].to_numpy(), trades["risk_pct"].to_numpy()
    means = np.empty(n_sims)
    for n in range(n_sims):
        total = 0.0
        for s, rp in zip(sides, risks):
            o, h, l, c, ok = days[rng.integers(len(days))]
            k = ok[rng.integers(len(ok))]
            entry = o[k]
            risk = rp * entry
            _, exit_px = simulate_exit(s, entry, entry - s * risk, entry + s * p.rr * risk, o, h, l, c, k)
            total += ((exit_px - entry) * s - p.cost_per_share) / risk
        means[n] = total / len(sides)
    return means


def summarize(trades, all_days, n_boot=2000, seed=0):
    r = trades["R"].to_numpy()
    boot = np.random.default_rng(seed).choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
    equity = np.concatenate([[0.0], r.cumsum()])
    daily = trades.groupby(trades["entry_time"].dt.normalize())["R"].sum().reindex(all_days, fill_value=0.0)
    return {
        "trades": len(r),
        "win_rate": round((r > 0).mean(), 3),
        "avg_R": round(r.mean(), 3),
        "avg_R_95ci": tuple(np.percentile(boot, [2.5, 97.5]).round(3)),
        "total_R": round(r.sum(), 1),
        "max_drawdown_R": round((np.maximum.accumulate(equity) - equity).max(), 1),
        "sharpe_daily_R_annualized": round(daily.mean() / daily.std() * np.sqrt(252), 2),
    }


def sensitivity(df, p, ema_lens=(5, 7, 9, 12, 15, 20), rrs=(1.0, 1.5, 2.0, 3.0)):
    """Average R for each combination. Run on in-sample data only."""
    rows = {e: {rr: backtest(df, replace(p, ema_len=e, rr=rr))["R"].mean() for rr in rrs}
            for e in ema_lens}
    return pd.DataFrame(rows).T.rename_axis(index="ema_len", columns="rr").round(3)


def plot_results(trades, baseline, name):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(trades["exit_time"].dt.tz_localize(None), trades["R"].cumsum())
    ax[0].set(title=f"Equity curve ({name})", ylabel="cumulative R")
    ax[1].hist(baseline, bins=40)
    ax[1].axvline(trades["R"].mean(), color="red")
    ax[1].set(title="Strategy (red line) vs random entries", xlabel="average R per trade")
    fig.tight_layout()
    fig.savefig(f"results_{name}.png", dpi=150)


def report(name, df, p):
    trades = backtest(df, p)
    if len(trades) < 30:
        print(f"{name}: only {len(trades)} trades, too few to conclude anything")
        print(trades.tail())
        return trades
    baseline = random_baseline(df, trades, p)
    stats = summarize(trades, df.index.normalize().unique())
    stats["p_value_vs_random"] = round((baseline >= trades["R"].mean()).mean(), 3)
    print(name, stats)
    plot_results(trades, baseline, name)
    trades.to_csv(f"trades_{name}.csv", index=False)
    return trades


if __name__ == "__main__":
    p = Params()
    df = load_alpaca("SPY") if "ALPACA_KEY" in os.environ else load_yf("SPY")
    cut = pd.Timestamp("2023-01-01", tz=NY)
    train, test = df[df.index < cut], df[df.index >= cut]
    if len(train):
        report("in_sample", train, p)
        print(sensitivity(train, p))
        print("5-min signals all day, avg R:", round(backtest(train, replace(p, switch_time=None))["R"].mean(), 3))
    report("out_of_sample", test, p)

    # Cost check: separates signal quality from transaction costs.
    for name, part in [("in_sample", train), ("out_of_sample", test)]:
        if len(part) == 0:
            continue
        net, gross = backtest(part, p), backtest(part, replace(p, cost_per_share=0.0))
        cost_in_r = (p.cost_per_share / (net["risk_pct"] * net["entry"])).mean()
        print(name, "| gross avg R:", round(float(gross["R"].mean()), 3),
              "| gross win rate:", round(float((gross["R"] > 0).mean()), 3),
              "| avg cost per trade in R:", round(float(cost_in_r), 3))
