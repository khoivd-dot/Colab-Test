"""Tries short-term rules on a second Alpaca PAPER account. Pretend money only.

A third of the money each, all in SPY, decided on the daily bar and traded at the next open. The rest waits in cash.
  Y1  buy after a close in the lowest fifth of the day's range, sell after a close in the highest fifth
  Y3  above the 200-day average: buy after the lowest close in seven days, sell after the highest
  N2  the learner: each January the best tenth of 528 short-term rules on all history so far, in equal parts

  python trades.py          shows what it would do. Sends nothing.
  python trades.py go       sends the order for the next open. Running it again replaces it only if it changed.
  python trades.py status   results so far, for the account and for each rule.

GitHub runs `go` by itself (.github/workflows/trades.yml). Keys: ALPACA_KEY and ALPACA_SECRET of the second paper account.
Alpaca takes opening orders from 7pm New York time the evening before until 9:28am. This stops at 9:20.
"""
import numpy as np
import pandas as pd

import paper
from paper import CASH, TooLate, account_of, send

COST = .0002


def bars():
    """SPY's daily bars since 1993 with dividends counted, and the daily yield of bills."""
    import yfinance as yf
    d = yf.download(["SPY", "^IRX"], start="1993-02-01", auto_adjust=True, progress=False)
    d.index = d.index.tz_localize(None).normalize()
    b = d.xs("SPY", axis=1, level=1)[["Open", "High", "Low", "Close"]].dropna()
    return b.assign(bill=(d["Close"]["^IRX"] / 100 / 252).reindex(b.index).ffill().fillna(0))


def switch(buy, sell):
    """1 from the close that says buy until the close that says sell."""
    s = pd.Series(np.nan, buy.index)
    s[sell], s[buy] = 0.0, 1.0
    return s.ffill().fillna(0)


def weak(d):
    """Where in the day's range it closed: 0 at the low, 1 at the high."""
    return ((d.Close - d.Low) / (d.High - d.Low)).where(d.High > d.Low, .5)


def signals(d):
    """The 528 short-term rules on daily bars d: 1 or 0 as known at each close."""
    p, o, i = d.Close, d.Open, weak(d)
    chg, ma200 = p.pct_change(), p.rolling(200).mean()
    gain_, loss_ = chg.clip(lower=0).ewm(alpha=.5, adjust=False).mean(), (-chg.clip(upper=0)).ewm(alpha=.5, adjust=False).mean()
    rsi, gap_ = 100 * gain_ / (gain_ + loss_), o / p.shift(1) - 1
    hold_for = lambda sig, n: sig.astype(float).rolling(n, min_periods=1).max()
    WANT = {}
    for lo in (.05, .1, .15, .2, .25, .3, .4):
        for hi in (.5, .6, .7, .8, .9):
            WANT[f"weak close {lo}, out {hi}"] = switch(i < lo, i > hi)
    for lo in (5, 10, 15, 20, 30):
        for hi in (50, 60, 70, 80, 90):
            WANT[f"rsi2 {lo}, out {hi}"] = switch(rsi < lo, rsi > hi)
    for n in (3, 5, 7, 10, 15, 20):
        WANT[f"{n}-day low, out at {n}-day high"] = switch(p <= p.rolling(n).min(), p >= p.rolling(n).max())
        WANT[f"{n}-day low, out on a rise"] = switch(p <= p.rolling(n).min(), chg > 0)
        WANT[f"{n}-day low, out above 5-day average"] = switch(p <= p.rolling(n).min(), p > p.rolling(5).mean())
    for n in (2, 3, 4):
        falls, rises = (chg < 0).rolling(n).sum() == n, (chg > 0).rolling(n).sum() == n
        WANT[f"{n} falls, out on a rise"] = switch(falls, chg > 0)
        for k in (1, 3, 5):
            WANT[f"{n} falls, hold {k}"], WANT[f"{n} rises, hold {k}"] = hold_for(falls, k), hold_for(rises, k)
    for x_ in (.01, .02, .03):
        for k in (1, 3, 5, 10):
            WANT[f"fall of {x_:.0%}, hold {k}"], WANT[f"rise of {x_:.0%}, hold {k}"] = hold_for(chg <= -x_, k), hold_for(chg >= x_, k)
    for x_ in (.0025, .005, .01):
        for k in (1, 3, 5):
            WANT[f"opened {x_:.2%} lower, hold {k}"], WANT[f"opened {x_:.2%} higher, hold {k}"] = hold_for(gap_ <= -x_, k), hold_for(gap_ >= x_, k)
    for n in (5, 10, 20, 50, 100, 200):
        WANT[f"above {n}-day average"], WANT[f"below {n}-day average"] = (p > p.rolling(n).mean()).astype(float), (p < p.rolling(n).mean()).astype(float)
        WANT[f"{n}-day high, out at {max(3, n // 2)}-day low"] = switch(p >= p.rolling(n).max(), p <= p.rolling(max(3, n // 2)).min())
    for n in (5, 10, 20, 60, 120, 250):
        WANT[f"up over {n} days"], WANT[f"down over {n} days"] = (p > p.shift(n)).astype(float), (p < p.shift(n)).astype(float)
    for k in range(5):
        WANT[f"only after weekday {k}"] = pd.Series((p.index.dayofweek == k).astype(float), p.index)
    for k, w in list(WANT.items()):
        WANT[k + ", uptrend"], WANT[k + ", downtrend"] = w * (p > ma200), w * (p < ma200)
    return pd.DataFrame(WANT)


def monthly(want, d):
    """Monthly returns after costs. What is wanted at a close is held from the next open to the open after."""
    w, move = want.shift(1), d.Open.shift(-1) / d.Open - 1
    r = w.mul(move, axis=0) + (1 - w).mul(d.bill, axis=0) - COST * w.diff().abs().fillna(0)
    r = r[move.notna()].iloc[200:]
    return np.expm1(np.log1p(r).groupby(r.index.to_period("M")).sum())["1994-01":]


def best(S, d, year, share=10):
    """The tenth of the rules with the surest edge over SPY on all months before that year."""
    base = monthly(pd.DataFrame(dict(spy=1.0, bill=0.0), d.index), d)
    S, base = S[S.index.year < year], base[base.index.year < year]
    Y, x = S.values - base.bill.values[:, None], (base.spy - base.bill).values
    m = x - x.mean()
    b = m @ Y / (m @ m)
    a = Y.mean(0) - b * x.mean()
    e = Y - a - np.outer(x, b)
    with np.errstate(invalid="ignore", divide="ignore"):                          # rules that never traded get no score and come last
        t = a / np.sqrt((e ** 2).sum(0) / (len(x) - 2) * (1 / len(x) + x.mean() ** 2 / (m @ m)))
    return S.columns[np.argsort(-t)[:len(t) // share]]


def decide(d, year):
    """Share of its own money each rule wants in SPY after every close of d. year: the year of the next open."""
    W, low7, high7 = signals(d), d.Close.rolling(7).min(), d.Close.rolling(7).max()
    up = d.Close > d.Close.rolling(200).mean()
    return pd.DataFrame(dict(Y1=switch(weak(d) < .2, weak(d) > .8), Y3=switch((d.Close <= low7) & up, d.Close >= high7), N2=W[best(monthly(W, d), d, year)].mean(axis=1)))


def when(now, days):
    """The trading day whose open the order reaches, and the last finished trading day."""
    now = now.tz_localize(None)
    today = now.normalize()
    if today in days and pd.Timedelta(hours=9, minutes=20) <= now - today < pd.Timedelta(hours=19):
        raise TooLate("Between 9:20 and 19:00 New York time there is no opening auction to send to. The next run picks it up.")
    done = days[days < today] if now - today < pd.Timedelta(hours=19) else days[days <= today]
    return days[days > done[-1]][0], done[-1]


def run(go=False, now=None, api=paper.api, d=None):
    now = now or pd.Timestamp.now("America/New_York")
    equity, held = account_of(api, "T1", ["SPY"])
    day = now.tz_localize(None).normalize()
    days = pd.DatetimeIndex([c["date"] for c in api("GET", "/calendar", params=dict(start=str((day - pd.Timedelta(days=10)).date()), end=str((day + pd.Timedelta(days=10)).date())))])
    trade, done = when(now, days)
    d = (bars() if d is None else d)[:done]
    if d.index[-1] != done:
        raise SystemExit(f"Prices stop at {d.index[-1].date()} and {done.date()} is needed, so nothing was worked out.")
    want = decide(d, trade.year).iloc[-1]
    price, have = d.Close.iloc[-1], held.get("SPY", 0)
    n = int(want.mean() * equity * (1 - CASH) / price) - have
    small = abs(n) * price < .02 * equity and want.mean() > 0                     # not worth a trade
    todo = {"SPY": n} if n and not small else {}
    print(f"Paper account: ${equity:,.0f}, holds {have} SPY | bar of {done.date()} | order for the open of {trade.date()}")
    print("wanted in SPY:", ", ".join(f"{k} {x:.0%}" for k, x in want.items()), f"| together {want.mean():.0%} of the account")
    print("  " + (f"{'buy' if n > 0 else 'sell'} {abs(n):,} SPY about ${abs(n) * price:,.0f}" if todo else "nothing to change"))
    return todo, send(api, todo, "T1", trade, "opg", go, now)


def status(api=paper.api, d=None):
    out = paper.status(api, at="Open")
    if not out:
        return
    first = min(pd.Timestamp(o["filled_at"]) for o in api("GET", "/orders", params=dict(status="all", limit=500)) if float(o["filled_qty"] or 0)).tz_convert("America/New_York").tz_localize(None).normalize()
    d = bars() if d is None else d
    w = pd.concat([decide(d[:f"{y}-12"], y).shift(1).loc[str(y)] for y in range(first.year, d.index[-1].year + 1)])[first:]
    r = w.mul(d.Open.shift(-1) / d.Open - 1, axis=0) + (1 - w).mul(d.bill, axis=0) - COST * w.diff().abs().fillna(0)
    total = (1 + r.dropna()).cumprod()
    limit = dict(Y1=16, Y3=11, N2=9)                                              # worst falls in the backtests, both measured at month-ends
    total = total.groupby(total.index.to_period("M")).last()
    for k in w:
        fall = 100 * (1 - total[k] / total[k].cummax().clip(lower=1)).max() if len(total) else 0
        print(f"{k}: {total[k].iloc[-1] - 1 if len(total) else 0:+.2%} by calculation, worst fall at month-ends {fall:.1f}% (out at {limit[k]}%)" + ("  <-- PAST ITS LIMIT" if fall > limit[k] else ""))
    return out


if __name__ == "__main__":
    paper.main(run, status)
