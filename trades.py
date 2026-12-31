"""Tries short-term rules on a second Alpaca PAPER account. Pretend money only.

A fifth of the money each. What a rule does not use waits in cash.
  Y1    SPY: buy after a close in the lowest fifth of the day's range, sell after a close in the highest fifth
  Y3    SPY above its 200-day average: buy after the lowest close in seven days, sell after the highest
  N2    SPY, the learner: each January the best tenth of 528 short-term rules on all history so far, in equal parts
  ST8   UGA, a petrol fund: buy at the close five trading days before a market holiday, sell at the last close before it
  ST12  Bitcoin and Ether, half each: hold while above the price 28 days ago, less of it when prices swing a lot
The SPY rules decide on the daily bar and trade at the next open. The coins' day ends at midnight UTC and they trade on the next run.

  python trades.py          shows what it would do. Sends nothing.
  python trades.py go       sends the orders. Running it again replaces only what changed.
  python trades.py status   results so far, for the account and for each rule.

GitHub runs `go` by itself (.github/workflows/trades.yml). Keys: ALPACA_KEY and ALPACA_SECRET of the second paper account.
Orders are ordinary market orders that work all day, because paper accounts do not imitate the auctions: those for the open are sent the evening before,
those for the close 20 minutes before it.
"""
from functools import cache

import numpy as np
import pandas as pd

import paper
from paper import CASH, TooLate, account_of, calendar, download, send

COST = .0002
COINS = ["BTC-USD", "ETH-USD"]                                                    # Yahoo's names. Alpaca says BTC/USD in orders and BTCUSD in positions


def bars():
    """SPY's daily bars since 1993 with dividends counted, UGA's closes, and the daily yield of bills."""
    d = download(["SPY", "UGA", "^IRX"], {"SPY": 1993, "UGA": 2008, "^IRX": 1993}, start="1993-02-01", auto_adjust=True)
    b = d.xs("SPY", axis=1, level=1)[["Open", "High", "Low", "Close"]].dropna()
    return b.assign(UGA=d["Close"]["UGA"], bill=(d["Close"]["^IRX"] / 100 / 252).reindex(b.index).ffill().fillna(0))


def coin_bars():
    """Opens and closes of the coins. Their days run from midnight to midnight UTC."""
    return download(COINS, {"BTC-USD": 2014, "ETH-USD": 2017}, start="2014-09-01", auto_adjust=True)[["Open", "Close"]]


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


def petrol(days):
    """UGA after the close of each trading day: 1 buy, 0 have none, empty: keep what is there. A weekday that is missing is a holiday."""
    back = days.searchsorted(pd.bdate_range(days[0], days[-1]).difference(days))  # the first trading day after each holiday
    x = pd.Series(0.0, days)
    for n in (4, 3, 2, 5):
        i = back - n
        x.iloc[i[i >= 0]] = 1 if n == 5 else np.nan
    return x


def coin_shares(p):
    """Share of its own money in each coin after each daily close p: half each while above the price 28 days ago, sized for 25% yearly swings."""
    live = p.shift(28).notna()
    vol = p.pct_change(fill_method=None).rolling(90, min_periods=60).std() * 365 ** .5
    aim = ((p > p.shift(28)) * live.div(live.sum(axis=1), axis=0) * (.25 / vol).clip(upper=1)).where(vol["BTC-USD"].notna()).dropna(how="all").fillna(0)
    out, now = [], np.zeros(len(COINS))
    for x in aim.values:                                                          # small changes are not worth the fee
        now = np.where((x == 0) | (np.abs(x - now) > .05), x, now)
        out.append(now)
    return pd.DataFrame(out, aim.index, aim.columns)


def when(now, days):
    """The trading day whose open the order reaches, and the last finished trading day."""
    now = now.tz_localize(None)
    today = now.normalize()
    if today in days and pd.Timedelta(hours=9, minutes=20) <= now - today < pd.Timedelta(hours=19):
        raise TooLate("Between 9:20 and 19:00 New York time there is no opening auction to send to. The next run picks it up.")
    done = days[days < today] if now - today < pd.Timedelta(hours=19) else days[days <= today]
    return days[days > done[-1]][0], done[-1]


def coin_orders(api, now, held, part, c):
    if api("GET", "/account")["crypto_status"] != "ACTIVE":
        raise SystemExit("Coins are not switched on for this account.")
    done = now.tz_convert("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    p = c["Close"][:done]
    last = p.dropna().index[-1]
    if last == done - pd.Timedelta(days=1):
        raise TooLate("Yesterday's coin prices are not out yet. The next run picks it up.")
    if last != done:
        raise SystemExit(f"Prices stop at {last.date()} and {done.date()} is needed, so no coins were worked out.")
    want, price, todo = coin_shares(p).iloc[-1], p.iloc[-1], {}
    print(f"COINS | prices up to {done.date()} | wanted:", ", ".join(f"{s[:3]} {want[s]:.0%}" for s in COINS))
    for s in COINS:
        have = held.get(s.replace("-", ""), 0)
        n = round(want[s] * part / price[s] - have, 6) if want[s] else -np.floor(round(have * 1e9, 3)) / 1e9   # nine decimals, never rounded up
        if abs(n) * price[s] > (.05 * part if want[s] else 10):                   # Alpaca takes no coin orders under $10
            todo[s.replace("-", "/")] = float(n)
    return todo, now.tz_localize(None).normalize(), "gtc", price.rename(lambda s: s.replace("-", "/"))


def spy_orders(now, held, part, d, days):
    trade, done = when(now, days)
    d = d[:done]
    if d.index[-1] != done:
        raise SystemExit(f"Prices stop at {d.index[-1].date()} and {done.date()} is needed, so nothing was worked out for SPY.")
    want, price, have = decide(d, trade.year).iloc[-1], d.Close.iloc[-1], held.get("SPY", 0)
    print(f"SPY | holds {have} | bar of {done.date()} | order for the open of {trade.date()} | wanted:", ", ".join(f"{k} {x:.0%}" for k, x in want.items()))
    n = int(want.sum() * part / price) - have
    small = abs(n) * price < .1 * part and want.sum() > 0                         # not worth a trade
    return {"SPY": n} if n and not small else {}, trade, "open", {"SPY": price}


def petrol_orders(now, held, part, d, cal):
    trade, _ = paper.when(now, cal)
    x, have, p = petrol(cal.index)[trade], held.get("UGA", 0), d.UGA[d.index < now.tz_localize(None).normalize()].dropna()
    print(f"UGA | holds {have} | order for the close of {trade.date()} | wanted:", "as it is" if np.isnan(x) else "a fifth" if x else "none")
    need = cal.index[cal.index < now.tz_localize(None).normalize()][-1]
    if x == 1 and not have and p.index[-1] != need:
        raise SystemExit(f"Prices stop at {p.index[-1].date()} and {need.date()} is needed, so nothing was worked out for UGA.")
    n = -have if x == 0 else int(part / p.iloc[-1]) if x == 1 and not have else 0
    return {"UGA": n} if n else {}, trade, "close", {"UGA": p.iloc[-1]}


def run(go=False, now=None, api=paper.api, d=None, c=None):
    now = now or pd.Timestamp.now("America/New_York")
    day = now.tz_localize(None).normalize()
    equity, held = account_of(api, "T1", ["SPY", "UGA"] + [s.replace("-", "") for s in COINS])
    cal = calendar(api, day - pd.Timedelta(days=10), day + pd.Timedelta(days=21))
    part, fund = equity * (1 - CASH) / 5, cache(lambda: bars() if d is None else d)
    print(f"Paper account: ${equity:,.0f}, a fifth for each rule")
    every, missed, wait = {}, [], None
    for work in (lambda: coin_orders(api, now, held, part, coin_bars() if c is None else c), lambda: spy_orders(now, held, part, fund(), cal.index), lambda: petrol_orders(now, held, part, fund(), cal)):
        try:
            todo, trade, kind, price = work()
        except TooLate as e:                                                      # one rule that cannot go on does not stop the others
            print(e)
            continue
        except SystemExit as e:
            print(e)
            missed.append(str(e))
            continue
        for s, n in todo.items():
            print(f"  {'buy' if n > 0 else 'sell'} {abs(n):,} {s} about ${abs(n) * price[s]:,.0f}")
        every |= todo
        try:
            missed += send(api, todo, "T1", trade, kind, go, now, cal.get(trade))
        except paper.Wait as e:
            wait = e
    if wait and not missed:
        raise wait
    return every, missed


def status(api=paper.api, d=None, c=None):
    out = paper.status(api, at="Open", closing=["UGA"])
    if not out:
        return
    first = min(pd.Timestamp(o["filled_at"]) for o in api("GET", "/orders", params=dict(status="all", limit=500)) if float(o["filled_qty"] or 0)).tz_convert("America/New_York").tz_localize(None).normalize()
    d, c = bars() if d is None else d, coin_bars() if c is None else c
    w = pd.concat([decide(d[:f"{y}-12"], y).shift(1).loc[str(y)] for y in range(first.year, d.index[-1].year + 1)])[first:]
    r = w.mul(d.Open.shift(-1) / d.Open - 1, axis=0) + (1 - w).mul(d.bill, axis=0) - COST * w.diff().abs().fillna(0)
    rules = {k: r[k] for k in r}
    days = calendar(api, first, d.index[-1] + pd.Timedelta(days=21)).index
    rules["ST8"] = petrol_returns(petrol(days).ffill().fillna(0).reindex(d.index).fillna(0), d)[first:]
    rules["ST12"] = coin_returns(coin_shares(c["Close"]), c, d.bill)[first:]
    limit = dict(Y1=16, Y3=11, N2=9, ST8=18, ST12=19)                             # worst falls in the backtests, both measured at month-ends
    for k, x in rules.items():
        total = (1 + x.dropna()).cumprod()
        total = total.groupby(total.index.to_period("M")).last()
        fall = 100 * (1 - total / total.cummax().clip(lower=1)).max() if len(total) else 0
        print(f"{k}: {total.iloc[-1] - 1 if len(total) else 0:+.2%} by calculation, worst fall at month-ends {fall:.1f}% (out at {limit[k]}%)" + ("  <-- PAST ITS LIMIT" if fall > limit[k] else ""))
    return out


def petrol_returns(w, d):
    """Daily returns after costs of holding share w of UGA from each close to the next."""
    w = w.shift(1).fillna(0)
    return w * d.UGA.pct_change(fill_method=None).fillna(0) + (1 - w) * d.bill - .001 * w.diff().abs().fillna(0)


def coin_returns(w, c, bill):
    """Daily returns after costs of the coins. What is wanted at a close is held from the next day's open to the open after."""
    w = w.shift(1).dropna()
    move, idle = (c["Open"].shift(-1) / c["Open"] - 1).reindex(w.index), (bill * 252 / 365).reindex(w.index, method="ffill").fillna(0)
    r = (w * move.fillna(0)).sum(axis=1) + (1 - w.sum(axis=1)) * idle - .003 * w.diff().abs().sum(axis=1)
    return r[move["BTC-USD"].notna()]


if __name__ == "__main__":
    paper.main(run, status)
