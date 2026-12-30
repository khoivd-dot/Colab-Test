"""Tries twelve more rules on a third Alpaca PAPER account. Pretend money only. None of them is proven.

A twelfth of the money each. What a rule does not use waits in cash. All decide on closing prices and trade at the next open.
  X1       Bitcoin or gold (IBIT, GLD): on Wednesdays whichever gained more over 4, 8 and 12 weeks, less of it when prices swing a lot
  X2       stocks and Treasuries with borrowing inside the funds (UPRO, TMF), scaled each month to swing 15% a year
  X3       15 country funds, each held only above its 10-month average
  X4       the two sector funds with the best past year, monthly
  X5       TLT, except in the first eight trading days of each month
  X6 X7    the learner: each January the best tenth of 528 short-term rules, on QQQ and on IWM
  X8 X9    buy a weak close, sell a strong one, on QQQ and on IWM
  X10 X11  in an uptrend buy the lowest close in seven days, sell the highest, on QQQ and on IWM
  X12      SPY in an uptrend: buy after three falls in a row, sell after a rise

  python trials.py          shows what it would do. Sends nothing.
  python trials.py go       sends the orders. Running it again replaces only what changed.
  python trials.py status   how far the fills were from the official opening prices.

Each rule's shares are worked out from public prices since START, and the account is traded to their sum. So a missed run
puts itself right, and rules that hold the same fund can still be told apart.
GitHub runs `go` by itself (.github/workflows/trials.yml). Keys: ALPACA_KEY and ALPACA_SECRET of the third paper account.
"""
import numpy as np
import pandas as pd

import paper
from trades import best, monthly, signals, switch, weak, when

START, MONEY = pd.Timestamp("2026-12-30"), 100_000                                # first open traded, and what a new paper account holds
COUNTRY = "EWA EWO EWK EWC EWQ EWG EWH EWI EWJ EWN EWS EWP EWD EWL EWU".split()
SECTOR = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()
SINCE = {"SPY": 1993, "QQQ": 1999, "IWM": 2000, "TLT": 2002, "GLD": 2004, "IBIT": 2024, "UPRO": 2009, "TMF": 2009, "BTC-USD": 2014, "^IRX": 1993} | dict.fromkeys(COUNTRY, 1996) | dict.fromkeys(SECTOR, 1998)
FUNDS = [s for s in SINCE if s not in ("BTC-USD", "^IRX")]


def bars():
    """Daily bars since 1993 on SPY's trading days: raw Open and Close, and all four prices with dividends counted."""
    d = paper.download(list(SINCE), SINCE, start="1993-02-01", auto_adjust=False).copy()
    for f in ("Close", "Adj Close"):                                              # Yahoo leaves Bitcoin's last day empty for some hours. The next day opens at the same moment
        d[(f, "BTC-USD")] = d[(f, "BTC-USD")].fillna(d[("Open", "BTC-USD")].shift(-1))
    d = d[d["Close"]["SPY"].notna()]
    k = d["Adj Close"] / d["Close"]
    return d[["Open", "Close"]], {f: d[f] * k for f in ("Open", "High", "Low", "Close")}


def weights(a, nxt):
    """Share of its own money each rule wants in each fund after every close. a: bars with dividends counted. nxt: the trading day after each bar."""
    p, idx = a["Close"], a["Close"].index
    ends = nxt.dt.to_period("M").values != idx.to_period("M")                     # last close of the month
    M, r = p[ends], p.pct_change(fill_method=None)
    out = {}

    same_week = nxt.dt.to_period("W").values == idx.to_period("W")
    G = p[["BTC-USD", "GLD"]][(idx.weekday <= 2) & ~(same_week & (nxt.dt.weekday.values <= 2))].dropna()   # Wednesday's close, or the last one before it
    gain = sum(G / G.shift(n) - 1 for n in (4, 8, 12)) / 3
    size = (.2 / (G.pct_change().rolling(12).std() * 52 ** .5)).clip(upper=1)
    out["X1"] = (size * (gain.gt(0) & gain.eq(gain.max(axis=1), axis=0))).where(gain.notna() & size.notna()).rename(columns={"BTC-USD": "IBIT"})

    scale = (.15 / ((.55 * r.SPY + .45 * r.TLT).rolling(60).std() * 252 ** .5)).clip(upper=3)[ends] / 3
    out["X2"] = pd.DataFrame(dict(UPRO=.55 * scale, TMF=.45 * scale))
    mean = M[COUNTRY].rolling(10).mean()
    out["X3"] = (M[COUNTRY] > mean).where(mean.notna()) / len(COUNTRY)
    year = M[SECTOR] / M[SECTOR].shift(12) - 1
    out["X4"] = (year.rank(axis=1, ascending=False, method="first") <= 2).where(year.notna()) / 2
    nth = nxt.groupby(nxt.dt.to_period("M")).cumcount() + 1                       # which trading day of its month comes next
    out["X5"] = (nth > 8).astype(float).where(p.TLT.notna()).to_frame("TLT")
    for f, learner, close, low in (("QQQ", "X6", "X8", "X10"), ("IWM", "X7", "X9", "X11")):
        d = pd.DataFrame({k: v[f] for k, v in a.items()}).dropna().assign(bill=lambda d: (p["^IRX"] / 100 / 252).reindex(d.index).ffill().fillna(0))
        up = d.Close > d.Close.rolling(200).mean()
        out[close] = switch(weak(d) < .2, weak(d) > .8).to_frame(f)
        out[low] = switch((d.Close <= d.Close.rolling(7).min()) & up, d.Close >= d.Close.rolling(7).max()).to_frame(f)
        W, y = signals(d), nxt[d.index].dt.year
        S = monthly(W, d)
        out[learner] = pd.concat([W.loc[y == n, best(S, d, n)].mean(axis=1) for n in range(2006, y.iloc[-1] + 1)]).to_frame(f)
    s = p.SPY.dropna()
    out["X12"] = switch(((r.SPY < 0).rolling(3).sum() == 3) & (s > s.rolling(200).mean()), r.SPY > 0).to_frame("SPY")
    return {k: out[k].dropna().astype(float).reindex(idx).ffill() for k in sorted(out, key=lambda k: int(k[1:]))}


def book(w, raw, start=None, money=None):
    """Shares a rule wants after every close from the one before start, and its value then. It trades at the next open, and only when its weights change."""
    o, c, w = raw["Open"][w.columns], raw["Close"][w.columns].ffill(), w.fillna(0)
    o = o.fillna(c.shift(1))
    cash, n, last, out, worth = money or MONEY / 12, 0 * w.iloc[0], None, {}, {}
    for t in range(c.index.searchsorted(start or START) - 1, len(c)):
        day = c.index[t]
        if last is not None:
            cash, n = cash - ((want - n) * o.iloc[t]).sum(), want
        worth[day] = cash + (n * c.iloc[t]).sum()
        if last is None or (w.iloc[t] - last).abs().max() > 1e-6:
            last = w.iloc[t]
            want = np.floor(last * .99 * worth[day] / c.iloc[t]).fillna(0)        # a little kept back, because the open can be higher
        out[day] = want
    return pd.DataFrame(out).T, pd.Series(worth)


def run(go=False, now=None, api=paper.api, d=None):
    now = now or pd.Timestamp.now("America/New_York")
    day = now.tz_localize(None).normalize()
    equity, held = paper.account_of(api, "X1", FUNDS)
    trade, done = when(now, paper.calendar(api, day - pd.Timedelta(days=10), day + pd.Timedelta(days=21)).index)
    if now.tz_convert("UTC").tz_localize(None).normalize() <= done:               # Bitcoin's day ends at midnight UTC
        raise paper.TooLate("Yesterday's coin prices are not out yet. The next run picks it up.")
    raw, a = bars() if d is None else d
    raw, a = raw[:done], {k: v[:done] for k, v in a.items()}
    seen = raw["Close"].drop(columns="^IRX").apply(lambda x: x.last_valid_index())
    if (seen != done).any():
        raise SystemExit(f"Prices stop at {seen.min().date()} and {done.date()} is needed, so nothing was worked out for {list(seen.index[seen != done])}.")
    nxt = pd.Series(raw.index, raw.index).shift(-1).fillna(trade)
    want, worth = pd.Series(0.0, FUNDS), 0
    for k, w in weights(a, nxt).items():
        n, v = book(w, raw)
        want, worth = want.add(n.iloc[-1], fill_value=0), worth + v.iloc[-1]
        print(k, ", ".join(f"{int(x)} {s}" for s, x in n.iloc[-1].items() if x) or "cash", f"| {v.iloc[-1] / (MONEY / 12) - 1:+.2%} by calculation")
    if equity < .9 * worth:
        raise SystemExit("This account has too little money for these rules, so nothing was sent.")
    todo = {s: int(x) - held.get(s, 0) for s, x in want.items() if int(x) != held.get(s, 0)}
    print(f"Paper account: ${equity:,.0f} | bar of {done.date()} | order for the open of {trade.date()}")
    for s, n in todo.items():
        print(f"  {'buy' if n > 0 else 'sell'} {abs(n):,} {s} about ${abs(n) * raw['Close'][s].iloc[-1]:,.0f}")
    return todo, paper.send(api, todo, "X1", trade, "opg", go, now)


def status(api=paper.api, raw=None):
    """How much worse than the official opening price the fills were, on average."""
    fills = [o for o in api("GET", "/orders", params=dict(status="all", limit=500)) if float(o["filled_qty"] or 0)]
    if not fills:
        return print("No filled orders yet.")
    f = pd.DataFrame([dict(day=pd.Timestamp(o["filled_at"]).tz_convert("America/New_York").tz_localize(None).normalize(), s=o["symbol"], price=float(o["filled_avg_price"]), side=1 if o["side"] == "buy" else -1) for o in fills])
    raw = paper.download(sorted(set(f.s) | {"SPY"}), start=str(f.day.min().date()), auto_adjust=False)["Open"] if raw is None else raw
    off = pd.Series([(x.price / raw[x.s].get(x.day, np.nan) - 1) * x.side for x in f.itertuples()]).dropna()
    print(f"{len(off)} fills, {off.mean():+.3%} worse than the official open (minus is better)")
    print("Average gap to the official open:", "not known yet" if off.empty else "under 0.02%" if off.mean() < .0002 else "0.02% to 0.05%" if off.mean() < .0005 else "over 0.05%")
    return off


if __name__ == "__main__":
    paper.main(run, lambda: len(status() or []))
