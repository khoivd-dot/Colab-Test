"""Runs the paper portfolio (portfolio.py) on an Alpaca PAPER account. Pretend money only: the address below is the paper one.

  %run paper.py          shows what it would do and when to run it next. Sends nothing.
  %run paper.py go       sends the orders for the next closing auction. Running it again replaces them.
  %run paper.py status   results so far, with the dividends and interest that paper accounts leave out.

GitHub runs `go` by itself three times per trading day (.github/workflows/paper.yml). By hand on Colab it works the same.
Use a paper account that holds nothing else. Keys, named ALPACA_KEY and ALPACA_SECRET: GitHub's or Colab's secrets, never in a file.
Alpaca takes closing orders from 7pm New York time the evening before until 10 minutes before the close. This stops 15 minutes before.
"""
import os
import sys
import time

import pandas as pd
import requests

from portfolio import MUNI, auction_days, holdings

URL = "https://paper-api.alpaca.markets/v2"
FUNDS = ["SPY", "EFA", "TLT"] + MUNI
CASH = .005                                                                       # kept back, so a price move before the close cannot cause borrowing


class TooLate(Exception):
    """Nothing wrong: the next run picks it up."""


def key(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        from google.colab import userdata
    except ImportError:
        raise SystemExit(f"The secret {name} is not set.")
    return userdata.get(name)


def api(method, path, **kw):
    r = requests.request(method, URL + path, timeout=30, headers={"APCA-API-KEY-ID": key("ALPACA_KEY"), "APCA-API-SECRET-KEY": key("ALPACA_SECRET")}, **kw)
    if not r.ok:
        raise RuntimeError(f"Alpaca said {r.status_code}: {r.text[:200]}")
    return r.json() if r.text else None


def download(names, since=None, **kw):
    """Daily prices from Yahoo, tried again if some are missing. since: the year each name must go back to, or it stops.
    One name at a time: on a new machine several at once can lock yfinance's cache file, and then a name comes back empty or too short."""
    import yfinance as yf
    for wait in (5, 15, 0):
        d = yf.download(names, progress=False, threads=False, **kw)
        first = d["Close"].reindex(columns=names).apply(lambda x: x.first_valid_index())
        short = [s for s in names if pd.isna(first[s]) or since and first[s].year > since[s]]
        if not short:
            break
        time.sleep(wait)
    if short and since:
        raise SystemExit(f"Not enough price history for {short}, so nothing was worked out.")
    d.index = d.index.tz_localize(None).normalize()
    return d


def prices(period="3y", adjusted=False):
    d = download(FUNDS, period=period, auto_adjust=adjusted)
    p = d["Close"].copy()
    p["TREND"] = d["Close" if adjusted else "Adj Close"]["SPY"]                    # the trend rule counts dividends, as in the tests
    return p


def when(now, cal):
    """The trading day whose close these orders reach, and the one after. cal: closing time by trading day."""
    today = now.tz_localize(None).normalize()
    if today in cal.index:
        cutoff = cal[today] - pd.Timedelta(minutes=15)
        if now.tz_localize(None) < cutoff:
            return today, cal.index[cal.index > today][0]
        if now.hour < 19:
            raise TooLate(f"Too late for today's close ({cutoff:%H:%M} New York time). Alpaca takes orders for the next one from 19:00 New York time.")
    later = cal.index[cal.index > today]
    return later[0], later[1]


def target(row, munis):
    """Share of the money in each fund. What is missing from 1 stays in cash, standing in for bills."""
    t = {m: 1 / 3 / len(munis) for m in munis} if row.MUNI else {"SPY": 1 / 3} if row.SPY else {}
    return t | {f: 1 / 3 for f in ("EFA", "TLT") if row[f]}


def tradable(api, s):
    try:
        return api("GET", f"/assets/{s}")["tradable"]
    except RuntimeError as e:
        if "said 404" in str(e):
            return False
        raise


def trades(want, held, price, equity, month_end):
    """Whole shares to buy (+) or sell (-). Between month-ends only funds that come, go or were filled less than half are touched."""
    buy = {s for s, x in want.items() if held.get(s, 0) * price[s] < .5 * x * equity}
    new = sum(want[s] for s in buy)
    free = 1 - sum(n * price[s] for s, n in held.items() if s in want and s not in buy) / equity
    fit = 1 if month_end or not new else min(1, free / new)                       # never more than the cash there is
    out = {}
    for s in sorted(set(want) | set(held)):
        if month_end or s not in want or s in buy:
            n = (int(want[s] * fit * equity * (1 - CASH) / price[s]) if s in want else 0) - held.get(s, 0)
            if n:
                out[s] = n
    return out


def calendar(api, a, b):
    """Closing time of every trading day from a to b."""
    return pd.Series({pd.Timestamp(c["date"]): pd.Timestamp(f'{c["date"]} {c["close"]}') for c in api("GET", "/calendar", params=dict(start=str(a.date()), end=str(b.date())))})


def account_of(api, name, funds):
    """Equity and shares held. Stops if the keys belong to the other paper account."""
    if any(o["client_order_id"][:3] in {"P1-", "T1-"} - {name + "-"} for o in api("GET", "/orders", params=dict(status="all", limit=500))):
        raise SystemExit("These keys belong to the other paper account. Each account needs its own keys.")
    held = {x["symbol"]: float(x["qty"]) if x.get("asset_class") == "crypto" else int(float(x["qty"])) for x in api("GET", "/positions")}
    if set(held) - set(funds):
        raise SystemExit(f"This account also holds {sorted(set(held) - set(funds))}. Use a separate paper account for this portfolio.")
    return float(api("GET", "/account")["equity"]), held


def ready(now, trade):
    """Alpaca takes auction orders on the day itself or from 19:00 the evening before. Over weekends and holidays: wait."""
    days = (trade - now.tz_localize(None).normalize()).days
    return days == 0 or days == 1 and now.hour >= 19


def send(api, todo, name, trade, auction, go, now):
    """Puts the orders in for the open (opg) or close (cls) of that day, or for right now (gtc, coins only).
    Replaces earlier ones of the same kind that differ. Returns what was refused."""
    mine = lambda: [o for o in api("GET", "/orders", params=dict(status="open", limit=500)) if o["client_order_id"].startswith(name + "-") and o["time_in_force"] == auction]
    if {o["symbol"]: float(o["qty"]) * (1 if o["side"] == "buy" else -1) for o in mine() if o["client_order_id"].startswith(f"{name}-{trade.date()}-")} == todo:
        print("These orders are already in." if todo else "No orders waiting.")
        return []
    if go and not ready(now, trade):
        print("Nothing sent yet. Alpaca takes these orders from 19:00 New York time the evening before, so the next run does it.")
        return []
    if not go:
        print("Nothing sent. Run it with `go` to send these." if todo else "Nothing sent. Orders from an earlier run are still waiting.")
        return []
    for o in mine():
        api("DELETE", f"/orders/{o['id']}")
    for _ in range(10):
        if not mine():
            break
        time.sleep(1)
    else:
        raise SystemExit("Earlier orders are still being cancelled, so no new ones were sent. Try again in a minute.")
    missed = []
    for s, n in sorted(todo.items(), key=lambda x: x[1] > 0):                     # sales first
        try:
            api("POST", "/orders", json=dict(symbol=s, qty=str(abs(n)) if isinstance(n, int) else f"{abs(n):.9f}", side="buy" if n > 0 else "sell", type="market", time_in_force=auction, client_order_id=f"{name}-{trade.date()}-{s.replace('/', '')}-{int(time.time())}"))
        except RuntimeError as e:
            print("  NOT SENT", s, "|", e)
            missed.append(s)
    print(f"{len(todo) - len(missed)} of {len(todo)} orders sent to the paper account.")
    return missed


def run(go=False, now=None, api=api, p=None, auctions=None):
    now = now or pd.Timestamp.now("America/New_York")
    day = now.tz_localize(None).normalize()
    equity, held = account_of(api, "P1", FUNDS)
    cal = calendar(api, day - pd.Timedelta(days=10), day + pd.Timedelta(days=75))
    trade, after = when(now, cal)
    p = prices() if p is None else p
    spy = p.TREND.dropna()
    if spy.index[-1] < cal.index[cal.index < day][-1]:
        raise SystemExit(f"Prices stop at {spy.index[-1].date()}, so nothing was worked out.")
    last = p.ffill(limit=5).iloc[-1]
    w = holdings(cal.index, spy, auction_days(live=True) if auctions is None else auctions)
    if w.loc[after].isna().any():
        raise SystemExit("Not enough price history for the trend rule, so nothing was worked out.")
    munis = [m for m in MUNI if last[m] > 0 and tradable(api, m)] if w.loc[after].MUNI else []
    if w.loc[after].MUNI and len(munis) < len(MUNI) / 2:
        raise SystemExit(f"Only {len(munis)} of the {len(MUNI)} bond funds can be traded, so nothing was worked out.")
    want, month_end = target(w.loc[after], munis), after.month != trade.month
    blank = [s for s in want if not last[s] > 0]
    if blank:
        raise SystemExit(f"No price for {blank}, so nothing was worked out.")
    todo = trades(want, held, last, equity, month_end)

    print(f"Paper account: ${equity:,.0f} | prices up to {spy.index[-1].date()} | orders for the close of {trade.date()}")
    for s, n in todo.items():
        print(f"  {'buy ' if n > 0 else 'sell'} {abs(n):>6,} {s:<4} about ${abs(n) * last[s]:,.0f}")
    if not todo:
        print("  nothing to change")
    if month_end:
        ends = spy.groupby(spy.index.to_period("M")).last().tail(10)
        gap = ends.iloc[-1] / ends.mean() - 1
        print(f"SPY is {gap:+.1%} from its 10-month average." + (" That is close, so run this again in the last hour before the close." if abs(gap) < .02 and not w.loc[after].MUNI else ""))
    missed = send(api, todo, "P1", trade, "cls", go, now)
    for a, b in zip(cal.index[:-1], cal.index[1:]):
        if a > trade and (a.month != b.month or (w.loc[a] != w.loc[b]).any()):
            print(f"Next run: for the close of {a.date()}, from 19:00 the evening before until 15 minutes before the close (New York time). An auction date announced later can bring this forward.")
            break
    return todo, missed


def main(run, status):
    word = sys.argv[1] if len(sys.argv) > 1 else ""
    if word not in ("", "go", "status"):
        raise SystemExit("Use it with nothing, `go` or `status`")
    try:
        missed = status() and [] if word == "status" else run(go=word == "go")[1]
    except TooLate as e:
        raise SystemExit(print(e))
    if missed:
        raise SystemExit(f"Not sent: {missed}")


def status(api=api, at="Close", closing=()):
    """at: the official price the fills are compared with. closing: symbols that trade at the close whatever `at` says."""
    done = [o for o in api("GET", "/orders", params=dict(status="all", limit=500)) if float(o["filled_qty"] or 0)]
    account = api("GET", "/account")
    if not done:
        return print("No filled orders yet.")
    zone = lambda o: "UTC" if "/" in o["symbol"] else "America/New_York"          # the coins' day ends at midnight UTC
    f = pd.DataFrame([dict(day=pd.Timestamp(o["filled_at"]).tz_convert(zone(o)).tz_localize(None).normalize(), s=o["symbol"].replace("/", "-"),
                           n=float(o["filled_qty"]) * (1 if o["side"] == "buy" else -1), price=float(o["filled_avg_price"])) for o in done])
    used, first = sorted(set(f.s) | {"SPY"}), f.day.min()
    h = download(used + ["^IRX"], start=str((first - pd.Timedelta(days=7)).date()), auto_adjust=False, actions=True)
    close, div = h["Close"].ffill()[first:], h["Dividends"].fillna(0)[first:]     # coins have weekends, funds do not
    bill = close["^IRX"].fillna(0) / 100
    n = f.pivot_table(index="day", columns="s", values="n", aggfunc="sum").reindex(close.index).fillna(0).cumsum()
    spent = (f.n * f.price).groupby(f.day).sum().reindex(close.index).fillna(0).cumsum()
    fees = -sum(float(a["net_amount"]) for a in api("GET", "/account/activities/CFEE", params=dict(page_size=100))) if any("-" in s for s in used) else 0   # Alpaca's cut of coin sales
    cash = float(account["cash"]) + fees + spent.iloc[-1] - spent
    days = close.index.to_series().diff().dt.days.fillna(0)
    dividends = (n.shift().fillna(0) * div[n.columns]).sum().sum()
    interest = (cash.shift() * bill.shift() * days / 365).fillna(0).sum()
    start, now = float(account["cash"]) + fees + spent.iloc[-1], float(account["equity"]) + dividends + interest
    index = (close.SPY.iloc[-1] + div.SPY.iloc[1:].sum()) / close.SPY.iloc[0] - 1
    f["off"] = [(x.price / h["Close" if x.s in closing else at][x.s].get(x.day, float("nan")) - 1) * (1 if x.n > 0 else -1) for x in f.itertuples()]
    print(f"Since {first.date()}: ${start:,.0f} is now ${now:,.0f} ({now / start - 1:+.2%}). SPY over the same time {index:+.2%}.")
    print(f"That includes ${dividends:,.0f} of dividends and ${interest:,.0f} of interest on idle cash, which Alpaca leaves out.")
    print(f"{len(f)} orders filled. How much worse than the official price (minus is better):", ", ".join(f"{s} {x.mean():+.3%} in {len(x)}" for s, x in f.groupby("s").off))
    return start, now, dividends, interest


if __name__ == "__main__":
    main(run, status)
