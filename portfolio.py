"""The paper portfolio: three equal parts, each run by rules that survived every test.

  US part        SPY while it is above its 10-month average at month-end, bills if not (H1).
                 In January: an equal mix of closed-end city and state bond funds instead (U4).
  Foreign part   EFA from November to April, bills otherwise (W6).
  Treasury part  TLT, but bills from the first trading day of the month through the 30-year Treasury auction (U2).

Back to equal parts at each month-end. No borrowing, no short selling, no options. It places no orders.
On Google Colab, `python portfolio.py` prints what it holds now and the next changes.
"""
import pandas as pd
import requests

MUNI = "NUV NAD NEA NVG NZF MYI MQY VKQ VGM VMO KTF EIM PML LEO DSM MUA".split()        # those that still have prices
AUCTIONS = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
            "?filter=security_type:eq:Bond,original_security_term:eq:30-Year,inflation_index_security:eq:No,auction_date:gte:1979-01-01&fields=auction_date&sort=auction_date&page[size]=10000")


RECENT = "https://www.treasurydirect.gov/TA_WS/securities/{}?format=json&type=Bond&days=200"


def auction_days(live=False):
    """Every 30-year auction. The full file can lag by months, so live adds the Treasury's current list."""
    r = requests.get(AUCTIONS, timeout=60)
    r.raise_for_status()
    days = {pd.Timestamp(x["auction_date"]) for x in r.json()["data"]}
    if live:
        now = pd.Timestamp.now().normalize()
        for part in ("auctioned", "announced"):
            r = requests.get(RECENT.format(part), timeout=60)
            r.raise_for_status()
            days |= {pd.Timestamp(x["competitiveAuctionCloseDate"]).normalize() for x in r.json()
                     if x["originalSecurityTerm"] == "30-Year" and x["inflationProtected"] == "No" and x["competitiveAuctionCloseDate"]}
        if max(days) < now - pd.Timedelta(days=45):
            raise SystemExit(f"Auction dates stop at {max(days).date()}, so the Treasury part cannot be worked out.")
    return pd.DatetimeIndex(sorted(days))


def holdings(idx, spy, auctions):
    """1 or 0 for each fund on each day of idx, decided at the close before. Whatever a part does not hold sits in bills."""
    mo = idx.to_period("M")
    ends = spy.groupby(spy.index.to_period("M")).last()
    up = (ends > ends.rolling(10).mean()).astype(float).where(ends.rolling(10).count() == 10)
    known = pd.Series(up.values, up.index + 1)                                # last month-end decides this month
    trend = known.reindex(known.index.union(mo.unique())).ffill().reindex(mo).values
    last = {d.to_period("M"): d for d in auctions}
    newest = max(last)
    wait = [d <= last[m] if m in last else m > newest for d, m in zip(idx, mo)]   # no date announced yet: stay out
    jan = (mo.month == 1).astype(float)
    return pd.DataFrame(dict(SPY=trend * (1 - jan), MUNI=jan, EFA=mo.month.isin([11, 12, 1, 2, 3, 4]).astype(float), TLT=1 - pd.Series(wait, idx, dtype=float)), idx)


def parts(w, r, bills, times=1):
    """Monthly returns of the three parts after costs. r: daily returns of SPY, MUNI, EFA and TLT."""
    cost = pd.Series(dict(SPY=.001, MUNI=.003, EFA=.001, TLT=.0002)) * times   # per switch, as in the tests of each rule
    x = w * r[w.columns].fillna(0) - w.diff().abs().fillna(0) * cost
    day = pd.DataFrame(dict(US=x.SPY + x.MUNI + (1 - w.SPY - w.MUNI) * bills, FOREIGN=x.EFA + (1 - w.EFA) * bills, LONG=x.TLT + (1 - w.TLT) * bills))
    return (1 + day.dropna()).groupby(lambda d: d.to_period("M")).prod() - 1


def together(p, share=1 / 3, cost=.0005):
    """The parts held together, brought back to their shares each month. cost: per dollar moved."""
    share = p * 0 + share
    r = (p * share).sum(axis=1)
    drift = (share * (1 + p)).div(1 + r, axis=0).shift(1)
    return r - cost * (drift - share).abs().sum(axis=1).where(drift.notna().all(axis=1), 0)


if __name__ == "__main__":
    import yfinance as yf
    spy = yf.Ticker("SPY").history(period="3y", auto_adjust=True)["Close"]
    spy.index = spy.index.tz_localize(None).normalize()
    today = spy.index[-1]
    ahead = pd.bdate_range(today + pd.Timedelta(days=1), today + pd.Timedelta(days=60))
    ahead = ahead[~ahead.strftime("%m-%d").isin(["12-25", "01-01"])]
    days = auction_days(live=True)
    w = holdings(spy.index.append(ahead), spy, days)
    say = lambda x: ", ".join(f"{part}: {fund}" for part, fund in (("US", "city and state bond funds" if x.MUNI else "SPY" if x.SPY else "bills"), ("foreign", "EFA" if x.EFA else "bills"), ("Treasuries", "TLT" if x.TLT else "bills")))
    print("latest prices", today.date(), "| 30-year auctions", [str(d.date()) for d in days[-4:]])
    print("holds now, a third each |", say(w.loc[today]))
    for a, b in zip(w.index[:-1], w.index[1:]):
        if a >= today and (w.loc[a] != w.loc[b]).any():
            print("at the close of", a.date(), "change to |", say(w.loc[b]))
    print("Later months assume SPY stays where it is now. TLT waits in bills until the next auction date is announced.")
