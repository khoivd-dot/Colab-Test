# Paper trading

Runs two Alpaca **paper** accounts by itself. Pretend money only: the code knows no other address than Alpaca's paper one. Not investment advice.

| | Investing account | Trading account |
|---|---|---|
| Code | [`paper.py`](paper.py), rules in [`portfolio.py`](portfolio.py) | [`trades.py`](trades.py) |
| Holds | US and foreign shares, Treasuries, municipal bond funds | SPY, a petrol fund around holidays, Bitcoin and Ether |
| Orders | at the close | SPY at the open, the petrol fund at the close, coins at any time |
| Schedule | [`paper.yml`](.github/workflows/paper.yml) | [`trades.yml`](.github/workflows/trades.yml) |
| Secrets | `ALPACA_KEY`, `ALPACA_SECRET` | `TRADING_KEY`, `TRADING_SECRET` |

- **Keys** go in Settings > Secrets and variables > Actions, never in a file. Without them a run does nothing.
- **The logs are public**, so [`quiet.py`](quiet.py) prints only fixed phrases: no balances, holdings or orders. Those are in Alpaca.
- **A run stops** when prices are missing or old, or when the keys belong to the other account. It never sends the same order twice.
- **To try it without sending anything:** Actions > the workflow > Run workflow > `look`.
- **To stop it:** Actions > the workflow > ... > Disable workflow.
- GitHub pauses schedules after 60 days without a change to this repository. Enable the workflows again when it does.
