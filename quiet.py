"""Runs paper.py, trades.py or trials.py for GitHub and prints only the phrases below, because this log is open to everyone.
Balances, holdings, orders and Alpaca's own error texts never get through. To see those, run the scripts on Colab or look in Alpaca.

  python quiet.py paper.py look | go
  python quiet.py trials.py look | go | fills       fills compares the fills with the official opening prices
  python quiet.py fills.py look                     did the latest orders of the account fill
  python quiet.py trades.py look | go | limits      limits fails if a rule has fallen past its limit or could not be checked, so GitHub sends an email
"""
import os
import re
import subprocess
import sys

DAY = r"\d{4}-\d\d-\d\d"
SAFE = re.compile("|".join([
    r"The secret (?:ALPACA_KEY|ALPACA_SECRET) is not set", "These keys belong to the other paper account", "This account also holds",
    "Too late for today's close", "Still waiting for the close", "there is no opening auction to send to", f"prices up to {DAY}", f"bar of {DAY}", f"orders? for the (?:open|close) of {DAY}",
    f"Prices stop at {DAY}", f"Auction dates stop at {DAY}", "Not enough price history", "bond funds can be traded, so nothing was worked out", "No price for",
    "These orders are already in", "No orders waiting", "Nothing sent yet", "Nothing sent", "Earlier orders are still being cancelled",
    "orders sent to the paper account", "NOT SENT", "PAST ITS LIMIT", "No filled orders yet",
    "This account has too little money", r"Average gap to the official open: (?:not known yet|under 0\.02%|0\.02% to 0\.05%|over 0\.05%)",
    f"Orders for {DAY}: (?:all filled|none filled|some not fully filled|all cancelled)", "No orders yet", "At least one filled less than half", r"Order status: [a-z_]+",
    "Coins are not switched on for this account", "Yesterday's coin prices are not out yet",
    r"Alpaca said \d{3}", r"\b\w+(?:Error|Timeout|Exception)\b", r"\w+\.py\", line \d+"]))


def phrases(text):
    return [m.group() for m in SAFE.finditer(text)]


if __name__ == "__main__":
    script, word = sys.argv[1:]
    if script not in ("paper.py", "trades.py", "trials.py", "fills.py") or word not in ("look", "go", "limits", "fills"):
        raise SystemExit("Use it with paper.py, trades.py, trials.py or fills.py and look, go, limits or fills")
    r = subprocess.run([sys.executable, script] + dict(look=[], go=["go"], limits=["status"], fills=["status"])[word], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found = phrases(r.stdout)
    print("\n".join(found) or "Done.")
    if "Still waiting for the close" in found and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:                         # the workflow then starts a new run, which waits on
            f.write("again=true\n")
    print("finished normally" if r.returncode == 0 else "stopped early")
    raise SystemExit(r.returncode or word == "limits" and "PAST ITS LIMIT" in found)
