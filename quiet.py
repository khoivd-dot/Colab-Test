"""Runs paper.py or trades.py for GitHub and prints only the phrases below, because this log is open to everyone.
Balances, holdings, orders and Alpaca's own error texts never get through. To see those, run the scripts on Colab or look in Alpaca.

  python quiet.py paper.py look | go
  python quiet.py trades.py look | go | limits      limits fails if a rule has fallen past its limit or could not be checked, so GitHub sends an email
"""
import re
import subprocess
import sys

DAY = r"\d{4}-\d\d-\d\d"
SAFE = re.compile("|".join([
    r"The secret (?:ALPACA_KEY|ALPACA_SECRET) is not set", "These keys belong to the other paper account", "This account also holds",
    "Too late for today's close", "there is no opening auction to send to", f"prices up to {DAY}", f"bar of {DAY}", f"orders? for the (?:open|close) of {DAY}",
    f"Prices stop at {DAY}", f"Auction dates stop at {DAY}", "Not enough price history", "bond funds can be traded, so nothing was worked out", "No price for",
    "These orders are already in", "No orders waiting", "Nothing sent yet", "Nothing sent", "Earlier orders are still being cancelled",
    "orders sent to the paper account", "NOT SENT", "PAST ITS LIMIT", "No filled orders yet",
    "Coins are not switched on for this account", "Yesterday's coin prices are not out yet",
    r"Alpaca said \d{3}", r"\b\w+(?:Error|Timeout|Exception)\b", r"\w+\.py\", line \d+"]))


def phrases(text):
    return [m.group() for m in SAFE.finditer(text)]


if __name__ == "__main__":
    script, word = sys.argv[1:]
    if script not in ("paper.py", "trades.py") or word not in ("look", "go", "limits"):
        raise SystemExit("Use it with paper.py or trades.py and look, go or limits")
    r = subprocess.run([sys.executable, script] + dict(look=[], go=["go"], limits=["status"])[word], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    found = phrases(r.stdout)
    print("\n".join(found) or "Done.")
    print("finished normally" if r.returncode == 0 else "stopped early")
    raise SystemExit(r.returncode or word == "limits" and "PAST ITS LIMIT" in found)
