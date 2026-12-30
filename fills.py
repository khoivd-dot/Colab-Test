"""Says whether the latest orders of a paper account filled. Only reads.

  python fills.py
"""
import pandas as pd

import paper


def latest(orders, today):
    """What became of the orders for the last trading day that is over, without saying which or how many."""
    day = {o["id"]: o["client_order_id"][3:13] for o in orders if o["client_order_id"][:3] in ("P1-", "T1-", "X1-")}
    past = [d for d in day.values() if d <= today]
    if not past:
        return ["No orders yet."]
    last = [o for o in orders if day.get(o["id"]) == max(past) and o["status"] not in ("canceled", "replaced")]
    part = [float(o["filled_qty"] or 0) / float(o["qty"]) for o in last]
    out = [f"Orders for {max(past)}: " + ("all cancelled" if not last else "all filled" if min(part) == 1 else "none filled" if max(part) == 0 else "some not fully filled")]
    if part and 0 < min(part) < .5 or part and min(part) == 0 < max(part):
        out.append("At least one filled less than half")
    return out + [f"Order status: {s}" for s in sorted({o["status"] for o, x in zip(last, part) if x < 1})]


if __name__ == "__main__":
    print("\n".join(latest(paper.api("GET", "/orders", params=dict(status="all", limit=500)), str(pd.Timestamp.now("America/New_York").date()))))
