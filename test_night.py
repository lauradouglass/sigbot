"""
Offline tests of the batched-order path and election-night rules, using a
fake exchange and hand-set Kalshi prices. No network, no orders.

    python test_night.py        # prints PASS/FAIL per check, exits 1 on failure
"""
import dataclasses
import logging
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import bot as botmod  # noqa: E402
from config import Config  # noqa: E402
from reference import KalshiReference, RefPrice  # noqa: E402
from strategy import MarketPricedMarketMaker  # noqa: E402

logging.basicConfig(level=logging.INFO, format="    %(message)s")
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


class FakeClient:
    """Markets, quotes, positions; batch orders fill against a simple book."""

    def __init__(self, markets, quotes, positions, cash, depth=1_000_000, reject=()):
        self.markets, self.quotes, self.positions, self.cash = markets, quotes, positions, cash
        self.depth, self.reject = depth, set(reject)
        self.batches = []

    def iter_markets(self, **kw):
        return [{"id": i, "title": t, "status": "open", "settlementDate": None,
                 "exchanges": [{"id": ex}]} for i, (ex, t) in enumerate(self.markets.items())]

    def get_prices(self, ids, tournament_id=None):
        return {e: {"exchangeId": e, **self.quotes[e]} for e in ids if e in self.quotes}

    def portfolio_positions(self):
        return {"positions": [dict(p) for p in self.positions], "summary": {}}

    def account(self):
        return {"balance": self.cash}

    def place_batch(self, orders, tournament_id=None, expires_in=None):
        self.batches.append((orders, expires_in))
        out = []
        for i, o in enumerate(orders):
            q = self.quotes[o["exchangeId"]]
            if o["exchangeId"] in self.reject:
                out.append({"index": i, "ok": False, "status": 409,
                            "data": {"error": {"code": "MARKET_CLOSED"}}})
                continue
            # YES buy fills if price >= ask; NO buy fills if (1 - price) <= bid.
            marketable = (o["price"] >= q["bestAsk"] - 1e-9) if o["side"] == "yes" \
                else (1 - o["price"] <= q["bestBid"] + 1e-9)
            n = min(o["quantity"], self.depth) if marketable else 0
            rest = o["quantity"] - n
            fill_px = q["bestAsk"] if o["side"] == "yes" else 1 - q["bestBid"]   # at the touch, not the limit
            out.append({"index": i, "ok": True, "status": 200,
                        "data": {"orderId": 1000 + len(self.batches) * 100 + i, "quantityTraded": n,
                                 "remainingQuantity": rest, "open": rest > 0, "totalCost": n * fill_px}})
        return out


def make_bot(client, kalshi, night=False, dry=False, **cfg_over):
    cfg = Config(api_key="x", ref_dry_run=dry, **cfg_over)
    if night:
        cfg = dataclasses.replace(cfg, night_start="2020-01-01T00:00:00+00:00",
                                  night_end="2099-01-01T00:00:00+00:00")
    else:
        cfg = dataclasses.replace(cfg, night_start="2099-01-01T00:00:00+00:00",
                                  night_end="2099-01-02T00:00:00+00:00")
    ref = KalshiReference(max_spread=0.05)
    now = time.monotonic()
    for (race, party), (bid, ask, result) in kalshi.items():
        ref.prices[(race, party)] = RefPrice(f"{race}-{party}", bid, ask, now, result)
    ref.refresh = lambda *a, **k: None
    strat = MarketPricedMarketMaker(underlying_initial_state=[], option_initial_state=[],
                                    cash_balance=100_000)
    b = botmod.TradingBot(cfg, client, strat, reference=ref)
    b.STATE_FILE = botmod.Path("/nonexistent/sigbot-test-state.json")
    b._swing_races, b._swing_cooldown = set(), {}
    b.refresh_exchanges()
    b.refresh_positions()
    b.refresh_books_and_theos()
    return b


T = {"1": "Will the Democratic Party win the Ohio Governor?",
     "2": "Will the Republican Party win the Ohio Governor?",
     "3": "Will the Democratic Party win the Iowa Governor?",
     "4": "Will the Republican Party win the Iowa Governor?",
     "5": "Will the Democratic Party win the Texas Senate?",
     "6": "Will the Republican Party win the Texas Senate?"}


def quotes(**over):
    q = {"1": (0.88, 0.89), "2": (0.11, 0.12), "3": (0.40, 0.41), "4": (0.59, 0.60),
         "5": (0.30, 0.31), "6": (0.69, 0.70)}
    q.update(over)
    return {e: {"bestBid": b, "bestAsk": a} for e, (b, a) in q.items()}


print("\n== A. normal mode: favourite 6c cheap is bought in one batch with an expiry")
kal = {("ohio governor", "democratic"): (0.95, 0.96, None), ("ohio governor", "republican"): (0.04, 0.05, None)}
c = FakeClient(T, quotes(), [], 50_000, depth=3000)
b = make_bot(c, kal)
b.execute_reference_trades()
check("one batch sent", len(c.batches) == 1)
o = c.batches[0][0][0] if c.batches else {}
# Dem YES at p and Rep NO at p are the same bet (Dem wins).
check("backs the Ohio Dem at 0.915 (Dem YES or Rep NO)",
      (o.get("exchangeId"), o.get("side")) in (("1", "yes"), ("2", "no")) and abs(o.get("price", 0) - 0.915) < 1e-9)
check("order expires (10s)", c.batches and c.batches[0][1] == 10.0)
check("sized to the 8% race cap, not to depth", o and abs(o["quantity"] * o["price"] - 0.08 * 50_000) < o["price"] + 1)
check("remainder tracked as pending, exchange blocked", b._blocked(o.get("exchangeId", "?")))
c.batches.clear()
b.execute_reference_trades()
check("no second order on the same race while one is live", not any(x["exchangeId"] in ("1", "2") for bt in c.batches for x in bt[0]))

print("\n== B. normal mode ignores a 'decided' race beyond normal rules (no night)")
kal = {("iowa governor", "republican"): (1.0, 1.0, "yes"), ("iowa governor", "democratic"): (0.0, 0.0, "no")}
c = FakeClient(T, quotes(), [], 50_000)
b = make_bot(c, kal)
b.execute_reference_trades()
sent = [x for bt in c.batches for x in bt[0]]
check("normal mode: buys at fair - 4c (0.96) with 8% cap",
      sent and abs(sent[0]["price"] - 0.96) < 1e-9 and sent[0]["quantity"] * sent[0]["price"] <= 0.08 * 50_000 + 1)

print("\n== C. night: race decided on Kalshi, SIG lagging -> buy the winner at 0.98 with the 15% cap")
c = FakeClient(T, quotes(), [], 50_000)
b = make_bot(c, kal, night=True)
check("night detected", b._night())
b.execute_reference_trades()
sent = [x for bt in c.batches for x in bt[0]]
iowa = [x for x in sent if x["exchangeId"] in ("3", "4")]
check("orders only in the decided race (Ohio has no Kalshi price here)", sent and len(iowa) == len(sent))
check("backs the Iowa Rep winner at 0.98 (Rep YES or Dem NO)",
      any((x["exchangeId"], x["side"]) in (("4", "yes"), ("3", "no")) and abs(x["price"] - 0.98) < 1e-9 for x in iowa))
spent = sum(x["quantity"] * x["price"] for x in iowa)
check("total in the race within 15%% of bankroll (%.0f)" % spent, spent <= 0.15 * 50_000 + 1)

print("\n== D. night: one Kalshi market glitches (D at 0.01, R still 0.40) -> do not act")
kal_g = {("texas senate", "democratic"): (0.005, 0.015, None), ("texas senate", "republican"): (0.39, 0.41, None)}
pos = [{"exchangeId": "5", "quantity": 5000, "costBasis": 1550, "marketValue": 1500, "lots": []}]
c = FakeClient(T, quotes(), pos, 10_000)
b = make_bot(c, kal_g, night=True)
b.manage_exits()
check("held Dem position not dumped on an unconfirmed glitch", not c.batches)
b.execute_reference_trades()
check("no 'decided' buy of the other side either",
      not any(x["exchangeId"] in ("5", "6") and x["price"] >= 0.97 for bt in c.batches for x in bt[0]))

print("\n== E. night: Kalshi confirms our side lost (both markets agree) -> sell into SIG's bids")
kal_l = {("texas senate", "democratic"): (0.005, 0.015, None), ("texas senate", "republican"): (0.985, 0.995, None)}
c = FakeClient(T, quotes(), pos, 10_000)
b = make_bot(c, kal_l, night=True)
b.manage_exits()
ex = [x for bt in c.batches for x in bt[0] if x["exchangeId"] == "5"]
check("closes the whole 5000 Dem long by buying NO", ex and ex[0]["side"] == "no" and ex[0]["quantity"] == 5000)
check("accepts any bid (NO price 0.995 = sell YES down to 0.005)", ex and abs(ex[0]["price"] - 0.995) < 1e-9)

print("\n== F. night: decided winner we hold, SIG bid 0.99 -> hold to settlement")
kal_w = {("ohio governor", "democratic"): (1.0, 1.0, "yes"), ("ohio governor", "republican"): (0.0, 0.0, "no")}
pos = [{"exchangeId": "1", "quantity": 4000, "costBasis": 3500, "marketValue": 3960, "lots": []}]
c = FakeClient(T, quotes(**{"1": (0.99, 0.995), "2": (0.005, 0.01)}), pos, 0)
b = make_bot(c, kal_w, night=True)
b.manage_exits()
check("no exit order", not c.batches)

print("\n== G. night: same winner, but another decided race is 25c cheap and we have no cash -> rotate")
kal_r = dict(kal_w)
kal_r.update({("iowa governor", "republican"): (1.0, 1.0, "yes"), ("iowa governor", "democratic"): (0.0, 0.0, "no")})
c = FakeClient(T, quotes(**{"1": (0.99, 0.995), "2": (0.005, 0.01), "4": (0.74, 0.75), "3": (0.25, 0.26)}), pos, 0)
b = make_bot(c, kal_r, night=True)
b.manage_exits()
ex = [x for bt in c.batches for x in bt[0] if x["exchangeId"] == "1"]
check("sells the Ohio winner at the bid (NO at 0.01) to free cash", ex and ex[0]["side"] == "no" and abs(ex[0]["price"] - 0.01) < 1e-9)

print("\n== H. a rejected order backs that market off")
c = FakeClient(T, quotes(), [], 50_000, reject={"1", "2"})
b = make_bot(c, {("ohio governor", "democratic"): (0.95, 0.96, None), ("ohio governor", "republican"): (0.04, 0.05, None)})
b.execute_reference_trades()
sent = [x["exchangeId"] for bt in c.batches for x in bt[0]]
check("rejected exchange backed off", sent and b._blocked(sent[0]) and sent[0] in b._backoff)
c.batches.clear(); b._pending.clear(); b.execute_reference_trades()
check("and not retried next cycle", not any(x["exchangeId"] == sent[0] for bt in c.batches for x in bt[0]))

print("\n== I. dry run sends nothing")
c = FakeClient(T, quotes(), [], 50_000)
b = make_bot(c, {("ohio governor", "democratic"): (0.95, 0.96, None), ("ohio governor", "republican"): (0.04, 0.05, None)}, dry=True)
b.execute_reference_trades()
check("no batches in dry run", not c.batches)

print("\n== J. rotation sells only what better races can absorb")
kal_j = {("ohio governor", "democratic"): (0.95, 0.96, None), ("ohio governor", "republican"): (0.04, 0.05, None),
         ("texas senate", "republican"): (0.97, 0.98, None), ("texas senate", "democratic"): (0.02, 0.03, None),
         ("iowa governor", "republican"): (0.99, 0.995, None), ("iowa governor", "democratic"): (0.005, 0.01, None)}
# Held: Ohio Dem (remaining ~6c) and Texas Rep (remaining ~5c); Iowa Rep is 39c cheap with room 8%.
pos = [{"exchangeId": "1", "quantity": 9000, "costBasis": 8000, "marketValue": 8000, "lots": []},
       {"exchangeId": "6", "quantity": 9000, "costBasis": 8100, "marketValue": 8200, "lots": []}]
c = FakeClient(T, quotes(**{"1": (0.895, 0.90), "6": (0.92, 0.925), "4": (0.59, 0.60), "3": (0.40, 0.41)}), pos, 500)
b = make_bot(c, kal_j)
bank = 500 + 16200
b.manage_exits()
ex = [x for bt in c.batches for x in bt[0]]
freed = sum(x["quantity"] * (0.92 if x["exchangeId"] == "6" else 0.895) for x in ex)
room = 0.08 * bank
print("    sold %s, freed %.0f vs Iowa room %.0f - cash 500" % ([(x["exchangeId"], x["quantity"]) for x in ex], freed, room))
check("sells the worst position first (Texas, 5c left)", ex and ex[0]["exchangeId"] == "6")
check("frees about the room needed, not everything", ex and abs(freed - (room - 500)) < 0.92 * 2 and len(ex) == 1)

print("\n== K. cost tracked at the fill price, not the limit")
kal = {("iowa governor", "republican"): (1.0, 1.0, "yes"), ("iowa governor", "democratic"): (0.0, 0.0, "no")}
c = FakeClient(T, quotes(), [], 50_000)
b = make_bot(c, kal, night=True)
b.execute_reference_trades()
o = [x for bt in c.batches for x in bt[0]][0]
fill_px = 0.60 if o["side"] == "yes" else 1 - 0.40
check("cost_by_race = qty x fill (%.0f), not qty x 0.98 (%.0f)" % (o["quantity"] * fill_px, o["quantity"] * 0.98),
      abs(b.cost_by_race["iowa governor"] - o["quantity"] * fill_px) < 1)

print("\n%d failures" % len(FAILS), FAILS)
sys.exit(1 if FAILS else 0)
