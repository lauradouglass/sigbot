"""
Trading bot with directional overlay.

Cycle:
  1. Refresh exchanges and books (as before, but with rate limiting).
  2. Compute market prices per tracked race.
  3. Trade SIG prices toward the Kalshi reference price.
  4. Run the arb scanner (maker mode).
  5. Quote passively on non-arb exchanges (off by default).
  6. Reconcile fills, positions, leaderboard.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

from adapter import ApiError, SuperMarketClient
from config import Config
from execution import execute_directional_signal, tick_round
from reference import KalshiReference, series_for_race
from research import ClaudeResearchAgent, TRACKED_RACES
from signals import Direction, DirectionalSignal
from strategy import BinaryOption, MarketPricedMarketMaker, OptionLeg

log = logging.getLogger("sigbot")

TITLE_RE = re.compile(r"Will the (Republican|Democratic) Party win the (.+?)\?", re.I)
INDEPENDENT_RE = re.compile(r"Will the Independent Party win the (.+?)\?", re.I)


# ---------------------------------------------------------------- data types

@dataclass
class LiveExchange:
    exchange_id: str
    market_id: str
    title: str
    party: str | None
    pair_key: str | None
    settlement: datetime | None
    binary_option: BinaryOption


# ---------------------------------------------------------------- helpers

def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


def _days_until(dt: datetime | None) -> int:
    if dt is None:
        return 30
    return max(1, int(math.ceil((dt - datetime.now(timezone.utc)).total_seconds() / 86400.0)))


def _stable_oid(exchange_id: str) -> int:
    h = 1469598103934665603
    for ch in exchange_id.encode():
        h ^= ch
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return (h % 10**9) + 1


def parse_title(title: str) -> tuple[str | None, str | None]:
    m = TITLE_RE.search(title or "")
    if not m:
        return None, None
    return m.group(1).lower(), m.group(2).lower().strip()


# ---------------------------------------------------------------- bot

class TradingBot:
    def __init__(self, cfg: Config, client: SuperMarketClient,
                 strategy: MarketPricedMarketMaker,
                 research: ClaudeResearchAgent | None = None,
                 reference: KalshiReference | None = None):
        self.cfg = cfg
        self.client = client
        self.strategy = strategy
        self.research = research
        self.reference = reference

        self.exchanges: list[LiveExchange] = []
        self.books: dict[str, dict] = {}
        self.pairs: dict[str, dict[str, LiveExchange]] = {}
        self._last_reconcile = 0.0
        self._last_leaderboard = 0.0
        self._seen_fill_ids: set[str] = set()
        self._arb_executed: set[str] = set()
        self._directional_executed: set[str] = set()
        self.my_rank: int | None = None
        self.my_rank_total: int | None = None

        # ---- NEW: global exposure cap ----
        # Never deploy more than 50% of bankroll. This prevents the
        # overnight disaster from happening again.
        self.deployed = 0.0
        self.MAX_DEPLOYED_FRAC = 0.30
        self.MAX_DIRECTIONAL_FRAC = 0.25   # of bankroll
        self.directional_deployed = 0.0

        # Platform positions are the source of truth for what we hold.
        self.pos_qty: dict[str, int] = {}            # exchange_id -> signed YES qty
        self.cost_by_race: dict[str, float] = {}     # pair_key -> cost basis held
        self.pos_opened: dict[str, datetime] = {}    # exchange_id -> earliest lot time
        self.pos_cost: dict[str, float] = {}         # exchange_id -> cost basis held
        self._swing_cooldown: dict[str, datetime] = {}   # pair_key -> last time-stop
        self._swing_races: set[str] = set()              # races currently held in the swing book
        self._load_state()
        self._last_order_sweep = 0.0
        self._last_exchange_refresh = 0.0
        # Orders still live until they expire: exchange_id -> (expires (monotonic),
        # order_id, remaining cost, race for entries). Rejections back off.
        self._pending: dict[str, tuple[float, str, float, str | None]] = {}
        self._backoff: dict[str, float] = {}
        self._night_start = _parse_iso(cfg.night_start)
        self._night_end = _parse_iso(cfg.night_end)
        self._night_on = False
        self._usage_since = time.monotonic()
        self._cycles = 0
        self._cycle_time = 0.0
        self.three_way: set[str] = set()     # races with an Independent market on SIG
        # Resting reference bids: exchange_id -> (order_id, side, price, qty, race)
        self.resting: dict[str, tuple[str, str, float, int, str]] = {}

    # ------------------------------------------------------------ state
    STATE_FILE = Path(__file__).resolve().parent / "swing_state.json"

    def _load_state(self) -> None:
        """Trial state that must survive a restart: cooldowns and which races are in the swing book."""
        self._swing_cooldown = {}
        self._swing_races = set()
        try:
            raw = json.loads(self.STATE_FILE.read_text())
        except (OSError, ValueError):
            return
        for race, ts in (raw.get("cooldowns") or {}).items():
            t = _parse_iso(ts)
            if t:
                self._swing_cooldown[race] = t
        self._swing_races = set(raw.get("races") or [])

    def _save_state(self) -> None:
        if self.cfg.ref_dry_run:
            return
        try:
            self.STATE_FILE.write_text(json.dumps({
                "cooldowns": {r: t.isoformat() for r, t in self._swing_cooldown.items()},
                "races": sorted(self._swing_races),
            }))
        except OSError as e:
            log.warning("could not save swing state: %s", e)

    # ------------------------------------------------------------ setup
    def refresh_exchanges(self) -> None:
        markets = self.client.iter_markets(
            tournament_id=self.cfg.tournament_id, page_size=100
        )
        self.exchanges = []
        self.pairs = defaultdict(dict)
        self.three_way = set()

        for m in markets:
            if m.get("status") != "open":
                continue
            title = m.get("title") or ""
            ind = INDEPENDENT_RE.search(title)
            if ind:
                self.three_way.add(ind.group(1).lower().strip())
            party, race = parse_title(title)
            settlement = _parse_iso(m.get("settlementDate"))
            for ex in m.get("exchanges", []):
                ex_id = str(ex.get("id"))
                oid = _stable_oid(ex_id)
                bo = BinaryOption(
                    legs=(OptionLeg(underlying_id=oid, weight=1.0),),
                    option_id=oid,
                    steps_until_expiry=_days_until(settlement),
                    strike=0.5,
                )
                le = LiveExchange(
                    exchange_id=ex_id,
                    market_id=str(m.get("id")),
                    title=title,
                    party=party,
                    pair_key=race,
                    settlement=settlement,
                    binary_option=bo,
                )
                self.exchanges.append(le)
                if party and race:
                    self.pairs[race][party] = le

        log.info("loaded %d exchanges across %d markets; %d paired races",
                 len(self.exchanges), len({e.market_id for e in self.exchanges}),
                 sum(1 for v in self.pairs.values()
                     if "republican" in v and "democratic" in v))

    # ------------------------------------------------------------ pricing
    def refresh_books_and_theos(self) -> None:
        self.books.clear()
        self.strategy.clear_theo()
        # Only fetch books for exchanges we actually care about:
        # - paired races (for arb)
        # - tracked races (for directional)
        tracked_exchanges = set()
        for race, by_party in self.pairs.items():
            if race in TRACKED_RACES:
                for le in by_party.values():
                    tracked_exchanges.add(le.exchange_id)
                    tracked_exchanges.add(le.exchange_id)

        ref_exchanges = {
            le.exchange_id for le in self.exchanges
            if self.reference and le.party and le.pair_key
            and self.reference.get(le.pair_key, le.party)
        }
        held = {ex_id for ex_id, q in self.pos_qty.items() if q}
        need_all = (self.cfg.enable_passive_quotes or self.cfg.enable_buy_yes_arb
                    or self.cfg.enable_sell_yes_arb)

        if not need_all:
            # One bulk call gives best bid/ask everywhere; full depth is
            # fetched later only for exchanges we are about to trade.
            wanted = sorted(ref_exchanges | held)
            try:
                quotes = self.client.get_prices(wanted, tournament_id=self.cfg.tournament_id)
            except ApiError as e:
                log.warning("bulk prices failed: %s", e)
                return
            for ex_id, q in quotes.items():
                self.books[ex_id] = {"bestBid": q.get("bestBid"), "bestAsk": q.get("bestAsk"),
                                     "bids": [], "asks": [], "shallow": True}
            return

        for le in sorted(self.exchanges, key=lambda x: x.exchange_id not in ref_exchanges):
            if (le.exchange_id not in ref_exchanges and le.exchange_id not in held
                    and not need_all):
                continue
            if le.exchange_id not in tracked_exchanges and len(self.books) > 250:
                continue
            try:
                book = self.client.get_orderbook(
                    le.exchange_id, depth=20, tournament_id=self.cfg.tournament_id
                )
            except ApiError as e:
                log.debug("orderbook %s failed: %s", le.exchange_id, e)
                continue
            self.books[le.exchange_id] = book
            bb, ba = book.get("bestBid"), book.get("bestAsk")
            if bb and ba and 0 < bb < ba < 1:
                self.strategy.set_theo(le.binary_option.option_id, 0.5 * (bb + ba))

    # ---------------------------------------------------------- directional
    def market_prices_by_race(self) -> dict[str, float]:
        """Return {race_key: current DEM YES price} for tracked races."""
        out = {}
        for race, by_party in self.pairs.items():
            if race not in TRACKED_RACES:
                continue
            dem = by_party.get("democratic")
            if not dem:
                continue
            book = self.books.get(dem.exchange_id)
            if not book:
                continue
            bb, ba = book.get("bestBid"), book.get("bestAsk")
            if bb and ba and 0 < bb < ba < 1:
                out[race] = 0.5 * (bb + ba)
        return out

    def execute_directional_signals(self) -> None:
        """Execute fresh directional signals from the research agent."""
        if not self.research:
            return

        # Check global directional budget
        bankroll = self.strategy.cash_mirror + self.deployed
        directional_cap = self.MAX_DIRECTIONAL_FRAC * bankroll
        if self.directional_deployed >= directional_cap:
            log.debug("directional budget exhausted (%.0f/%.0f)",
                      self.directional_deployed, directional_cap)
            return

        for sig in self.research.all_signals():
            if sig.race_key in self._directional_executed:
                continue

            # Find the DEM exchange for this race
            by_party = self.pairs.get(sig.race_key, {})
            dem_le = by_party.get("democratic")
            if not dem_le:
                continue

            # Skip if we already have a position on this race
            existing = self.strategy.position.option_quantity_by_option_id.get(
                dem_le.binary_option.option_id, 0
            )
            if existing != 0:
                log.debug("already positioned on %s, skipping", sig.race_key)
                self._directional_executed.add(sig.race_key)
                continue

            # Size each trade to its fair share of the remaining directional
            # budget, then convert to contract count using the live book price.
            remaining = directional_cap - self.directional_deployed
            pending = [s for s in self.research.all_signals()
                       if s.race_key not in self._directional_executed]
            pending = max(1, len(pending))
            target_cost = remaining / pending

            dem_book = self.books.get(dem_le.exchange_id) or {}
            if sig.direction == Direction.DEM:
                est_price = float(dem_book.get("bestAsk") or 0.5)
            else:
                est_price = 1.0 - float(dem_book.get("bestBid") or 0.5)
            est_price = max(0.05, min(est_price, 0.95))

            max_contracts = min(50000, int(target_cost / est_price))
            max_contracts = max(20, max_contracts)

            result = execute_directional_signal(
                client=self.client,
                signal=sig,
                exchange_id=dem_le.exchange_id,
                tournament_id=self.cfg.tournament_id,
                max_contracts=max_contracts,
            )
            if result and result.filled > 0:
                cost = result.filled * result.price
                self.directional_deployed += cost
                self.deployed += cost
                self._directional_executed.add(sig.race_key)
                log.info("DIRECTIONAL EXECUTED %s: filled %d @ %.3f cost=%.0f",
                         sig.race_key, result.filled, result.price, cost)

    # ------------------------------------------------------------ modes
    def _night(self) -> bool:
        """Election-night window (see config): faster loop, decided races traded hard."""
        if not self._night_start or not self._night_end:
            return False
        return self._night_start <= datetime.now(timezone.utc) < self._night_end

    def _blocked(self, exchange_id: str) -> bool:
        """An order of ours is still live there, or it recently rejected one."""
        now = time.monotonic()
        p = self._pending.get(exchange_id)
        if p and p[0] > now:
            return True
        b = self._backoff.get(exchange_id)
        return bool(b and b > now)

    def _pending_cost(self) -> dict[str, float]:
        """Cost of unexpired order remainders that could still fill, by race."""
        now = time.monotonic()
        out: dict[str, float] = defaultdict(float)
        for exchange_id, (expires, _, cost, race) in list(self._pending.items()):
            if expires <= now:
                del self._pending[exchange_id]
            elif race:
                out[race] += cost
        return out

    # ------------------------------------------------------------ helpers
    def _tradable(self, le: LiveExchange) -> bool:
        return bool(le.party and le.pair_key
                    and le.pair_key not in self.cfg.ref_exclude_races)

    def _is_swing(self, race: str | None) -> bool:
        """
        Close race (either party's Kalshi price inside the contested band).
        These are traded on a tighter threshold and a short hold, from their
        own budget; everything else is a core hold-to-settlement position.
        """
        if not race or not self.reference:
            return False
        # A held position keeps the book it was opened in. Otherwise a race
        # drifting across the band edge would flip books, and a long-held
        # core position that turned "swing" would be time-stopped at once.
        if race in self._swing_races:
            return True
        if self.cost_by_race.get(race, 0.0) > 0:
            return False
        for party in ("republican", "democratic"):
            p = self.reference.get(race, party)
            if p and self.cfg.ref_swing_lo <= p.mid <= self.cfg.ref_swing_hi:
                return True
        return False

    def _consistent(self, race: str, party: str) -> bool:
        """
        Do both parties' Kalshi markets tell the same story? Guards the big
        decisions (buying a decided race hard, dumping a position Kalshi now
        says loses) against a glitch in one market.
        """
        p = self.reference.get(race, party)
        if p is None:
            return False
        if p.decided:
            return True
        other = self.reference.get(race, "republican" if party == "democratic" else "democratic")
        if other is None:
            return False
        if other.decided:
            return (other.result == "yes") == (p.mid < 0.5)
        total = p.mid + other.mid
        if race in self.three_way:          # an independent can take the rest
            return total <= 1.10
        return 0.90 <= total <= 1.10

    def _budgets(self) -> tuple[float, float, float]:
        """(bankroll, core cost, swing cost)."""
        bankroll = self.strategy.cash_mirror + self.deployed
        swing = sum(c for r, c in self.cost_by_race.items() if self._is_swing(r))
        return bankroll, sum(self.cost_by_race.values()) - swing, swing

    def _race_cap(self, sure: bool, bankroll: float) -> float:
        frac = self.cfg.night_sure_race_frac if sure else self.cfg.ref_max_per_race_frac
        return frac * bankroll

    def _core_cap(self, bankroll: float) -> float:
        frac = self.cfg.night_total_frac if self._night() else self.cfg.ref_max_total_frac
        return frac * bankroll

    def _entry_edges(self) -> list[tuple]:
        """
        (edge, exchange, side, fair, swing, min_edge, sure) wherever SIG is far
        enough from fair. `sure`: election night, Kalshi gives this side
        night_sure or better and both markets agree.
        """
        night = self._night()
        out = []
        for le in self.exchanges:
            if not self._tradable(le) or self._blocked(le.exchange_id):
                continue
            fair = self.reference.fair(le.pair_key, le.party)
            book = self.books.get(le.exchange_id)
            if fair is None or not book:
                continue
            swing = self._is_swing(le.pair_key)
            bb, ba = book.get("bestBid"), book.get("bestAsk")
            for side, edge in (("yes", fair - ba if ba else None), ("no", bb - fair if bb else None)):
                if edge is None:
                    continue
                win_p = fair if side == "yes" else 1.0 - fair
                sure = (night and not swing and win_p >= self.cfg.night_sure
                        and self._consistent(le.pair_key, le.party))
                min_edge = (self.cfg.night_sure_min_edge if sure
                            else self.cfg.ref_swing_min_edge if swing else self.cfg.ref_min_edge)
                if edge >= min_edge - 1e-9:
                    out.append((edge, le, side, fair, swing, min_edge, sure))
                    break
        out.sort(key=lambda c: -c[0])
        return out

    def _best_open_edge(self, sure_only: bool = False) -> float:
        """Largest core entry edge in a race that still has real room under its cap."""
        bankroll = self.strategy.cash_mirror + self.deployed
        for edge, le, _, _, swing, _, sure in self._entry_edges():
            if swing or (sure_only and not sure):
                continue
            if self.cost_by_race.get(le.pair_key, 0.0) < 0.5 * self._race_cap(sure, bankroll):
                return edge
        return 0.0

    # ------------------------------------------------------------ orders
    def _submit(self, intents: list[dict]) -> list[tuple[int, float]]:
        """
        Send orders in batches of up to 50, each expiring after a few seconds
        so an unfilled remainder cancels itself. Each intent has le, side,
        qty, price, tag, race (entries) and msg. Returns (contracts filled,
        cost paid) per intent; cost is what the exchange reports, which can
        be well under qty x limit when the book was cheaper than the limit.
        """
        for it in intents:
            log.info("%s%s", it["msg"], " [dry run]" if self.cfg.ref_dry_run else "")
        if not intents or self.cfg.ref_dry_run:
            return [(it["qty"], it["qty"] * it["price"]) for it in intents]
        expiry = (self.cfg.night_order_expiry_seconds if self._night()
                  else self.cfg.order_expiry_seconds)
        filled: list[tuple[int, float]] = [(0, 0.0)] * len(intents)
        for start in range(0, len(intents), 50):
            chunk = intents[start:start + 50]
            orders = [{"exchangeId": it["le"].exchange_id, "side": it["side"], "action": "buy",
                       "quantity": int(it["qty"]), "price": it["price"]} for it in chunk]
            try:
                results = self.client.place_batch(
                    orders, tournament_id=self.cfg.tournament_id, expires_in=expiry)
            except (ApiError, requests.RequestException) as e:
                log.warning("batch of %d orders failed: %s", len(chunk), e)
                continue
            now = time.monotonic()
            for res in results:
                i = start + int(res.get("index", 0))
                if not 0 <= i < len(intents):
                    continue
                it, data = intents[i], res.get("data") or {}
                exchange_id = it["le"].exchange_id
                if not res.get("ok"):
                    err = data.get("error") if isinstance(data, dict) else data
                    log.warning("%s order %s rejected (%s): %s", it["tag"], exchange_id,
                                res.get("status"), err)
                    self._backoff[exchange_id] = now + self.cfg.order_backoff_seconds
                    continue
                n = int(data.get("quantityTraded") or 0)
                try:
                    cost = float(data["totalCost"]) if data.get("totalCost") is not None else n * it["price"]
                except (TypeError, ValueError):
                    cost = n * it["price"]
                filled[i] = (n, cost)
                rest = int(data.get("remainingQuantity") or 0) if data.get("open") else 0
                if rest > 0:
                    # Live until it expires: don't send another order there,
                    # and count it against room in case it fills.
                    self._pending[exchange_id] = (
                        now + expiry + 1.0,
                        str(data.get("orderId") or ""), rest * it["price"], it.get("race"))
                log.info("%s filled %d/%d %s cost=%.0f", it["tag"], n, it["qty"], exchange_id, cost)
        return filled

    def _close_intent(self, le: LiveExchange, qty: int, size: int, yes_limit: float,
                      fair: float, why: str, bb: float, ba: float) -> dict:
        """
        Close up to `size` contracts of a position of signed quantity `qty`, no
        worse than `yes_limit`. A long is closed by buying NO, a short by
        buying YES; the platform nets them.
        """
        if qty > 0:
            side, price = "no", tick_round(1.0 - yes_limit)
        else:
            side, price = "yes", tick_round(yes_limit)
        size = min(size, abs(qty))
        return {"le": le, "side": side, "qty": size, "price": price, "tag": "EXIT",
                "race": None, "pos_qty": qty,
                "msg": "EXIT[%s] %s: close %d of %+d via buy %s @ %.3f (fair=%.3f bid=%.3f ask=%.3f)"
                       % (why, le.title[:48], size, qty, side, price, fair, bb, ba)}

    def _apply_exits(self, intents: list[dict]) -> int:
        """Send close orders and release the closed share of each position's cost."""
        intents = [it for it in intents if it["qty"] >= 1]
        filled = self._submit(intents)
        n_exits = 0
        for it, (n, _) in zip(intents, filled):
            if not n or self.cfg.ref_dry_run:
                continue
            n_exits += 1
            ex_id, qty = it["le"].exchange_id, it["pos_qty"]
            self.pos_qty[ex_id] = qty + (n if it["side"] == "yes" else -n)
            # Release the closed share of the cost now, so later passes in
            # this cycle don't count positions that were just sold.
            released = self.pos_cost.get(ex_id, 0.0) * n / abs(qty)
            self.pos_cost[ex_id] = self.pos_cost.get(ex_id, 0.0) - released
            race = it["le"].pair_key
            if race in self.cost_by_race:
                self.cost_by_race[race] = max(0.0, self.cost_by_race[race] - released)
        return n_exits

    # ---------------------------------------------------------- exits
    def manage_exits(self) -> int:
        """
        Close positions that no longer earn their keep, to recycle the cash:
          - core: SIG has converged to (or passed) the Kalshi mid; or another
            race offers much more edge (rotation, sized to what those races
            can actually absorb beyond the cash on hand); or the core book is
            over its cap (trim, lowest edge first)
          - swing: the gap has closed, or the position has been held too long
          - unreferenced: leftover inventory, closed when the spread is tight
        On election night a decided winner is held to settlement unless the
        cash is worth more in another decided race, and a position Kalshi
        says has lost is sold into every bid above its value.
        """
        if not self.reference or not self.cfg.enable_reference:
            return 0
        night = self._night()
        now = datetime.now(timezone.utc)
        intents = []
        rotatable = []      # (remaining edge, le, qty, touch, fair, bb, ba)
        core_held = []      # (remaining edge, le, qty, touch, fair) for trims
        for le in self.exchanges:
            qty = self.pos_qty.get(le.exchange_id, 0)
            book = self.books.get(le.exchange_id)
            if not qty or not book or self._blocked(le.exchange_id):
                continue
            if le.pair_key in self.cfg.ref_exclude_races:
                continue
            bb, ba = book.get("bestBid"), book.get("bestAsk")
            if not bb or not ba:
                continue
            touch = bb if qty > 0 else ba
            why = "converged"
            referenced = bool(le.party and le.pair_key
                              and series_for_race(le.pair_key))
            if referenced:
                fair = self.reference.fair(le.pair_key, le.party)
                if fair is None:      # Kalshi too wide, stale or missing: hold
                    continue
                win_p = fair if qty > 0 else 1.0 - fair
                consistent = self._consistent(le.pair_key, le.party)
                if win_p < 0.5 and not consistent:
                    continue          # one market says we lose: wait for the other to agree
                swing = self._is_swing(le.pair_key)
                exit_edge = self.cfg.ref_swing_exit_edge if swing else self.cfg.ref_exit_edge
                # Worst YES price at which closing still beats holding.
                if qty > 0:
                    yes_limit = math.ceil((fair - exit_edge) / 0.005 - 1e-9) * 0.005
                    remaining = fair - bb
                else:
                    yes_limit = math.floor((fair + exit_edge) / 0.005 + 1e-9) * 0.005
                    remaining = ba - fair
                if win_p < 0.5:
                    # Kalshi now has our side as the underdog (both markets
                    # agree): sell into every bid above what it is worth.
                    why = "lost" if win_p < 0.05 else "converged"
                elif swing:
                    opened = self.pos_opened.get(le.exchange_id)
                    age_h = (now - opened).total_seconds() / 3600.0 if opened else 0.0
                    if remaining > exit_edge and age_h >= self.cfg.ref_swing_max_hold_hours:
                        why, yes_limit = "time", touch
                        self._swing_cooldown[le.pair_key] = now
                        self._save_state()
                else:
                    if remaining > exit_edge or night:
                        rotatable.append((remaining, le, qty, touch, fair, bb, ba))
                    if night and win_p >= self.cfg.night_sure and consistent:
                        continue      # decided winner: hold to settlement unless rotated
                    core_held.append((remaining, le, qty, touch, fair))
                # Nothing to do unless the touch is already at the limit.
                if (qty > 0 and bb < yes_limit - 1e-9) or (qty < 0 and ba > yes_limit + 1e-9):
                    continue
            else:
                if not self.cfg.unwind_unreferenced or ba - bb > 0.01 + 1e-9:
                    continue
                fair, yes_limit, why = 0.5 * (bb + ba), touch, "leftover"
            intents.append(self._close_intent(le, qty, abs(qty), yes_limit, fair, why, bb, ba))
        closing = {it["le"].exchange_id for it in intents}
        intents += self._rotations([r for r in rotatable if r[1].exchange_id not in closing],
                                   intents, night)
        n_exits = self._apply_exits(intents)

        # Trim: if the core book is over its cap, sell the lowest-edge
        # positions at the touch until it fits.
        bankroll, core_cost, _ = self._budgets()
        excess = core_cost - self._core_cap(bankroll)
        if excess > 0.02 * bankroll:
            trims = []
            for remaining, le, qty, touch, fair in sorted(core_held, key=lambda c: c[0]):
                if excess < self.cfg.ref_min_order_cost:
                    break
                if self._blocked(le.exchange_id):
                    continue
                unit = touch if qty > 0 else 1.0 - touch      # cash tied up per contract
                size = min(abs(qty), int(excess / max(unit, 0.005)))
                book = self.books.get(le.exchange_id) or {}
                trims.append(self._close_intent(le, qty, size, touch, fair, "trim",
                                                book.get("bestBid") or 0.0, book.get("bestAsk") or 0.0))
                excess -= size * unit
            n_exits += self._apply_exits(trims)
        return n_exits

    def _rotations(self, rotatable: list[tuple], closing: list[dict], night: bool) -> list[dict]:
        """
        Sell positions whose remaining edge is well below what other races
        offer, but only as much as those races can absorb beyond the cash we
        already have (or are freeing this cycle). Worst positions go first.
        """
        if not rotatable:
            return []
        bankroll = self.strategy.cash_mirror + self.deployed
        pending = self._pending_cost()
        alts: dict[str, tuple[float, float]] = {}     # race -> (best edge, room left)
        for edge, le, _, _, swing, _, sure in self._entry_edges():
            if swing or (night and not sure):
                continue
            room = (self._race_cap(sure, bankroll) - self.cost_by_race.get(le.pair_key, 0.0)
                    - pending.get(le.pair_key, 0.0))
            if room >= self.cfg.ref_min_order_cost and (
                    le.pair_key not in alts or edge > alts[le.pair_key][0]):
                alts[le.pair_key] = (edge, room)
        cash = max(0.0, self.strategy.cash_mirror - sum(pending.values()))
        for it in closing:      # proceeds from exits already decided this cycle
            book = self.books.get(it["le"].exchange_id) or {}
            bb, ba = book.get("bestBid") or 0.0, book.get("bestAsk") or 1.0
            cash += it["qty"] * (bb if it["pos_qty"] > 0 else 1.0 - ba)
        out = []
        for remaining, le, qty, touch, fair, bb, ba in sorted(rotatable, key=lambda r: r[0]):
            need = sum(room for race, (edge, room) in alts.items()
                       if race != le.pair_key and edge >= remaining + self.cfg.ref_rotation_margin)
            need -= cash
            if need < self.cfg.ref_min_order_cost:
                continue
            unit = touch if qty > 0 else 1.0 - touch       # cash freed per contract
            size = min(abs(qty), int(math.ceil(need / max(unit, 0.005))))
            if size * unit < self.cfg.ref_min_order_cost:
                continue
            out.append(self._close_intent(le, qty, size, touch, fair, "rotate", bb, ba))
            cash += size * unit
        return out

    # ---------------------------------------------------------- reference
    def execute_reference_trades(self) -> None:
        """Buy YES where SIG is below the Kalshi mid, buy NO where it is above."""
        if not self.reference or not self.cfg.enable_reference:
            return
        night = self._night()
        bankroll, core_cost, swing_cost = self._budgets()
        # Remainders of recent orders may still fill: count them as spent.
        pending = self._pending_cost()
        for race, cost in pending.items():
            if self._is_swing(race):
                swing_cost += cost
            else:
                core_cost += cost
        cash = self.strategy.cash_mirror - sum(pending.values())
        now = datetime.now(timezone.utc)

        floor_edge = self._best_open_edge(sure_only=night) - self.cfg.ref_rotation_margin + 0.01
        intents = []
        for edge, le, side, fair, swing, min_edge, sure in self._entry_edges():
            held = (self.cost_by_race.get(le.pair_key, 0.0) + pending.get(le.pair_key, 0.0)
                    + sum(it["qty"] * it["price"] for it in intents if it["race"] == le.pair_key))
            if swing:
                cooled = self._swing_cooldown.get(le.pair_key)
                if cooled and (now - cooled).total_seconds() < self.cfg.ref_swing_cooldown_hours * 3600:
                    continue
                room = min(self.cfg.ref_swing_per_race_frac * bankroll - held,
                           self.cfg.ref_swing_total_frac * bankroll - swing_cost, cash)
            else:
                # Don't buy what the rotation rule would sell.
                if edge < floor_edge:
                    continue
                room = min(self._race_cap(sure, bankroll) - held,
                           self._core_cap(bankroll) - core_cost, cash)
            if room < self.cfg.ref_min_order_cost:
                continue
            if side == "yes":
                # Buy YES up to fair - min_edge.
                price = tick_round(math.floor((fair - min_edge) / 0.005 + 1e-9) * 0.005)
            else:
                # Buy NO (sell YES) down to fair + min_edge; NO is priced in NO terms.
                price = tick_round(1.0 - math.ceil((fair + min_edge) / 0.005 - 1e-9) * 0.005)
            qty = int(room / max(price, 0.005))
            if qty * price < self.cfg.ref_min_order_cost:
                continue
            tag = "SWING" if swing else "REF"
            cash -= qty * price
            if swing:
                swing_cost += qty * price
            else:
                core_cost += qty * price
            intents.append({
                "le": le, "side": side, "qty": qty, "price": price, "tag": tag,
                "race": le.pair_key, "swing": swing,
                "msg": "%s %s %s: buy %s %d @ %.3f (fair=%.3f edge=%.3f)%s"
                       % (tag, le.pair_key, le.party, side, qty, price, fair, edge,
                          " decided" if sure else ""),
            })

        filled = self._submit(intents)
        for it, (n, cost) in zip(intents, filled):
            race = it["race"]
            self.cost_by_race[race] = self.cost_by_race.get(race, 0.0) + cost
            if self.cfg.ref_dry_run or not n:
                continue
            if it["swing"] and race not in self._swing_races:
                self._swing_races.add(race)
                self._save_state()
            # Cash became position value: move it, don't lose it, or the
            # bankroll looks smaller until the next refresh and the trim
            # rule sells positions that are not actually over the cap.
            self.strategy.cash_mirror -= cost
            self.deployed += cost
            ex_id = it["le"].exchange_id
            self.pos_qty[ex_id] = self.pos_qty.get(ex_id, 0) + (n if it["side"] == "yes" else -n)
            self.pos_cost[ex_id] = self.pos_cost.get(ex_id, 0.0) + cost

    def cancel_open_orders(self) -> None:
        """Cancel every open order on the account (startup hygiene)."""
        if self.cfg.ref_dry_run:
            return
        cursor = None
        n = 0
        while True:
            params = {"status": "open", "limit": 100}
            if cursor:
                params["cursor"] = cursor
            try:
                r = self.client._request("GET", "/orders", params=params)
            except ApiError as e:
                log.warning("open-order fetch failed: %s", e)
                return
            for o in r.get("data", []):
                if not o.get("open"):
                    continue
                try:
                    self.client.cancel_order(str(o["id"]))
                    n += 1
                except ApiError as e:
                    log.warning("cancel %s failed: %s", o.get("id"), e)
            p = r.get("pagination") or {}
            if not p.get("hasMore") or not p.get("nextCursor"):
                break
            cursor = p["nextCursor"]
        self.resting.clear()
        if n:
            log.info("cancelled %d open orders", n)

    def sweep_orders(self) -> None:
        """
        Reconcile resting orders with the exchange. Cancels any open order we
        are not tracking (a cancel that failed, or an order whose response
        was lost to a timeout) and forgets tracked orders that have filled or
        gone, so they stop counting against room.
        """
        if self.cfg.ref_dry_run:
            return
        open_ids: set[str] = set()
        cursor = None
        while True:
            params = {"status": "open", "limit": 100}
            if cursor:
                params["cursor"] = cursor
            try:
                r = self.client._request("GET", "/orders", params=params)
            except ApiError as e:
                log.warning("order sweep failed: %s", e)
                return
            open_ids.update(str(o["id"]) for o in r.get("data", []) if o.get("open"))
            p = r.get("pagination") or {}
            if not p.get("hasMore") or not p.get("nextCursor"):
                break
            cursor = p["nextCursor"]
        tracked = ({v[0] for v in self.resting.values()}
                   | {p[1] for p in self._pending.values() if p[1]})
        for ex_id, v in list(self.resting.items()):
            if v[0] not in open_ids:
                del self.resting[ex_id]
        stray = open_ids - tracked
        for order_id in stray:
            try:
                self.client.cancel_order(order_id)
            except ApiError as e:
                log.warning("sweep cancel %s failed: %s", order_id, e)
        if stray:
            log.warning("order sweep cancelled %d untracked open orders", len(stray))

    def quote_reference_bids(self) -> None:
        """
        Rest buy orders at fair -/+ min_edge where the book is not yet there,
        so sellers who come to us fill at a price that already has the edge.
        One order per race, nearest-to-the-touch first.
        """
        if not self.reference or not self.cfg.enable_reference:
            return
        min_edge = self.cfg.ref_min_edge
        bankroll, core_cost, _ = self._budgets()
        race_cap = self.cfg.ref_max_per_race_frac * bankroll
        total_room = self.cfg.ref_max_total_frac * bankroll - core_cost
        cash = self.strategy.cash_mirror

        best: dict[str, tuple] = {}     # race -> (distance, le, side, price)
        valid: dict[tuple[str, str], float] = {}   # (exchange_id, side) -> price
        for le in self.exchanges:
            if not self._tradable(le) or self._is_swing(le.pair_key):
                continue
            fair = self.reference.fair(le.pair_key, le.party)
            book = self.books.get(le.exchange_id)
            if fair is None or not book:
                continue
            bb, ba = book.get("bestBid"), book.get("bestAsk")
            if not bb or not ba:
                continue
            yes_px = math.floor((fair - min_edge) / 0.005 + 1e-9) * 0.005
            no_yes_px = math.ceil((fair + min_edge) / 0.005 - 1e-9) * 0.005
            options = []
            if 0.005 <= yes_px < ba:            # would rest, not cross
                options.append((ba - yes_px, le, "yes", tick_round(yes_px)))
            if bb < no_yes_px <= 0.995:
                options.append((no_yes_px - bb, le, "no", tick_round(1.0 - no_yes_px)))
            for opt in options:
                if opt[0] > self.cfg.ref_rest_max_distance:
                    continue
                valid[(le.exchange_id, opt[2])] = opt[3]
                if le.pair_key not in best or opt[0] < best[le.pair_key][0]:
                    best[le.pair_key] = opt

        # Keep an order that is already resting at a still-valid price, even
        # if it is no longer the top pick, so we don't cancel and re-post the
        # same order as room and rankings wobble. Post at min_cost of room,
        # cancel only below half of it.
        min_cost = self.cfg.ref_min_order_cost
        kept_races: set[str] = set()
        for ex_id, (order_id, side, price, qty, race) in list(self.resting.items()):
            room = min(race_cap - self.cost_by_race.get(race, 0.0), total_room, cash)
            if (abs(valid.get((ex_id, side), -1.0) - price) < 1e-9
                    and room >= 0.5 * min_cost):
                kept_races.add(race)
                total_room -= qty * price
                cash -= qty * price
                continue
            del self.resting[ex_id]
            if self.cfg.ref_dry_run:
                continue
            try:
                self.client.cancel_order(order_id)
            except ApiError as e:
                log.debug("REST cancel %s: %s", order_id, e)

        for dist, le, side, price in sorted(best.values(), key=lambda o: o[0]):
            if len(self.resting) >= self.cfg.ref_max_resting:
                break
            if le.pair_key in kept_races or le.exchange_id in self.resting:
                continue
            room = min(race_cap - self.cost_by_race.get(le.pair_key, 0.0), total_room, cash,
                       self.cfg.ref_rest_order_frac * bankroll)
            qty = int(room / max(price, 0.005))
            if qty * price < min_cost:
                continue
            total_room -= qty * price
            cash -= qty * price
            log.info("REST %s: buy %s %d @ %.3f%s", le.exchange_id, side, qty, price,
                     " [dry run]" if self.cfg.ref_dry_run else "")
            if self.cfg.ref_dry_run:
                continue
            try:
                resp = self.client.place_order(
                    exchange_id=le.exchange_id, side=side, action="buy",
                    quantity=qty, price=price, tournament_id=self.cfg.tournament_id,
                )
            except ApiError as e:
                log.warning("REST order %s failed: %s", le.exchange_id, e)
                continue
            if resp.get("orderId"):
                self.resting[le.exchange_id] = (
                    str(resp["orderId"]), side, price, qty, le.pair_key)

    # ------------------------------------------------------------ arb
    def find_pair_arbs(self) -> list[tuple]:
        out = []
        for race, by_party in self.pairs.items():
            rep = by_party.get("republican")
            dem = by_party.get("democratic")
            if not rep or not dem:
                continue
            rep_book = self.books.get(rep.exchange_id)
            dem_book = self.books.get(dem.exchange_id)
            if not rep_book or not dem_book:
                continue

            rep_ask, dem_ask = rep_book.get("bestAsk"), dem_book.get("bestAsk")
            rep_bid, dem_bid = rep_book.get("bestBid"), dem_book.get("bestBid")
            rep_ask_sz = self._size_at(rep_book.get("asks", []), rep_ask)
            dem_ask_sz = self._size_at(dem_book.get("asks", []), dem_ask)
            rep_bid_sz = self._size_at(rep_book.get("bids", []), rep_bid)
            dem_bid_sz = self._size_at(dem_book.get("bids", []), dem_bid)

            if self.cfg.enable_buy_yes_arb and rep_ask and dem_ask:
                edge = 1.0 - (rep_ask + dem_ask)
                size = min(rep_ask_sz, dem_ask_sz, self.cfg.max_arb_size)
                if edge >= self.cfg.min_arb_edge and size >= self.cfg.min_arb_size:
                    out.append(("BUY_YES", rep, dem, rep_ask, dem_ask, edge, size))

            if self.cfg.enable_sell_yes_arb and rep_bid and dem_bid:
                edge = (rep_bid + dem_bid) - 1.0
                size = min(rep_bid_sz, dem_bid_sz, self.cfg.max_arb_size)
                if edge >= self.cfg.min_arb_edge and size >= self.cfg.min_arb_size:
                    out.append(("SELL_YES", rep, dem, rep_bid, dem_bid, edge, size))

        out.sort(key=lambda x: -x[5])
        return out

    @staticmethod
    def _size_at(levels: list[dict], price: float | None) -> int:
        if price is None:
            return 0
        for lvl in levels:
            if abs(float(lvl.get("price", -1)) - price) < 1e-9:
                return int(lvl.get("quantity", 0))
        return 0

    def execute_arbs(self, arbs: list[tuple]) -> set[str]:
        touched: set[str] = set()
        seen_races: set[str] = set()
        for kind, rep, dem, p_rep, p_dem, edge, size in arbs:
            race = rep.pair_key
            if race in seen_races:
                continue
            seen_races.add(race)

            dedup_key = f"{race}|{kind}|{round(p_rep,3)}|{round(p_dem,3)}"
            if dedup_key in self._arb_executed:
                continue
            self._arb_executed.add(dedup_key)

            # Skip if we already hold either leg of this pair — prevents
            # re-firing the same arb on restart or on small price wobble.
            rep_pos = self.pos_qty.get(rep.exchange_id, 0)
            dem_pos = self.pos_qty.get(dem.exchange_id, 0)
            if rep_pos != 0 or dem_pos != 0:
                continue
            # Global exposure check
            bankroll = self.strategy.cash_mirror + self.deployed
            if self.deployed >= self.MAX_DEPLOYED_FRAC * bankroll:
                log.info("global exposure cap hit, skipping arbs")
                break

            log.info("ARB %s %s/%s edge=%.4f size=%d (p_rep=%.3f p_dem=%.3f)",
                     kind, rep.exchange_id, dem.exchange_id, edge, size, p_rep, p_dem)

            try:
                self.client.cancel_all(exchange_id=rep.exchange_id)
                self.client.cancel_all(exchange_id=dem.exchange_id)
            except ApiError as e:
                log.warning("pre-arb cancel failed: %s", e)

            if kind == "SELL_YES":
                legs = [
                    {"exchangeId": rep.exchange_id, "side": "no", "action": "buy",
                     "quantity": int(size), "price": tick_round(1.0 - p_rep)},
                    {"exchangeId": dem.exchange_id, "side": "no", "action": "buy",
                     "quantity": int(size), "price": tick_round(1.0 - p_dem)},
                ]
            else:
                legs = [
                    {"exchangeId": rep.exchange_id, "side": "yes", "action": "buy",
                     "quantity": int(size), "price": tick_round(p_rep)},
                    {"exchangeId": dem.exchange_id, "side": "yes", "action": "buy",
                     "quantity": int(size), "price": tick_round(p_dem)},
                ]
            try:
                resp = self.client.place_multi_leg(
                    legs=legs, tournament_id=self.cfg.tournament_id
                )
                log.info("ARB placed %s edge=%.4f size=%d", kind, edge, size)
                touched.update({rep.exchange_id, dem.exchange_id})
                self.deployed += size * 0.5  # rough estimate
            except ApiError as e:
                log.warning("ARB multi-leg failed: %s", e)
        return touched

    # ------------------------------------------------------------ passive
    def quote_passive(self, skip: set[str]) -> None:
        if not self.cfg.enable_passive_quotes:
            return
        for le in self.exchanges:
            if le.exchange_id in skip:
                continue
            oid = le.binary_option.option_id
            if oid not in self.strategy._theo_by_oid:
                continue
            try:
                q = self.strategy.quote(le.binary_option, counterparty_id=0)
            except Exception:
                continue
            bid = tick_round(q.bid_price)
            ask = tick_round(q.offer_price)
            if not (0.005 <= bid < ask <= 0.995):
                continue
            if ask - bid < 0.005:
                continue
            try:
                self.client.cancel_all(exchange_id=le.exchange_id)
                self.client.place_multi_leg(
                    legs=[
                        {"exchangeId": le.exchange_id, "side": "yes",
                         "action": "buy", "quantity": int(q.bid_quantity), "price": bid},
                        {"exchangeId": le.exchange_id, "side": "yes",
                         "action": "sell", "quantity": int(q.offer_quantity), "price": ask},
                    ],
                    tournament_id=self.cfg.tournament_id,
                )
            except ApiError:
                pass

    # ------------------------------------------------------------ fills
    def reconcile_fills(self) -> None:
        try:
            fills = self.client.portfolio_fills(
                tournament_id=self.cfg.tournament_id, limit=200
            )
        except ApiError as e:
            log.warning("fills failed: %s", e)
            return
        new = 0
        for f in fills:
            fid = str(f.get("id") or f.get("fillId") or "")
            if not fid or fid in self._seen_fill_ids:
                continue
            self._seen_fill_ids.add(fid)
            new += 1
            self._apply_fill(f)
        if new:
            log.info("reconciled %d new fills", new)

    def _apply_fill(self, f: dict) -> None:
        ex_id = str(f.get("exchangeId") or "")
        le = next((x for x in self.exchanges if x.exchange_id == ex_id), None)
        if le is None:
            return
        # Fills carry a signed YES-equivalent quantity (NO buys are negative)
        # and a price in the terms of the side traded.
        side = str(f.get("side") or "yes").lower()
        signed = int(f.get("quantity") or 0)
        px = float(f.get("price") or 0.0)
        if signed == 0:
            return
        price = px if side == "yes" else 1.0 - px
        try:
            self.strategy.on_trade(le.binary_option, price, signed, counterparty_id=0)
        except Exception:
            pass

    def refresh_positions(self) -> None:
        try:
            pos = self.client.portfolio_positions()
            acct = self.client.account()
        except ApiError:
            return
        summary = pos.get("summary", {})
        self.deployed = sum(abs(p.get("marketValue", 0)) for p in pos.get("positions", []))

        race_by_exchange = {le.exchange_id: le.pair_key for le in self.exchanges}
        self.pos_qty = {}
        self.pos_opened = {}
        self.pos_cost = {}
        self.cost_by_race = defaultdict(float)
        for p in pos.get("positions", []):
            ex_id = str(p.get("exchangeId", ""))
            self.pos_qty[ex_id] = int(p.get("quantity", 0))
            opened = [t for t in (_parse_iso(l.get("openedAt")) for l in p.get("lots") or []) if t]
            if opened:
                self.pos_opened[ex_id] = min(opened)
            race = race_by_exchange.get(ex_id)
            self.pos_cost[ex_id] = abs(float(p.get("costBasis", 0.0)))
            if race:
                self.cost_by_race[race] += self.pos_cost[ex_id]
        gone = {r for r in self._swing_races if self.cost_by_race.get(r, 0.0) <= 0}
        if gone and self.exchanges:
            self._swing_races -= gone
            self._save_state()

        # The bot's worst-case mirror diverges from the platform's margined
        # accounting. Trust the platform, but shout if the gap is big.
        platform_cash = float(acct.get("balance", 0.0))
        mirror_cash = self.strategy.cash_mirror
        if mirror_cash > 1.0 and abs(platform_cash - mirror_cash) / max(platform_cash, 1.0) > 0.05:
            log.warning("CASH DIVERGENCE: mirror=%.0f platform=%.0f — resyncing",
                        mirror_cash, platform_cash)
        self.strategy.cash_mirror = platform_cash

        log.info("positions: n=%d value=%.2f uPnL=%.2f deployed=%.0f cash=%.0f",
                 len(pos.get("positions", [])),
                 summary.get("totalMarketValue", 0.0),
                 summary.get("totalUnrealizedPnl", 0.0),
                 self.deployed,
                 self.strategy.cash_mirror)
        
    def refresh_leaderboard(self) -> None:
        try:
            r = self.client._request(
                "GET",
                f"/tournaments/{self.cfg.tournament_slug}/leaderboard",
                params={"limit": 1},
            )
        except ApiError:
            return
        rank = r.get("myRank")
        total = r.get("total")
        if isinstance(rank, dict):
            rank = rank.get("rank")
        if rank is not None:
            self.my_rank = int(rank)
            self.my_rank_total = int(total or 0)
            log.info("LEADERBOARD rank=%s/%s", self.my_rank, self.my_rank_total)

    def _log_usage(self, elapsed: float) -> None:
        """Every 5 minutes: API calls per minute against the 100/30 budget, and loop time."""
        self._cycles += 1
        self._cycle_time += elapsed
        span = time.monotonic() - self._usage_since
        if span < 300.0:
            return
        u = getattr(self.client, "usage", None) or {}
        log.info("usage: reads %.0f/min writes %.0f/min throttled %d | %d cycles, avg %.1fs",
                 60 * u.get("read", 0) / span, 60 * u.get("write", 0) / span,
                 u.get("throttled", 0), self._cycles, self._cycle_time / max(1, self._cycles))
        if u:
            for k in u:
                u[k] = 0
        self._usage_since, self._cycles, self._cycle_time = time.monotonic(), 0, 0.0

    # ------------------------------------------------------------ main
    def run(self) -> None:
        log.info("starting: tournament=%s", self.cfg.tournament_id)

        # Start the research agent in the background
        if self.research:
            self.research.start_background(
                market_prices_fn=self.market_prices_by_race,
                interval_seconds=300,
            )

        self.cancel_open_orders()

        while True:
            t0 = time.monotonic()
            night = self._night()
            if night != self._night_on:
                log.warning("NIGHT MODE %s", "ON" if night else "OFF")
                self._night_on = night
            if self.reference:
                self.reference.ttl = (self.cfg.night_ref_refresh_seconds if night
                                      else self.cfg.ref_refresh_seconds)
                self.reference.max_age = (self.cfg.night_ref_max_age_seconds if night
                                          else self.cfg.ref_max_age_seconds)
            exchange_every = self.cfg.night_exchange_refresh_seconds if night else 600.0
            try:
                # The market list rarely changes (on election night, markets
                # get settled); positions must be known before the first
                # trade so restarts don't re-fire orders.
                if not self.exchanges or t0 - self._last_exchange_refresh >= exchange_every:
                    self.refresh_exchanges()
                    self._last_exchange_refresh = t0
                    self.refresh_positions()
                if self.reference and self.cfg.enable_reference:
                    self.reference.refresh(
                        [le.pair_key for le in self.exchanges if le.pair_key])
                self.refresh_books_and_theos()

                # 1. Exits free cash, then reference-price entries, then
                #    any research signals
                if self.manage_exits():
                    self.refresh_positions()
                self.execute_reference_trades()
                self.quote_reference_bids()
                self.execute_directional_signals()

                # 2. Arb
                arbs = self.find_pair_arbs()
                if arbs:
                    log.info("found %d arb signals", len(arbs))
                touched = self.execute_arbs(arbs)

                # 3. Passive quoting
                self.quote_passive(skip=touched)

                now = time.monotonic()
                if now - self._last_reconcile >= self.cfg.reconcile_interval:
                    if self.cfg.enable_passive_quotes:
                        self.reconcile_fills()
                    self.refresh_positions()
                    self._last_reconcile = now

                if now - self._last_order_sweep >= 300.0:
                    self.sweep_orders()
                    self._last_order_sweep = now

                if now - self._last_leaderboard >= 120.0:
                    self.refresh_leaderboard()
                    self._last_leaderboard = now

            except KeyboardInterrupt:
                log.info("interrupted")
                if self.research:
                    self.research.stop()
                return
            except Exception:
                log.exception("cycle failed; continuing")

            elapsed = time.monotonic() - t0
            self._log_usage(elapsed)
            interval = self.cfg.night_quote_interval if night else self.cfg.quote_interval
            time.sleep(max(0.5, interval - elapsed))