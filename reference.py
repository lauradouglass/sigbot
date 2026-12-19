"""
Reference prices from a real-money market (Kalshi public API, no auth).

The SIG market is play money; Kalshi prices the same races with real money.
We treat the Kalshi mid as fair value and trade SIG when it disagrees by
more than a threshold. Covers Senate and Governor races by state, House
district races, and chamber control.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import requests

log = logging.getLogger("sigbot.reference")

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"

STATE_ABBR: dict[str, str] = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN",
    "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE",
    "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC",
    "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR",
    "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA",
    "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
}

RACE_RE = re.compile(r"^(.+?) (senate|governor)$")
HOUSE_RE = re.compile(r"^([a-z]{2})-(\d{1,2}) house race$")
PARTY_SUFFIX = {"republican": "R", "democratic": "D"}


def series_for_race(race_key: str) -> str | None:
    """Map a SIG race key ("north carolina senate") to a Kalshi series ticker."""
    if race_key == "u.s. senate":
        return "CONTROLS"
    if race_key == "u.s. house":
        return "CONTROLH"
    h = HOUSE_RE.match(race_key)
    if h:
        # "pa-07 house race" -> HOUSEPA7
        return f"HOUSE{h.group(1).upper()}{int(h.group(2))}"
    m = RACE_RE.match(race_key)
    if not m:
        return None
    abbr = STATE_ABBR.get(m.group(1))
    if not abbr:
        return None
    return ("SENATE" if m.group(2) == "senate" else "GOVPARTY") + abbr


@dataclass
class RefPrice:
    ticker: str
    bid: float
    ask: float
    at: float = 0.0      # time.monotonic() when fetched
    result: str | None = None    # "yes" / "no" once Kalshi has decided the market

    @property
    def decided(self) -> bool:
        return self.result in ("yes", "no")

    @property
    def mid(self) -> float:
        if self.decided:
            return 1.0 if self.result == "yes" else 0.0
        return 0.5 * (self.bid + self.ask)

    @property
    def spread(self) -> float:
        return 0.0 if self.decided else self.ask - self.bid


DECIDED_STATUSES = ("determined", "finalized", "settled", "closed")


def parse_market(m: dict) -> RefPrice | None:
    """
    A Kalshi market as a reference price. A decided market (status
    determined/finalized with a result) has its book cleared to 0/1, so the
    result is used instead. Quotes at the edges (bid 0.99 / ask 1.00 on a
    called race) are kept; only an empty book (0 / 1) is dropped.
    """
    status, result = m.get("status"), m.get("result")
    if status in DECIDED_STATUSES and result in ("yes", "no"):
        v = 1.0 if result == "yes" else 0.0
        return RefPrice(m.get("ticker", ""), v, v, time.monotonic(), result)
    if status != "active":
        return None
    try:
        bid = float(m.get("yes_bid_dollars") or 0)
        ask = float(m.get("yes_ask_dollars") or 0)
    except ValueError:
        return None
    if not (0 <= bid < ask <= 1) or (bid == 0 and ask == 1):
        return None
    return RefPrice(m.get("ticker", ""), bid, ask, time.monotonic())


class KalshiReference:
    BATCH = 100          # tickers per request
    def __init__(self, max_spread: float = 0.05, ttl_seconds: float = 300.0,
                 max_age_seconds: float = 1800.0):
        self.max_spread = max_spread
        self.ttl = ttl_seconds
        self.max_age = max_age_seconds
        self.session = requests.Session()
        # (race_key, party) -> RefPrice
        self.prices: dict[tuple[str, str], RefPrice] = {}
        self._last_refresh = 0.0
        self._last_summary: tuple[int, int] | None = None
        self._last_logged = 0.0

    def _get(self, path: str, params: dict) -> dict:
        for attempt in range(4):
            r = self.session.get(f"{KALSHI_BASE}{path}", params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(1.0 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        # Still rate limited: report it as a failure, not as "no markets".
        raise requests.HTTPError(f"429 after retries: {path} {params}")

    @staticmethod
    def _tickers(race: str) -> list[str]:
        """This cycle's YES tickers for a race: SENATENC-26-D, CONTROLS-2026-R."""
        series = series_for_race(race)
        if not series:
            return []
        return [f"{series}-{year}-{side}" for year in ("26", "2026") for side in "RD"]

    def refresh(self, race_keys: list[str], force: bool = False) -> None:
        """
        Refetch reference prices for the given races if the cache is stale.
        All tickers go out in a few batched requests, so this takes well under
        a second and can run every few seconds.
        """
        if not force and time.monotonic() - self._last_refresh < self.ttl:
            return
        want = {t: race for race in set(race_keys) for t in self._tickers(race)}
        tickers = sorted(want)
        prices: dict[tuple[str, str], RefPrice] = {}
        failed: set[str] = set()
        for i in range(0, len(tickers), self.BATCH):
            chunk = tickers[i:i + self.BATCH]
            try:
                markets = self._get("/markets", {"tickers": ",".join(chunk),
                                                 "limit": 1000}).get("markets", [])
            except requests.RequestException as e:
                log.warning("kalshi batch failed: %s", e)
                failed.update(want[t] for t in chunk)
                continue
            for m in markets:
                race = want.get(m.get("ticker", ""))
                p = parse_market(m) if race else None
                if p is None:
                    continue
                party = "republican" if m["ticker"].endswith("-R") else "democratic"
                prices[(race, party)] = p
        # Keep the last known prices for races whose request failed, so a
        # blip doesn't make them look unreferenced (they age out via max_age).
        for k, v in self.prices.items():
            if k[0] in failed and k not in prices:
                prices[k] = v
        if prices:
            self.prices = prices
        # Even after a total failure, wait a full interval before retrying so
        # a Kalshi outage can't stall the trading loop.
        self._last_refresh = time.monotonic()
        summary = (len(prices), len({k[0] for k in prices}))
        if summary != self._last_summary or time.monotonic() - self._last_logged >= 600:
            log.info("reference: %d prices across %d races", *summary)
            self._last_summary, self._last_logged = summary, time.monotonic()

    def get(self, race_key: str, party: str) -> RefPrice | None:
        return self.prices.get((race_key, party))

    def fair(self, race_key: str, party: str) -> float | None:
        """Kalshi mid (1 or 0 once decided), or None if missing, too wide or too old."""
        p = self.get(race_key, party)
        if p is None or p.spread > self.max_spread:
            return None
        if time.monotonic() - p.at > self.max_age:      # carried over too long
            return None
        return p.mid
