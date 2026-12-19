"""
LLM research agent. Produces DirectionalSignal objects by synthesizing
polling data, news, and structural signals via Claude.

Runs async (in a background thread), populates a signal registry that the
trading bot reads on each cycle. Never blocks the trading loop.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import anthropic

from signals import Direction, DirectionalSignal

log = logging.getLogger("sigbot.research")

# ---------------------------------------------------------------------------
# Race registry: maps market titles from the platform to canonical race keys.
# The research agent only covers these races — it does not attempt to analyse
# all 237 markets.
# ---------------------------------------------------------------------------

TRACKED_RACES: dict[str, dict] = {
    "north carolina senate": {
        "dem_candidate": "Roy Cooper",
        "rep_candidate": "Michael Whatley",
        "state": "North Carolina",
        "office": "Senate",
    },
    "alaska senate": {
        "dem_candidate": "Mary Peltola",
        "rep_candidate": "Dan Sullivan",
        "state": "Alaska",
        "office": "Senate",
    },
    "texas senate": {
        "dem_candidate": "James Talarico",
        "rep_candidate": "Ken Paxton",
        "state": "Texas",
        "office": "Senate",
    },
    "ohio senate": {
        "dem_candidate": "Sherrod Brown",
        "rep_candidate": "Jon Husted",
        "state": "Ohio",
        "office": "Senate",
    },
    "iowa senate": {
        "dem_candidate": "Josh Turek",
        "rep_candidate": "Ashley Hinson",
        "state": "Iowa",
        "office": "Senate",
    },
    "kansas senate": {
        "dem_candidate": "(tied)",
        "rep_candidate": "(tied)",
        "state": "Kansas",
        "office": "Senate",
    },
    "georgia senate": {
        "dem_candidate": "Jon Ossoff",
        "rep_candidate": "Mike Collins",
        "state": "Georgia",
        "office": "Senate",
    },
    "maine senate": {
        "dem_candidate": "Troy Jackson",
        "rep_candidate": "Susan Collins",
        "state": "Maine",
        "office": "Senate",
    },
    "michigan senate": {
        "dem_candidate": "Abdul El-Sayed",
        "rep_candidate": "(R)",
        "state": "Michigan",
        "office": "Senate",
    },
    "new hampshire senate": {
        "dem_candidate": "(D)",
        "rep_candidate": "(R)",
        "state": "New Hampshire",
        "office": "Senate",
    },
    "texas governor": {
        "dem_candidate": "Gina Hinojosa",
        "rep_candidate": "Greg Abbott",
        "state": "Texas",
        "office": "Governor",
    },
    "iowa governor": {
        "dem_candidate": "(D)",
        "rep_candidate": "(R)",
        "state": "Iowa",
        "office": "Governor",
    },
    "ohio governor": {
        "dem_candidate": "Amy Acton",
        "rep_candidate": "Vivek Ramaswamy",
        "state": "Ohio",
        "office": "Governor",
    },
    "alaska governor": {
        "dem_candidate": "(D)",
        "rep_candidate": "(R)",
        "state": "Alaska",
        "office": "Governor",
    },
    "kansas governor": {
        "dem_candidate": "(D)",
        "rep_candidate": "(R)",
        "state": "Kansas",
        "office": "Governor",
    },
}

# Model assignment per race. Haiku for races where structural signals are
# strong and pricing is near-consensus; Sonnet for genuine toss-ups where
# nuance matters.
MODEL_BY_RACE: dict[str, str] = {
    # Safe / near-consensus — Haiku is plenty
    "north carolina senate":  "claude-haiku-4-5",
    "georgia senate":         "claude-haiku-4-5",
    "maine senate":           "claude-haiku-4-5",
    "new hampshire senate":   "claude-haiku-4-5",
    "michigan senate":        "claude-haiku-4-5",
    "kansas governor":        "claude-haiku-4-5",
    "iowa governor":          "claude-haiku-4-5",

    # Toss-ups / genuine uncertainty — Sonnet for nuance
    "texas senate":           "claude-haiku-4-5",
    "alaska senate":          "claude-haiku-4-5",
    "ohio senate":            "claude-haiku-4-5",
    "iowa senate":            "claude-haiku-4-5",
    "kansas senate":          "claude-haiku-4-5",
    "texas governor":         "claude-haiku-4-5",
    "ohio governor":          "claude-haiku-4-5",
    "alaska governor":        "claude-haiku-4-5",
}

DEFAULT_MODEL = "claude-haiku-4-5"
# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a political forecasting analyst for a prediction market trading desk. Your job is to estimate the probability that the Democratic candidate wins a specific race, based on all available public information.

You will be given:
1. The race (state, office, candidates)
2. Recent polling data (if available)
3. Structural signals (Trump approval, super PAC spending, Cook rating, etc.)
4. The current prediction market price

Your output MUST be a JSON object with exactly these fields:
{
  "fair_value": <float 0-1, your estimate of P(Dem wins)>,
  "confidence": <float 0-1, how confident you are in this estimate>,
  "reasoning": "<2-3 sentence justification>",
  "sources": ["<source1>", "<source2>"]
}

Rules:
- fair_value must be between 0.0 and 1.0
- confidence must be between 0.0 and 1.0
- Do NOT just echo the market price — form an independent view
- If the race is genuinely a toss-up, say so with fair_value near 0.50 and low confidence
- If structural signals (super PAC withdrawal, candidate quality, national environment) point strongly in one direction, reflect that
- Be calibrated: a 0.70 estimate should mean you'd bet 7:3 on it

Respond with ONLY the JSON object. No other text."""


def build_race_prompt(race_key: str, race_info: dict, market_price: float,
                      external_context: str = "") -> str:
    return f"""Race: {race_info['state']} {race_info['office']}
Democratic candidate: {race_info['dem_candidate']}
Republican candidate: {race_info['rep_candidate']}
Current market price (P(Dem wins)): {market_price:.3f}

External context:
{external_context}

Based on all available information, estimate the fair value of P(Dem wins) for this race. Return ONLY the JSON object."""


# ---------------------------------------------------------------------------
# Anthropic client wrapper
# ---------------------------------------------------------------------------

class ClaudeResearchAgent:
    def __init__(self, api_key: str | None = None,
                 model: str = "claude-sonnet-4-20250514",
                 cache_ttl_minutes: int = 60):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise SystemExit(
                "Set ANTHROPIC_API_KEY. Get one at https://console.anthropic.com/"
            )
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
        self.cache_ttl = timedelta(minutes=cache_ttl_minutes)

        # signal registry: race_key -> DirectionalSignal
        self.signals: dict[str, DirectionalSignal] = {}
        self._lock = threading.Lock()
        self._last_run: dict[str, datetime] = {}
        self._running = False

        self._daily_spend = 0.0
        self._spend_day = datetime.now(timezone.utc).date()
        self.DAILY_BUDGET = 1.50   # USD

    # ------------------------------------------------------------------ core
    def _call_claude(self, prompt: str, model: str | None = None) -> dict:
        """Call Claude and parse the JSON response."""
        resp = self.client.messages.create(
            model=model or self.model,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            text = text.rsplit("```", 1)[0]
        return json.loads(text)

    def research_race(self, race_key: str, market_price: float,
                      external_context: str = "") -> DirectionalSignal | None:
        today = datetime.now(timezone.utc).date()
        
        if today != self._spend_day:
            self._daily_spend = 0.0
            self._spend_day = today
        if self._daily_spend >= self.DAILY_BUDGET:
            log.warning("daily Claude budget exhausted (%.2f), skipping %s",
                        self._daily_spend, race_key)
            return None
        
        """Research a single race and produce a DirectionalSignal."""
        if race_key not in TRACKED_RACES:
            log.debug("race %s not tracked", race_key)
            return None

        race_info = TRACKED_RACES[race_key]
        prompt = build_race_prompt(race_key, race_info, market_price, external_context)

        model = MODEL_BY_RACE.get(race_key, DEFAULT_MODEL)
        try:
            result = self._call_claude(prompt, model=model)
        except Exception as e:
            log.warning("Claude call failed for %s: %s", race_key, e)
            return None

        fair = float(result.get("fair_value", 0.5))
        conf = float(result.get("confidence", 0.3))
        reasoning = str(result.get("reasoning", ""))
        sources = result.get("sources", [])

        # Determine direction and edge
        if fair >= market_price:
            direction = Direction.DEM
            edge = fair - market_price
        else:
            direction = Direction.REP
            edge = (1.0 - fair) - (1.0 - market_price)  # = market_price - fair

        # Only emit a signal if there's a meaningful edge
        if abs(edge) < 0.03 or conf < 0.3:
            log.info("race %s: edge=%.3f conf=%.2f — below threshold, no signal",
                     race_key, edge, conf)
            return None

        # LLM hallucination guard: real election mispricings are rarely more
        # than 15c. Larger "edges" mean the model invented a number.
        if abs(edge) > 0.15:
            log.warning("race %s: edge=%.3f too large — likely hallucination, rejecting",
                        race_key, edge)
            return None
        
        signal = DirectionalSignal(
            race_key=race_key,
            direction=direction,
            confidence=conf,
            fair_value=fair,
            market_price=market_price,
            edge=abs(edge),
            reasoning=reasoning,
            sources=sources,
            expires_at=datetime.now(timezone.utc) + self.cache_ttl,
        )

        with self._lock:
            self.signals[race_key] = signal

        log.info("SIGNAL %s: %s fair=%.3f mkt=%.3f edge=%.3f conf=%.2f | %s",
                 race_key, direction.value, fair, market_price, abs(edge), conf, reasoning[:120])
        return signal

    # --------------------------------------------------------------- batch
    def research_all(self, market_prices: dict[str, float],
                     external_contexts: dict[str, str] | None = None) -> int:
        """Research all tracked races that have a market price. Returns count of new signals."""
        external_contexts = external_contexts or {}
        count = 0
        for race_key, price in market_prices.items():
            if race_key not in TRACKED_RACES:
                continue
            # Skip if we ran this race recently
            last = self._last_run.get(race_key)
            if last and datetime.now(timezone.utc) - last < timedelta(minutes=120):
                continue
            sig = self.research_race(
                race_key, price,
                external_context=external_contexts.get(race_key, "")
            )
            self._last_run[race_key] = datetime.now(timezone.utc)
            if sig:
                count += 1
        return count

    # ----------------------------------------------------------- background
    def start_background(self, market_prices_fn, interval_seconds: int = 300):
        """
        Run research in a daemon thread. market_prices_fn is a callable that
        returns {race_key: market_price} at call time.
        """
        def _loop():
            self._running = True
            while self._running:
                try:
                    prices = market_prices_fn()
                    n = self.research_all(prices)
                    if n:
                        log.info("research cycle produced %d new signals", n)
                except Exception:
                    log.exception("research cycle failed")
                time.sleep(interval_seconds)

        t = threading.Thread(target=_loop, daemon=True, name="research")
        t.start()
        log.info("research agent started (interval=%ds)", interval_seconds)
        return t

    def stop(self):
        self._running = False

    def get_signal(self, race_key: str) -> DirectionalSignal | None:
        with self._lock:
            sig = self.signals.get(race_key)
        if sig and not sig.is_fresh():
            return None
        return sig

    def all_signals(self) -> list[DirectionalSignal]:
        with self._lock:
            return [s for s in self.signals.values() if s.is_fresh()]