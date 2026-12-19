import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Config:
    api_key: str
    base_url: str = "https://sig.thesuper.market/api/v1"
    tournament_slug: str = "midterm-elections"
    tournament_id: str = "bda92870-621e-47b0-bc3c-3602c5c26f55"
    start_cash: float = 100_000.0
    quote_interval: float = 10.0         # seconds between full cycles
    reconcile_interval: float = 20.0     # seconds between fill/position refreshes
    min_arb_edge: float = 0.010          # half a tick
    max_arb_size: int = 100              # cap contracts per leg
    min_arb_size: int = 20

    # Strategy switches. Passive quoting churned ~600k contracts for a net
    # loss; BUY_YES "arbs" lose when a third candidate wins (Nebraska Senate).
    enable_passive_quotes: bool = False
    enable_buy_yes_arb: bool = False
    enable_sell_yes_arb: bool = False

    # Reference-price trading (SIG vs Kalshi mid).
    enable_reference: bool = True
    ref_min_edge: float = 0.04           # fair minus executable price
    ref_max_spread: float = 0.05         # ignore Kalshi markets wider than this
    ref_refresh_seconds: float = 15.0    # how often to re-read Kalshi
    ref_max_age_seconds: float = 1800.0  # stop trusting a Kalshi price this old
    ref_max_per_race_frac: float = 0.08  # of bankroll, at cost
    ref_max_total_frac: float = 0.95     # core book, of bankroll, at cost
    ref_exit_edge: float = 0.01          # close once SIG is within this of fair
    unwind_unreferenced: bool = True     # close leftover inventory with no reference
    ref_max_resting: int = 15            # resting bids at fair -/+ min_edge
    ref_rest_max_distance: float = 0.03  # only rest within this of the touch
    ref_rest_order_frac: float = 0.02    # of bankroll per resting order
    ref_min_order_cost: float = 100.0    # skip entries smaller than this

    # Swing trial (started Oct 4): close races, tighter threshold, short hold.
    # Backtest on Oct 2-4 hourly data: +1.0c per contract at a 3c entry.
    ref_swing_lo: float = 0.15           # Kalshi mid band that counts as a close race
    ref_swing_hi: float = 0.85
    ref_swing_min_edge: float = 0.03
    ref_swing_exit_edge: float = 0.005
    ref_swing_max_hold_hours: float = 24.0
    ref_swing_cooldown_hours: float = 12.0   # no re-entry after a time-stop
    ref_swing_per_race_frac: float = 0.02
    # Ended Oct 16: +97 over 10 days and 42 markets, about break-even. Open
    # swing positions still exit under their own rules; no new entries.
    ref_swing_total_frac: float = 0.0
    ref_rotation_margin: float = 0.03    # rotate when another race offers this much more
    # SIG settles Senate control on the party's own seat majority; Kalshi
    # uses the President pro tempore, which counts caucusing independents.
    ref_exclude_races: tuple[str, ...] = ("u.s. senate",)
    ref_dry_run: bool = False            # log intended trades, place nothing

    # Orders are sent in batches and expire on their own, so an unfilled
    # remainder never needs a separate cancel.
    order_expiry_seconds: float = 10.0
    night_order_expiry_seconds: float = 5.0  # shorter on election night, for quick top-ups
    order_backoff_seconds: float = 120.0     # after a rejection, leave that market alone

    # Election night: first polls close 23:00 UTC Nov 3; the tournament ends
    # 17:00 UTC Nov 4. In this window the loop and Kalshi checks run every few
    # seconds, and a race counts as decided once Kalshi gives one side
    # night_sure or better (both parties' markets agreeing) or rules on it.
    night_start: str = "2026-11-03T22:00:00+00:00"
    night_end: str = "2026-11-04T17:00:00+00:00"
    night_quote_interval: float = 3.0
    night_ref_refresh_seconds: float = 3.0
    night_ref_max_age_seconds: float = 120.0
    night_exchange_refresh_seconds: float = 60.0
    night_sure: float = 0.98
    night_sure_min_edge: float = 0.02
    night_sure_race_frac: float = 0.15
    night_total_frac: float = 1.0

    @classmethod
    def from_env(cls) -> "Config":
        key = os.environ.get("SUPERMARKET_API_KEY")
        if not key:
            raise SystemExit(
                "Set SUPERMARKET_API_KEY. Create it at Profile -> API Keys "
                "(scopes: read + trade)."
            )
        # Any setting can be overridden for a drill as SIGBOT_<NAME>,
        # e.g. SIGBOT_NIGHT_START=2026-10-16T12:00:00+00:00.
        overrides: dict = {"ref_dry_run": os.environ.get("SIGBOT_DRY_RUN") == "1"}
        for f in fields(cls):
            raw = os.environ.get("SIGBOT_" + f.name.upper())
            if raw is None or f.name == "api_key":
                continue
            kind = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", "")
            if kind == "bool":
                overrides[f.name] = raw.strip().lower() in ("1", "true", "yes")
            elif kind == "int":
                overrides[f.name] = int(raw)
            elif kind == "float":
                overrides[f.name] = float(raw)
            elif kind == "str":
                overrides[f.name] = raw
        return cls(api_key=key, **overrides)
