"""
Order execution for directional trades. Unlike arb (which is maker-only),
directional trades are takers — we cross the spread to establish the
position because we have a view and want to be filled.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from adapter import ApiError, SuperMarketClient
from signals import Direction, DirectionalSignal

log = logging.getLogger("sigbot.exec")


@dataclass
class ExecutionResult:
    race_key: str
    exchange_id: str
    side: str
    action: str
    quantity: int
    price: float
    filled: int
    order_id: str | None
    error: str | None = None


def tick_round(px: float) -> float:
    """Snap to 0.005 grid."""
    px = min(max(px, 0.005), 0.995)
    return round(round(px / 0.005) * 0.005, 3)


def execute_directional_signal(
    client: SuperMarketClient,
    signal: DirectionalSignal,
    exchange_id: str,
    tournament_id: str,
    max_contracts: int = 500,
    max_slippage_ticks: int = 3,
) -> ExecutionResult | None:
    """
    Execute a directional signal as a taker order.

    For DEM direction: buy YES on the Dem exchange.
    For REP direction: buy NO on the Dem exchange (equivalent to short YES),
                       or equivalently buy YES on the Rep exchange.

    We use the Dem exchange for both directions because the scan gives us
    the Dem YES price directly.
    """
    book = None
    for attempt in range(3):
        try:
            book = client.get_orderbook(exchange_id, depth=10, tournament_id=tournament_id)
            break
        except ApiError as e:
            if attempt == 2:
                log.warning("orderbook %s failed: %s", exchange_id, e)
                return None
            time.sleep(0.5)

    if not book:
        return None

    asks = book.get("asks") or []
    bids = book.get("bids") or []

    if signal.direction == Direction.DEM:
        # Buy YES. Cross the ask.
        if not asks:
            return None
        best_ask = float(asks[0]["price"])
        # Limit price: best ask + up to max_slippage_ticks
        limit = tick_round(best_ask + max_slippage_ticks * 0.005)
        limit = min(limit, 0.995)
        action = "buy"
        side = "yes"
        # Size: fraction of max based on confidence
        qty = int(max_contracts * signal.confidence)
    else:
        # Buy NO (short YES). Cross the NO ask, which is 1 - best bid.
        if not bids:
            return None
        best_bid = float(bids[0]["price"])
        no_ask = 1.0 - best_bid
        limit_no = tick_round(no_ask + max_slippage_ticks * 0.005)
        limit_no = min(limit_no, 0.995)
        action = "buy"
        side = "no"
        limit = limit_no
        qty = int(max_contracts * signal.confidence)

    qty = max(1, qty)

    try:
        resp = client.place_order(
            exchange_id=exchange_id,
            side=side,
            action=action,
            quantity=qty,
            price=limit,
            tournament_id=tournament_id,
        )
    except ApiError as e:
        log.warning("directional order %s/%s failed: %s", exchange_id, side, e)
        return ExecutionResult(
            race_key=signal.race_key, exchange_id=exchange_id,
            side=side, action=action, quantity=qty, price=limit,
            filled=0, order_id=None, error=str(e),
        )

    filled = int(resp.get("quantityTraded", 0))
    order_id = str(resp.get("orderId", "")) if resp.get("orderId") else None

    log.info("DIRECTIONAL %s: %s %s %d @ %.3f -> filled %d (order %s)",
             signal.race_key, action, side, qty, limit, filled, order_id)

    return ExecutionResult(
        race_key=signal.race_key, exchange_id=exchange_id,
        side=side, action=action, quantity=qty, price=limit,
        filled=filled, order_id=order_id,
    )