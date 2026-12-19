"""SuperMarket API client. All calls hit /api/v1 with a Bearer API key."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import requests


class ApiError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, details: Any = None):
        super().__init__(f"[{status} {code}] {message}")
        self.status = status
        self.code = code
        self.message = message
        self.details = details


class SuperMarketClient:
    def __init__(self, api_key: str, base_url: str = "https://sig.thesuper.market/api/v1"):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        # Reads and writes have separate per-minute budgets on the server,
        # so each is paced on its own clock (5% under the limit).
        self._last_read = 0.0
        self._last_write = 0.0
        self._read_budget = 100      # standard account
        self._write_budget = 30
        # Usage counters, read and reset by the bot for its periodic log line.
        self.usage = {"read": 0, "write": 0, "throttled": 0}

    def _pace(self, write: bool) -> None:
        attr = "_last_write" if write else "_last_read"
        gap = 1.05 * 60.0 / (self._write_budget if write else self._read_budget)
        wait = gap - (time.monotonic() - getattr(self, attr))
        if wait > 0:
            time.sleep(wait)
        setattr(self, attr, time.monotonic())

    @staticmethod
    def _expiry(seconds: float) -> str:
        t = datetime.now(timezone.utc) + timedelta(seconds=seconds)
        return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def _request(self, method: str, path: str, *, write: bool = False,
                 paced: bool = False, accept: tuple[int, ...] = (), **kwargs) -> Any:
        """
        `paced`: the caller already waited its turn (so it could stamp an
        expiry time just before sending). `accept`: error statuses whose JSON
        body is returned instead of raised (a batch that fully failed is 422).
        """
        if not paced:
            self._pace(write)
        self.usage["write" if write else "read"] += 1

        url = f"{self.base_url}{path}"
        for attempt in range(5):
            try:
                r = self.session.request(method, url, timeout=20, **kwargs)
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(0.2 * (2 ** attempt))
                continue
            if r.status_code == 429:
                self.usage["throttled"] += 1
                time.sleep(min(float(r.headers.get("Retry-After", "30")), 60.0))
                continue
            if r.status_code in (502, 503):
                time.sleep(0.2 * (2 ** attempt))
                continue
            if r.status_code >= 400 and r.status_code not in accept:
                try:
                    body = r.json()
                    err = body.get("error", {}) if isinstance(body, dict) else {}
                except Exception:
                    err = {}
                # Some error responses carry a plain string, not {code, message}.
                if not isinstance(err, dict):
                    err = {"message": str(err)}
                raise ApiError(r.status_code,
                               err.get("code", "HTTP_ERROR"),
                               err.get("message", r.text[:200]),
                               err.get("details"))
            if not r.content:
                return {}
            try:
                return r.json()
            except Exception:
                return {}

        raise ApiError(503, "RETRIES_EXHAUSTED", f"{method} {path}")

    # ---------------------------------------------------------------- reads
    def account(self) -> dict:
        return self._request("GET", "/account")

    def get_tournament(self, slug: str) -> dict:
        return self._request("GET", f"/tournaments/{slug}")

    def list_markets(self, limit: int = 100, cursor: str | None = None,
                     tournament_id: str | None = None) -> dict:
        """
        Returns the full envelope: {markets|data, hasMore, nextCursor, total}.
        Callers paginate by feeding nextCursor back in.
        """
        params: dict[str, Any] = {"limit": min(int(limit), 100)}
        if cursor:
            params["cursor"] = cursor
        if tournament_id:
            params["tournamentId"] = tournament_id
        return self._request("GET", "/markets", params=params)

    def iter_markets(self, tournament_id: str | None = None,
                     page_size: int = 100) -> list[dict]:
        out: list[dict] = []
        cursor: str | None = None
        while True:
            env = self.list_markets(limit=page_size, cursor=cursor,
                                    tournament_id=tournament_id)
            page = env.get("data") or env.get("markets") or []
            out.extend(page)
            p = env.get("pagination") or {}
            if not p.get("hasMore") or not p.get("nextCursor"):
                break
            cursor = p["nextCursor"]
        return out
    def get_orderbook(self, exchange_id: str, depth: int = 20,
                      tournament_id: str | None = None) -> dict:
        params: dict[str, Any] = {"depth": depth}
        if tournament_id:
            params["tournamentId"] = tournament_id
        return self._request("GET", f"/exchanges/{exchange_id}/orderbook", params=params)

    def get_prices(self, exchange_ids: list[str],
                   tournament_id: str | None = None) -> dict[str, dict]:
        """Bulk best bid/ask for many exchanges (100 per request)."""
        out: dict[str, dict] = {}
        for i in range(0, len(exchange_ids), 100):
            params: dict[str, Any] = {"ids": ",".join(exchange_ids[i:i + 100])}
            if tournament_id:
                params["tournamentId"] = tournament_id
            body = self._request("GET", "/exchanges/prices", params=params)
            for row in body.get("data", []):
                out[str(row.get("exchangeId"))] = row
        return out

    def portfolio_positions(self) -> dict:
        return self._request("GET", "/portfolio/positions")

    def portfolio_fills(self, tournament_id: str | None = None,
                        limit: int = 200) -> list[dict]:
        params: dict[str, Any] = {"limit": limit}
        if tournament_id:
            params["tournamentId"] = tournament_id
        body = self._request("GET", "/portfolio/fills", params=params)
        if isinstance(body, list):
            return body
        return body.get("data") or body.get("fills") or []

    # ---------------------------------------------------------------- writes
    def place_order(self, *, exchange_id: str, side: str, action: str,
                    quantity: int, price: float,
                    tournament_id: str | None = None,
                    idempotency_key: str | None = None,
                    expires_in: float | None = None) -> dict:
        """
        side:   "yes" | "no"
        action: "buy" | "sell"
        price:  in the terms of `side` (a NO order is priced in NO terms),
                tick 0.005 in [0.005, 0.995]
        expires_in: seconds until any unfilled remainder cancels itself
        """
        self._pace(write=True)
        key = idempotency_key or str(uuid.uuid4())
        payload: dict[str, Any] = {
            "idempotencyKey": key,
            "exchangeId": exchange_id,
            "side": side,
            "action": action,
            "quantity": int(quantity),
            "price": round(price, 3),
        }
        if tournament_id:
            payload["tournamentId"] = tournament_id
        if expires_in:
            payload["expirationDate"] = self._expiry(expires_in)
        return self._request("POST", "/orders", write=True, paced=True, json=payload)

    def place_batch(self, orders: list[dict], *, tournament_id: str | None = None,
                    expires_in: float | None = None,
                    idempotency_key: str | None = None) -> list[dict]:
        """
        Up to 50 orders in one write. Each order dict has exchangeId, side,
        action, quantity, price. Returns the per-order results
        [{index, ok, status, data}], where data has orderId, quantityTraded,
        remainingQuantity and open on success.
        """
        if not orders:
            return []
        if len(orders) > 50:
            raise ValueError("a batch holds at most 50 orders")
        self._pace(write=True)
        expiry = self._expiry(expires_in) if expires_in else None
        items = []
        for o in orders:
            item = dict(o, quantity=int(o["quantity"]), price=round(float(o["price"]), 3))
            if tournament_id:
                item["tournamentId"] = tournament_id
            if expiry:
                item["expirationDate"] = expiry
            items.append(item)
        payload = {"idempotencyKey": idempotency_key or str(uuid.uuid4()), "orders": items}
        body = self._request("POST", "/orders/batch", write=True, paced=True,
                             accept=(422,), json=payload)
        return body.get("results", []) if isinstance(body, dict) else []

    def place_multi_leg(self, legs: list[dict],
                        tournament_id: str | None = None,
                        idempotency_key: str | None = None) -> dict:
        key = idempotency_key or str(uuid.uuid4())
        payload: dict[str, Any] = {"idempotencyKey": key, "legs": legs}
        if tournament_id:
            payload["tournamentId"] = tournament_id
        return self._request("POST", "/orders/multi-leg", write=True, json=payload)
    def cancel_all(self, *, exchange_id: str) -> dict:
        return self._request("POST", "/orders/cancel-all", write=True,
                             json={"exchangeId": exchange_id})

    def cancel_order(self, order_id: str) -> dict:
        return self._request("DELETE", f"/orders/{order_id}", write=True)