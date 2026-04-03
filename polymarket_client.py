"""
Polymarket API client — reads public market data from Gamma (REST) and CLOB APIs.
No wallet/auth needed for read-only paper trading.
"""
from __future__ import annotations
import asyncio
import httpx
from dataclasses import dataclass, field
from typing import Optional

GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API  = "https://clob.polymarket.com"


@dataclass
class Market:
    condition_id: str
    question: str
    slug: str
    volume: float
    liquidity: float
    yes_token_id: str
    no_token_id: str
    best_bid_yes: float   # highest price someone pays for YES (in cents)
    best_ask_yes: float   # lowest price someone sells YES  (in cents)
    best_bid_no: float
    best_ask_no: float
    active: bool
    closed: bool

    @property
    def yes_mid(self) -> float:
        if self.best_bid_yes and self.best_ask_yes:
            return (self.best_bid_yes + self.best_ask_yes) / 2
        return self.best_bid_yes or self.best_ask_yes or 0.5

    @property
    def no_mid(self) -> float:
        if self.best_bid_no and self.best_ask_no:
            return (self.best_bid_no + self.best_ask_no) / 2
        return self.best_bid_no or self.best_ask_no or 0.5

    @property
    def implied_sum(self) -> float:
        """YES_ask + NO_ask — if < 1.0 there is a buy-both arbitrage."""
        return (self.best_ask_yes or 1.0) + (self.best_ask_no or 1.0)

    @property
    def arb_gap(self) -> float:
        """Positive = arbitrage profit per dollar (buy both YES+NO for < $1)."""
        return 1.0 - self.implied_sum


@dataclass
class OrderBook:
    token_id: str
    bids: list[dict] = field(default_factory=list)   # [{price, size}, ...]
    asks: list[dict] = field(default_factory=list)

    @property
    def best_bid(self) -> float:
        return float(self.bids[0]["price"]) if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return float(self.asks[0]["price"]) if self.asks else 1.0


class PolymarketClient:
    def __init__(self):
        self._http = httpx.AsyncClient(timeout=15.0)

    async def close(self):
        await self._http.aclose()

    # ------------------------------------------------------------------ #
    #  Gamma API — market metadata                                         #
    # ------------------------------------------------------------------ #

    async def get_active_markets(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Fetch active markets sorted by volume descending."""
        params = {
            "active": "true",
            "closed": "false",
            "limit": limit,
            "offset": offset,
            "order": "volume24hr",
            "ascending": "false",
        }
        r = await self._http.get(f"{GAMMA_API}/markets", params=params)
        r.raise_for_status()
        return r.json()

    async def get_market_by_slug(self, slug: str) -> Optional[dict]:
        r = await self._http.get(f"{GAMMA_API}/markets", params={"slug": slug})
        r.raise_for_status()
        data = r.json()
        return data[0] if data else None

    # ------------------------------------------------------------------ #
    #  CLOB API — live order book prices                                   #
    # ------------------------------------------------------------------ #

    async def get_order_book(self, token_id: str) -> OrderBook:
        r = await self._http.get(f"{CLOB_API}/book", params={"token_id": token_id})
        r.raise_for_status()
        raw = r.json()
        ob = OrderBook(token_id=token_id)
        ob.bids = sorted(raw.get("bids", []), key=lambda x: float(x["price"]), reverse=True)
        ob.asks = sorted(raw.get("asks", []), key=lambda x: float(x["price"]))
        return ob

    async def get_price(self, token_id: str, side: str = "buy") -> float:
        """Quick single price fetch from CLOB."""
        r = await self._http.get(
            f"{CLOB_API}/price",
            params={"token_id": token_id, "side": side}
        )
        r.raise_for_status()
        return float(r.json().get("price", 0.5))

    async def get_midpoint(self, token_id: str) -> float:
        r = await self._http.get(f"{CLOB_API}/midpoint", params={"token_id": token_id})
        r.raise_for_status()
        return float(r.json().get("mid", 0.5))

    # ------------------------------------------------------------------ #
    #  Composite: build rich Market objects                                #
    # ------------------------------------------------------------------ #

    async def build_market(self, raw: dict) -> Optional[Market]:
        """Enrich a raw Gamma market dict with live CLOB prices."""
        import json as _json
        try:
            # Parse token IDs from clobTokenIds JSON string
            clob_ids_raw = raw.get("clobTokenIds", "[]")
            if isinstance(clob_ids_raw, str):
                clob_ids = _json.loads(clob_ids_raw)
            else:
                clob_ids = clob_ids_raw

            if len(clob_ids) < 2:
                return None

            yes_id, no_id = clob_ids[0], clob_ids[1]

            # Parse outcome prices as fallback if CLOB is unavailable
            prices_raw = raw.get("outcomePrices", "[]")
            if isinstance(prices_raw, str):
                outcome_prices = [float(p) for p in _json.loads(prices_raw)]
            else:
                outcome_prices = [float(p) for p in prices_raw]

            fallback_yes = outcome_prices[0] if len(outcome_prices) > 0 else 0.5
            fallback_no  = outcome_prices[1] if len(outcome_prices) > 1 else 0.5

            # Fetch order books concurrently
            yes_ob, no_ob = await asyncio.gather(
                self.get_order_book(yes_id),
                self.get_order_book(no_id),
                return_exceptions=True,
            )

            def safe_ob(ob, fallback_mid: float):
                if isinstance(ob, Exception) or not ob.bids or not ob.asks:
                    # Use outcomePrices as bid/ask approximation
                    spread = 0.02
                    return max(0, fallback_mid - spread/2), min(1, fallback_mid + spread/2)
                return ob.best_bid, ob.best_ask

            yes_bid, yes_ask = safe_ob(yes_ob, fallback_yes)
            no_bid,  no_ask  = safe_ob(no_ob,  fallback_no)

            return Market(
                condition_id=raw.get("conditionId", raw.get("condition_id", "")),
                question=raw.get("question", ""),
                slug=raw.get("slug", ""),
                volume=float(raw.get("volumeNum", raw.get("volume", 0)) or 0),
                liquidity=float(raw.get("liquidityNum", raw.get("liquidity", 0)) or 0),
                yes_token_id=yes_id,
                no_token_id=no_id,
                best_bid_yes=yes_bid,
                best_ask_yes=yes_ask,
                best_bid_no=no_bid,
                best_ask_no=no_ask,
                active=raw.get("active", True),
                closed=raw.get("closed", False),
            )
        except Exception:
            return None

    async def fetch_top_markets(self, n: int = 50) -> list[Market]:
        """Return top N active markets with live prices."""
        raw_list = await self.get_active_markets(limit=n)
        tasks = [self.build_market(r) for r in raw_list]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [m for m in results if isinstance(m, Market)]
