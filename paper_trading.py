"""
Paper trading engine — simulates order fills, tracks positions and P&L.
All amounts in USDC (dollars). Shares priced 0..1.
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

STATE_FILE = Path(__file__).parent / "paper_state.json"

TAKER_FEE = 0.002   # Polymarket charges ~0.2% taker fee


@dataclass
class Position:
    market_slug: str
    question: str
    side: str           # "YES" | "NO" | "BOTH" (arb)
    yes_shares: float = 0.0
    no_shares: float = 0.0
    cost_basis: float = 0.0      # total USDC spent
    opened_at: float = field(default_factory=time.time)
    closed: bool = False
    realised_pnl: float = 0.0


@dataclass
class Trade:
    trade_id: str
    market_slug: str
    question: str
    action: str          # "BUY_YES" | "BUY_NO" | "BUY_BOTH" | "CLOSE"
    shares: float
    price: float         # average fill price per share
    usdc_spent: float    # after fees
    fee: float
    timestamp: float = field(default_factory=time.time)
    note: str = ""


class PaperAccount:
    def __init__(self, initial_balance: float = 1000.0):
        self.initial_balance = initial_balance
        self.balance: float = initial_balance
        self.positions: list[Position] = []
        self.trades: list[Trade] = []
        self._trade_counter = 0
        self._load()

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def _load(self):
        if STATE_FILE.exists():
            try:
                data = json.loads(STATE_FILE.read_text())
                self.balance = data.get("balance", self.initial_balance)
                self.initial_balance = data.get("initial_balance", self.initial_balance)
                self._trade_counter = data.get("trade_counter", 0)
                self.positions = [Position(**p) for p in data.get("positions", [])]
                self.trades   = [Trade(**t) for t in data.get("trades", [])]
            except Exception:
                pass

    def save(self):
        STATE_FILE.write_text(json.dumps({
            "balance": self.balance,
            "initial_balance": self.initial_balance,
            "trade_counter": self._trade_counter,
            "positions": [asdict(p) for p in self.positions],
            "trades":    [asdict(t) for t in self.trades],
        }, indent=2))

    # ------------------------------------------------------------------ #
    #  Order execution (simulated immediate fill at quoted price)          #
    # ------------------------------------------------------------------ #

    def _next_id(self) -> str:
        self._trade_counter += 1
        return f"T{self._trade_counter:05d}"

    def buy_shares(
        self,
        market_slug: str,
        question: str,
        side: str,          # "YES" | "NO"
        shares: float,
        price: float,       # ask price per share (0..1)
        note: str = "",
    ) -> Optional[Trade]:
        """Simulate a market buy of `shares` at `price`. Returns Trade or None if insufficient funds."""
        gross = shares * price
        fee   = gross * TAKER_FEE
        total = gross + fee

        if total > self.balance:
            return None  # insufficient funds

        self.balance -= total

        trade = Trade(
            trade_id=self._next_id(),
            market_slug=market_slug,
            question=question,
            action=f"BUY_{side}",
            shares=shares,
            price=price,
            usdc_spent=total,
            fee=fee,
            note=note,
        )
        self.trades.append(trade)

        # Update or create position
        pos = self._get_open_position(market_slug)
        if pos is None:
            pos = Position(
                market_slug=market_slug,
                question=question,
                side=side,
            )
            self.positions.append(pos)

        if side == "YES":
            pos.yes_shares += shares
        else:
            pos.no_shares += shares
        pos.cost_basis += total

        # Mark as ARB if holding both sides
        if pos.yes_shares > 0 and pos.no_shares > 0:
            pos.side = "BOTH"

        self.save()
        return trade

    def close_position(
        self,
        market_slug: str,
        yes_price: float,    # current bid for YES (what you sell at)
        no_price: float,     # current bid for NO
    ) -> Optional[float]:
        """Liquidate position at market bid, return realised PnL."""
        pos = self._get_open_position(market_slug)
        if pos is None or pos.closed:
            return None

        proceeds = 0.0
        if pos.yes_shares > 0:
            gross = pos.yes_shares * yes_price
            fee   = gross * TAKER_FEE
            proceeds += gross - fee
        if pos.no_shares > 0:
            gross = pos.no_shares * no_price
            fee   = gross * TAKER_FEE
            proceeds += gross - fee

        pnl = proceeds - pos.cost_basis
        pos.realised_pnl = pnl
        pos.closed = True
        self.balance += proceeds

        trade = Trade(
            trade_id=self._next_id(),
            market_slug=market_slug,
            question=pos.question,
            action="CLOSE",
            shares=pos.yes_shares + pos.no_shares,
            price=(yes_price + no_price) / 2,
            usdc_spent=-proceeds,
            fee=0,
            note=f"PnL={pnl:+.4f}",
        )
        self.trades.append(trade)
        self.save()
        return pnl

    # ------------------------------------------------------------------ #
    #  Arbitrage shortcut: buy both YES and NO at once                     #
    # ------------------------------------------------------------------ #

    def execute_arb(
        self,
        market_slug: str,
        question: str,
        yes_ask: float,
        no_ask: float,
        shares: float = 10.0,
        note: str = "",
    ) -> Optional[tuple[Trade, Trade]]:
        """Buy `shares` of both YES and NO. Works only when yes_ask+no_ask < 1."""
        t1 = self.buy_shares(market_slug, question, "YES", shares, yes_ask, note=note)
        if t1 is None:
            return None
        t2 = self.buy_shares(market_slug, question, "NO",  shares, no_ask,  note=note)
        if t2 is None:
            # Refund YES purchase
            self.balance += t1.usdc_spent
            self.trades.pop()
            pos = self._get_open_position(market_slug)
            if pos:
                pos.yes_shares -= shares
                pos.cost_basis -= t1.usdc_spent
            self.save()
            return None
        return t1, t2

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _get_open_position(self, market_slug: str) -> Optional[Position]:
        for p in self.positions:
            if p.market_slug == market_slug and not p.closed:
                return p
        return None

    def open_positions(self) -> list[Position]:
        return [p for p in self.positions if not p.closed]

    def closed_positions(self) -> list[Position]:
        return [p for p in self.positions if p.closed]

    def total_pnl(self) -> float:
        return self.balance - self.initial_balance

    def unrealised_pnl(self, market_prices: dict[str, tuple[float, float]]) -> float:
        """Estimate unrealised PnL. market_prices: slug -> (yes_bid, no_bid)."""
        total = 0.0
        for pos in self.open_positions():
            prices = market_prices.get(pos.market_slug)
            if prices is None:
                continue
            yes_bid, no_bid = prices
            value = pos.yes_shares * yes_bid + pos.no_shares * no_bid
            total += value - pos.cost_basis
        return total

    def summary(self) -> dict:
        return {
            "balance": round(self.balance, 4),
            "initial_balance": self.initial_balance,
            "total_pnl": round(self.total_pnl(), 4),
            "open_positions": len(self.open_positions()),
            "closed_positions": len(self.closed_positions()),
            "total_trades": len(self.trades),
            "realised_pnl": round(sum(p.realised_pnl for p in self.closed_positions()), 4),
        }
