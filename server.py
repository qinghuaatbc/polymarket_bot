"""
Web dashboard server for the Polymarket Arbitrage Bot.
Serves live data from paper_state.json + live market scans.

Usage:
  python3 server.py
  Then open http://localhost:8000
"""
from __future__ import annotations
import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import asdict

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from polymarket_client import PolymarketClient
from paper_trading import PaperAccount
from arbitrage import find_all_opportunities, find_watchlist
from ai_analyst import AIAnalyst

MAX_OPEN_POS  = 5
MIN_CONFIDENCE = 0.50   # only execute if AI confidence > 50%

# ── shared state updated by background scanner ──────────────────────────────
_state = {
    "last_scan": None,
    "markets": [],
    "opportunities": [],
    "watchlist": [],
    "last_trades": [],
}
_client  = PolymarketClient()
_analyst = AIAnalyst()


async def scan_loop():
    account = PaperAccount(initial_balance=1000.0)
    while True:
        try:
            markets = await _client.fetch_top_markets(200)
            opps    = find_all_opportunities(markets)
            watch   = find_watchlist(markets, top_n=15)
            _state["markets"]       = markets
            _state["opportunities"] = opps
            _state["watchlist"]     = watch
            _state["last_scan"]     = time.time()

            # ── Execute paper trades ──────────────────────────────────────
            n_open = len(account.open_positions())
            for opp in opps[:10]:
                if n_open >= MAX_OPEN_POS:
                    break
                if opp.strategy not in ("INTRA", "COMPLEMENTARY", "STALE"):
                    continue
                if account._get_open_position(opp.market_slug):
                    continue

                score = _analyst.analyse(opp, account.summary())
                if score.get("confidence", 0) < MIN_CONFIDENCE:
                    continue

                shares = max(1.0, abs(opp.recommended_shares))

                if opp.strategy == "INTRA":
                    result = account.execute_arb(
                        market_slug=opp.market_slug,
                        question=opp.question,
                        yes_ask=opp.yes_ask,
                        no_ask=opp.no_ask,
                        shares=shares,
                        note=f"INTRA edge={opp.edge*100:.2f}%",
                    )
                elif opp.strategy == "COMPLEMENTARY":
                    result = account.buy_shares(
                        market_slug=opp.market_slug,
                        question=opp.question,
                        side="NO",
                        shares=shares,
                        price=opp.no_ask,
                        note=f"COMP edge={opp.edge*100:.2f}%",
                    )
                elif opp.strategy == "STALE":
                    side  = "YES" if opp.yes_ask < opp.no_ask else "NO"
                    price = opp.yes_ask if side == "YES" else opp.no_ask
                    result = account.buy_shares(
                        market_slug=opp.market_slug,
                        question=opp.question,
                        side=side,
                        shares=shares,
                        price=price,
                        note=f"STALE edge={opp.edge*100:.2f}%",
                    )

                if result:
                    n_open += 1
                    print(f"PAPER TRADE [{opp.strategy}]: {opp.market_slug} {shares}sh edge={opp.edge*100:.2f}%")

            _state["last_trades"] = [asdict(t) for t in list(reversed(account.trades))[:10]]

        except Exception as e:
            print(f"Scan error: {e}")
        await asyncio.sleep(15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(scan_loop())
    yield
    task.cancel()

app = FastAPI(title="Polymarket Arb Bot", lifespan=lifespan)


# ── API endpoints ────────────────────────────────────────────────────────────

@app.get("/api/account")
def api_account():
    acc = PaperAccount()
    prices = {m.slug: (m.best_bid_yes, m.best_bid_no) for m in _state["markets"]}
    return {
        **acc.summary(),
        "unrealised_pnl": round(acc.unrealised_pnl(prices), 4),
    }


@app.get("/api/positions")
def api_positions():
    acc = PaperAccount()
    prices = {m.slug: (m.best_bid_yes, m.best_bid_no) for m in _state["markets"]}

    def enrich(p):
        d = asdict(p)
        pair = prices.get(p.market_slug)
        if pair:
            value = p.yes_shares * pair[0] + p.no_shares * pair[1]
            d["current_value"] = round(value, 4)
            d["unrealised_pnl"] = round(value - p.cost_basis, 4)
        else:
            d["current_value"] = None
            d["unrealised_pnl"] = None
        return d

    return {
        "open":   [enrich(p) for p in acc.open_positions()],
        "closed": [asdict(p) for p in reversed(acc.closed_positions())],
    }


@app.get("/api/trades")
def api_trades():
    acc = PaperAccount()
    trades = [asdict(t) for t in reversed(acc.trades)]
    return {"trades": trades}


@app.get("/api/opportunities")
def api_opportunities():
    opps = [
        {
            "strategy": o.strategy,
            "market_slug": o.market_slug,
            "question": o.question,
            "yes_ask": o.yes_ask,
            "no_ask": o.no_ask,
            "edge": o.edge,
            "edge_pct": round(o.edge * 100, 4),
            "confidence": o.confidence,
            "recommended_shares": o.recommended_shares,
            "notes": o.notes,
        }
        for o in _state["opportunities"][:20]
    ]
    return {"opportunities": opps, "last_scan": _state["last_scan"], "last_trades": _state["last_trades"]}


@app.get("/api/watchlist")
def api_watchlist():
    watch = [
        {
            "question": m.question,
            "slug": m.slug,
            "yes_ask": m.best_ask_yes,
            "no_ask": m.best_ask_no,
            "implied_sum": round(m.implied_sum, 4),
            "gap_pct": round((1.0 - m.implied_sum) * 100, 4),
            "volume": m.volume,
            "liquidity": m.liquidity,
        }
        for m in _state["watchlist"]
    ]
    return {"watchlist": watch, "last_scan": _state["last_scan"]}


@app.get("/api/status")
def api_status():
    return {
        "last_scan": _state["last_scan"],
        "markets_loaded": len(_state["markets"]),
        "opportunities": len(_state["opportunities"]),
    }


# ── serve dashboard HTML ─────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (Path(__file__).parent / "dashboard.html").read_text()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
