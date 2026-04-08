"""
Main bot loop — scans markets, detects arb, runs AI filter, executes paper trades.
Usage:
  python bot.py            # run continuously
  python bot.py --once     # single scan and exit
  python bot.py --status   # show account status only
"""
import asyncio
import sys
import os
import time
from dataclasses import asdict
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

load_dotenv(Path(__file__).parent / ".env")

from polymarket_client import PolymarketClient, Market
from paper_trading import PaperAccount
from arbitrage import find_all_opportunities, find_watchlist, ArbOpportunity
from ai_analyst import AIAnalyst

console = Console()

SCAN_INTERVAL    = 60     # seconds between full market scans
MARKETS_TO_SCAN  = 200    # how many top markets to fetch each round
MAX_OPEN_POS     = 5      # don't open more than N simultaneous positions
MIN_CONFIDENCE   = 0.50   # only execute if AI confidence > 50%
MAX_USDC_PER_ARB = 50.0   # maximum USDC per single arb trade
MAX_HOLD_DAYS    = 7      # auto-close positions older than this
STOP_LOSS_PCT    = 0.50   # auto-close if position value < 50% of cost
RESOLVED_BID     = 0.02   # bid below this = market has resolved against that side


# ─────────────────────────────────────────────────────────────────────────────
#  Display helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_header():
    console.print(Panel(
        "[bold cyan]Polymarket Arbitrage Bot[/bold cyan]  [dim]| Paper Trading Mode[/dim]",
        subtitle="[dim]Press Ctrl+C to stop[/dim]",
        box=box.DOUBLE,
    ))


def print_account(account: PaperAccount, markets: list[Market]):
    s = account.summary()
    prices = {m.slug: (m.best_bid_yes, m.best_bid_no) for m in markets}
    unrealised = account.unrealised_pnl(prices)

    table = Table(title="Account Status", box=box.SIMPLE_HEAVY, show_header=False)
    table.add_column("Key",   style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Balance",         f"[green]${s['balance']:.2f}[/green]")
    table.add_row("Unrealised P&L",  _pnl_fmt(unrealised))
    table.add_row("Realised P&L",    _pnl_fmt(s["realised_pnl"]))
    table.add_row("Total P&L",       _pnl_fmt(s["total_pnl"]))
    table.add_row("Open Positions",  str(s["open_positions"]))
    table.add_row("Trades Executed", str(s["total_trades"]))
    console.print(table)


def print_opportunities(opps: list[ArbOpportunity], ai_scores: list[dict]):
    if not opps:
        console.print("[dim]No arbitrage opportunities found this scan.[/dim]")
        return

    table = Table(title="Opportunities", box=box.MINIMAL_DOUBLE_HEAD)
    table.add_column("Strategy",  style="cyan",    no_wrap=True)
    table.add_column("Question",  style="white",   max_width=45, overflow="fold")
    table.add_column("YES ask",   justify="right")
    table.add_column("NO ask",    justify="right")
    table.add_column("Edge",      justify="right", style="bold")
    table.add_column("AI conf.",  justify="right")
    table.add_column("Decision",  justify="center")

    for opp, score in zip(opps, ai_scores):
        decision = score.get("decision", "SKIP")
        conf     = score.get("confidence", 0.0)
        dec_fmt  = f"[green]EXEC[/green]" if decision == "EXECUTE" else "[dim]skip[/dim]"
        edge_fmt = f"[bold green]{opp.edge*100:.2f}%[/bold green]" if opp.edge > 0 else f"[red]{opp.edge*100:.2f}%[/red]"
        table.add_row(
            opp.strategy,
            opp.question[:45],
            f"{opp.yes_ask:.3f}",
            f"{opp.no_ask:.3f}",
            edge_fmt,
            f"{conf:.2f}",
            dec_fmt,
        )

    console.print(table)


def print_positions(account: PaperAccount):
    positions = account.open_positions()
    if not positions:
        return
    table = Table(title="Open Positions", box=box.SIMPLE)
    table.add_column("Market",  max_width=40, overflow="fold")
    table.add_column("Side",    justify="center")
    table.add_column("YES sh.", justify="right")
    table.add_column("NO sh.",  justify="right")
    table.add_column("Cost",    justify="right")
    for p in positions:
        table.add_row(
            p.question[:40],
            p.side,
            f"{p.yes_shares:.1f}",
            f"{p.no_shares:.1f}",
            f"${p.cost_basis:.2f}",
        )
    console.print(table)


def _pnl_fmt(v: float) -> str:
    color = "green" if v >= 0 else "red"
    return f"[{color}]{v:+.4f}[/{color}]"


# ─────────────────────────────────────────────────────────────────────────────
#  Core bot logic
# ─────────────────────────────────────────────────────────────────────────────

def auto_close_positions(account: PaperAccount, markets: list[Market]):
    """
    Close positions automatically when any of these conditions are met:
    1. Market resolved: one side's bid drops below RESOLVED_BID (≈ worthless)
    2. Stop loss: current value < STOP_LOSS_PCT of cost basis
    3. Timeout: position held longer than MAX_HOLD_DAYS
    """
    prices = {m.slug: (m.best_bid_yes, m.best_bid_no) for m in markets}
    now    = time.time()

    for pos in account.open_positions():
        pair = prices.get(pos.market_slug)
        if pair is None:
            continue
        yes_bid, no_bid = pair

        reason = None

        # 1. Resolution detection
        if pos.yes_shares > 0 and yes_bid < RESOLVED_BID:
            reason = f"YES resolved to ~0 (bid={yes_bid:.3f})"
        elif pos.no_shares > 0 and no_bid < RESOLVED_BID:
            reason = f"NO resolved to ~0 (bid={no_bid:.3f})"
        # Also catch BOTH-side positions where YES won (no_bid→0) or NO won (yes_bid→0)
        elif pos.side == "BOTH":
            if yes_bid < RESOLVED_BID or no_bid < RESOLVED_BID:
                reason = f"INTRA resolved (yes_bid={yes_bid:.3f} no_bid={no_bid:.3f})"

        # 2. Stop loss
        if reason is None:
            value = pos.yes_shares * yes_bid + pos.no_shares * no_bid
            if pos.cost_basis > 0 and value < pos.cost_basis * STOP_LOSS_PCT:
                reason = f"stop-loss value={value:.2f} cost={pos.cost_basis:.2f}"

        # 3. Timeout
        if reason is None:
            age_days = (now - pos.opened_at) / 86400
            if age_days > MAX_HOLD_DAYS:
                reason = f"timeout {age_days:.1f}d > {MAX_HOLD_DAYS}d"

        if reason:
            pnl = account.close_position(pos.market_slug, yes_bid, no_bid)
            pnl_fmt = f"{pnl:+.4f}" if pnl is not None else "?"
            color = "green" if (pnl or 0) >= 0 else "red"
            console.print(
                f"[{color}]AUTO-CLOSE[/{color}] {pos.market_slug[:40]} "
                f"PnL={pnl_fmt} — {reason}"
            )


async def run_scan(
    client: PolymarketClient,
    account: PaperAccount,
    analyst: AIAnalyst,
) -> list[Market]:
    console.rule("[cyan]Scanning markets…[/cyan]")

    markets = await client.fetch_top_markets(MARKETS_TO_SCAN)
    console.print(f"[dim]Fetched {len(markets)} markets[/dim]")

    opps = find_all_opportunities(markets)
    top_opps = opps[:10]  # analyse top 10

    # AI scoring (run sequentially to avoid rate limits)
    ai_scores = []
    for opp in top_opps:
        score = analyst.analyse(opp, account.summary())
        ai_scores.append(score)
        opp.confidence = score.get("confidence", 0.0)

    print_opportunities(top_opps, ai_scores)

    # Always show watchlist (markets closest to arb threshold)
    if not top_opps:
        watchlist = find_watchlist(markets, top_n=8)
        if watchlist:
            wt = Table(title="Watchlist — Closest to Arb (no trade yet)", box=box.SIMPLE)
            wt.add_column("Question", max_width=50, overflow="fold")
            wt.add_column("YES ask", justify="right")
            wt.add_column("NO ask",  justify="right")
            wt.add_column("Sum",     justify="right")
            wt.add_column("Gap to arb", justify="right")
            for m in watchlist:
                gap = 1.0 - m.implied_sum
                gap_fmt = f"[red]{gap*100:.3f}%[/red]" if gap < 0 else f"[green]{gap*100:.3f}%[/green]"
                wt.add_row(m.question[:50], f"{m.best_ask_yes:.4f}", f"{m.best_ask_no:.4f}",
                           f"{m.implied_sum:.4f}", gap_fmt)
            console.print(wt)

    # Auto-close resolved / stopped-out / timed-out positions
    auto_close_positions(account, markets)

    print_account(account, markets)
    print_positions(account)

    # Execute approved opportunities
    n_open = len(account.open_positions())
    for opp, score in zip(top_opps, ai_scores):
        if n_open >= MAX_OPEN_POS:
            console.print("[yellow]Max open positions reached, skipping execution.[/yellow]")
            break

        decision   = score.get("decision", "SKIP")
        confidence = score.get("confidence", 0.0)

        if decision != "EXECUTE" or confidence < MIN_CONFIDENCE:
            continue

        # Skip if we already have this market open
        if account._get_open_position(opp.market_slug):
            continue

        # Size based on confidence — always positive, minimum 1 share
        shares = max(1.0, abs(opp.recommended_shares))

        if opp.strategy == "INTRA":
            result = account.execute_arb(
                market_slug=opp.market_slug,
                question=opp.question,
                yes_ask=opp.yes_ask,
                no_ask=opp.no_ask,
                shares=shares,
                note=f"AI conf={confidence:.2f} edge={opp.edge*100:.2f}%",
            )
            if result:
                console.print(
                    f"[bold green]EXECUTED[/bold green] INTRA arb on "
                    f"[cyan]{opp.market_slug}[/cyan] — "
                    f"{shares:.1f} shares @ edge {opp.edge*100:.2f}%"
                )
                console.print(f"  AI: {score.get('reasoning', '')}")
                n_open += 1
            else:
                console.print(f"[red]Order failed[/red] (insufficient balance?)")

        elif opp.strategy == "COMPLEMENTARY":
            # Buy NO on the overpriced market — real arbitrage
            result = account.buy_shares(
                market_slug=opp.market_slug,
                question=opp.question,
                side="NO",
                shares=shares,
                price=opp.no_ask,
                note=f"COMP AI conf={confidence:.2f} edge={opp.edge*100:.2f}%",
            )
            if result:
                console.print(
                    f"[bold green]EXECUTED[/bold green] COMPLEMENTARY arb on "
                    f"[cyan]{opp.market_slug}[/cyan] — "
                    f"buy NO {shares:.1f}sh @ {opp.no_ask:.3f} edge {opp.edge*100:.2f}%"
                )
                console.print(f"  AI: {score.get('reasoning', '')}")
                console.print(f"  Group: {opp.notes}")
                n_open += 1
            else:
                console.print(f"[red]Order failed[/red] (insufficient balance?)")

        elif opp.strategy == "STALE":
            side  = "YES" if opp.yes_ask < opp.no_ask else "NO"
            price = opp.yes_ask if side == "YES" else opp.no_ask
            result = account.buy_shares(
                market_slug=opp.market_slug,
                question=opp.question,
                side=side,
                shares=shares,
                price=price,
                note=f"STALE AI conf={confidence:.2f} edge={opp.edge*100:.2f}%",
            )
            if result:
                console.print(
                    f"[bold green]EXECUTED[/bold green] STALE fade on "
                    f"[cyan]{opp.market_slug}[/cyan] — "
                    f"buy {side} {shares:.1f}sh @ {price:.3f} edge {opp.edge*100:.2f}%"
                )
                console.print(f"  AI: {score.get('reasoning', '')}")
                n_open += 1
            else:
                console.print(f"[red]Order failed[/red] (insufficient balance?)")

    return markets


async def main_loop(once: bool = False):
    print_header()

    client  = PolymarketClient()
    account = PaperAccount(initial_balance=1000.0)
    analyst = AIAnalyst()

    if not analyst.is_available():
        console.print(
            Panel(
                "[yellow]ANTHROPIC_API_KEY not set — running in rule-based mode.\n"
                "Set it in .env to enable AI scoring.[/yellow]",
                title="AI Mode",
            )
        )
    else:
        console.print("[green]Claude AI scoring enabled.[/green]")

    markets = []
    try:
        while True:
            markets = await run_scan(client, account, analyst)

            if once:
                break

            console.print(f"[dim]Next scan in {SCAN_INTERVAL}s…[/dim]")
            await asyncio.sleep(SCAN_INTERVAL)

    except KeyboardInterrupt:
        console.print("\n[bold]Stopping bot…[/bold]")
    finally:
        if account.trades:
            debrief = analyst.summarise_session(
                [asdict(t) for t in account.trades],
                account.total_pnl(),
            )
            console.print(Panel(debrief, title="Session Debrief", border_style="cyan"))

        await client.close()


def status_only():
    account = PaperAccount()
    s = account.summary()
    console.print(Panel(
        f"Balance:         ${s['balance']:.4f}\n"
        f"Total P&L:       {s['total_pnl']:+.4f}\n"
        f"Realised P&L:    {s['realised_pnl']:+.4f}\n"
        f"Open positions:  {s['open_positions']}\n"
        f"Closed positions:{s['closed_positions']}\n"
        f"Total trades:    {s['total_trades']}",
        title="Paper Account Status",
    ))
    if account.open_positions():
        print_positions(account)
    if account.closed_positions():
        table = Table(title="Closed Positions (P&L)", box=box.SIMPLE)
        table.add_column("Market", max_width=50, overflow="fold")
        table.add_column("Side")
        table.add_column("P&L", justify="right")
        for p in account.closed_positions():
            table.add_row(p.question[:50], p.side, _pnl_fmt(p.realised_pnl))
        console.print(table)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--status" in args:
        status_only()
    elif "--once" in args:
        asyncio.run(main_loop(once=True))
    else:
        asyncio.run(main_loop(once=False))
