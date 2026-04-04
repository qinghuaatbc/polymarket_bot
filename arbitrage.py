"""
Arbitrage detection strategies for Polymarket prediction markets.

Strategy 1 — Intra-market (YES+NO < $1)
  On any binary market, YES + NO payoffs = $1 at resolution.
  If ask_YES + ask_NO < 1 - fees, buying both locks in risk-free profit.

Strategy 2 — Complementary markets
  Detect markets on the same event where combined implied prob > 100%
  (e.g., "Candidate wins" vs "Candidate loses" listed separately).

Strategy 3 — Stale price detection
  Markets where mid deviates significantly from related markets,
  suggesting a lag that can be faded.
"""
from __future__ import annotations
from dataclasses import dataclass
from polymarket_client import Market

TAKER_FEE = 0.002
MIN_ARB_GAP = -0.05      # surface any market within 5% of arb threshold
EXECUTE_MIN_GAP = -0.002 # paper-trade if sum < 1.002 (simulates near-arb fills)
MIN_LIQUIDITY = 100.0     # ignore markets with < $100 liquidity
MIN_VOLUME = 500.0        # ignore markets with < $500 volume


@dataclass
class ArbOpportunity:
    strategy: str            # "INTRA" | "COMPLEMENTARY" | "STALE"
    market_slug: str
    question: str
    yes_ask: float
    no_ask: float
    edge: float              # profit per $1 risked (post-fee)
    confidence: float        # 0..1, filled in by AI layer
    recommended_shares: float
    notes: str = ""
    market2_slug: str = ""   # for COMPLEMENTARY only


def detect_intra_arb(markets: list[Market]) -> list[ArbOpportunity]:
    """
    Intra-market arb: YES_ask + NO_ask < 1.
    At resolution exactly one side pays $1, so buying both for < $1 is
    a guaranteed profit (net of fees) if the market resolves.
    """
    opps = []
    for m in markets:
        if m.closed or not m.active:
            continue
        if m.liquidity < MIN_LIQUIDITY or m.volume < MIN_VOLUME:
            continue
        if not m.best_ask_yes or not m.best_ask_no:
            continue

        cost_per_dollar = m.best_ask_yes + m.best_ask_no
        fee_cost = cost_per_dollar * TAKER_FEE * 2   # fee on each leg
        edge = 1.0 - cost_per_dollar - fee_cost

        if edge >= MIN_ARB_GAP:  # includes negative (watch-only) opportunities
            # Size position: risk $50 max, capped so it doesn't move the book
            usdc_budget = min(50.0, m.liquidity * 0.01)
            shares = usdc_budget / max(cost_per_dollar, 0.01)

            opps.append(ArbOpportunity(
                strategy="INTRA",
                market_slug=m.slug,
                question=m.question,
                yes_ask=m.best_ask_yes,
                no_ask=m.best_ask_no,
                edge=round(edge, 6),
                confidence=0.0,
                recommended_shares=round(shares, 2),
                notes=(
                    f"YES_ask={m.best_ask_yes:.3f} NO_ask={m.best_ask_no:.3f} "
                    f"sum={cost_per_dollar:.3f} edge={edge*100:.2f}%"
                ),
            ))

    return sorted(opps, key=lambda o: o.edge, reverse=True)


def detect_complementary_arb(markets: list[Market]) -> list[ArbOpportunity]:
    """
    Find pairs of markets covering the same binary event where the YES
    probabilities sum to > 100% (after fees) — one is mispriced.
    Heuristic: look for question pairs that are near-mirrors.
    """
    opps = []
    candidates = [
        m for m in markets
        if not m.closed and m.active
        and m.liquidity >= MIN_LIQUIDITY
        and m.volume >= MIN_VOLUME
        and 0.02 < m.best_ask_yes < 0.98   # exclude resolved / near-resolved markets
        and 0.02 < m.best_ask_no  < 0.98
    ]

    # Simple keyword-based pairing (can be improved with embeddings)
    for i, m1 in enumerate(candidates):
        for m2 in candidates[i + 1:]:
            q1 = m1.question.lower()
            q2 = m2.question.lower()

            # Look for complementary phrasing
            is_complement = (
                ("will" in q1 and "will" in q2 and _same_subject(q1, q2))
                or _is_yes_no_pair(q1, q2)
            )
            if not is_complement:
                continue

            # If both YES probabilities sum > 1 + 2*fee, there's an edge
            sum_yes = m1.best_ask_yes + m2.best_ask_yes
            fee_total = sum_yes * TAKER_FEE * 2
            edge = sum_yes - 1.0 - fee_total  # positive = overpriced

            if edge >= MIN_ARB_GAP:
                # Sell YES on the more expensive one (short via NO)
                # In Polymarket you can buy NO on the expensive market
                usdc_budget = 30.0
                shares = usdc_budget / (m1.best_ask_no + m2.best_ask_no + 1e-9)

                opps.append(ArbOpportunity(
                    strategy="COMPLEMENTARY",
                    market_slug=m1.slug,
                    market2_slug=m2.slug,
                    question=f"{m1.question}  vs  {m2.question}",
                    yes_ask=m1.best_ask_yes,
                    no_ask=m2.best_ask_yes,
                    edge=round(edge, 6),
                    confidence=0.0,
                    recommended_shares=round(shares, 2),
                    notes=f"sum_YES_asks={sum_yes:.3f} edge={edge*100:.2f}%",
                ))

    return sorted(opps, key=lambda o: o.edge, reverse=True)


def _same_subject(q1: str, q2: str) -> bool:
    """Rough heuristic: do both questions name the same key entity?"""
    words1 = set(q1.split())
    words2 = set(q2.split())
    stopwords = {"will", "the", "a", "an", "in", "on", "at", "to", "of", "be", "?"}
    k1 = words1 - stopwords
    k2 = words2 - stopwords
    overlap = len(k1 & k2)
    return overlap >= 3


def _is_yes_no_pair(q1: str, q2: str) -> bool:
    """Check if one question is the logical negation of the other."""
    negations = [("will", "will not"), ("win", "lose"), ("yes", "no"),
                 ("pass", "fail"), ("above", "below"), ("over", "under")]
    for pos, neg in negations:
        if pos in q1 and neg in q2:
            return True
        if neg in q1 and pos in q2:
            return True
    return False


def detect_stale_price(markets: list[Market], threshold: float = 0.05) -> list[ArbOpportunity]:
    """
    Flag markets where YES_mid is very far from 0.5 but the market has
    low activity — could indicate a stale quote that hasn't tracked news.
    These are more speculative (not risk-free), so confidence is lower.
    """
    opps = []
    for m in markets:
        if m.closed or not m.active:
            continue
        if m.volume < MIN_VOLUME:
            continue

        spread = abs(m.best_ask_yes - m.best_bid_yes) if m.best_bid_yes else 0
        if spread > threshold:
            edge = spread / 2  # half-spread as rough edge estimate
            opps.append(ArbOpportunity(
                strategy="STALE",
                market_slug=m.slug,
                question=m.question,
                yes_ask=m.best_ask_yes,
                no_ask=m.best_ask_no,
                edge=round(edge, 6),
                confidence=0.0,
                recommended_shares=5.0,
                notes=f"spread={spread:.3f} yes_mid={m.yes_mid:.3f}",
            ))

    return sorted(opps, key=lambda o: o.edge, reverse=True)[:5]


def find_watchlist(markets: list[Market], top_n: int = 10) -> list[Market]:
    """Markets closest to intra-market arb (lowest implied sum), regardless of whether arb exists."""
    candidates = [
        m for m in markets
        if not m.closed and m.active
        and m.liquidity >= MIN_LIQUIDITY
        and m.volume >= MIN_VOLUME
        and m.best_ask_yes > 0 and m.best_ask_no > 0
    ]
    return sorted(candidates, key=lambda m: m.implied_sum)[:top_n]


def find_all_opportunities(markets: list[Market]) -> list[ArbOpportunity]:
    intra  = detect_intra_arb(markets)
    comp   = detect_complementary_arb(markets)
    stale  = detect_stale_price(markets)
    all_opps = intra + comp + stale
    return sorted(all_opps, key=lambda o: o.edge, reverse=True)
