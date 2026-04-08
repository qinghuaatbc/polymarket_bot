"""
Arbitrage detection strategies for Polymarket prediction markets.

Strategy 1 — Intra-market (YES+NO < $1)
  On any binary market, YES + NO payoffs = $1 at resolution.
  If ask_YES + ask_NO < 1 - fees, buying both locks in risk-free profit.

Strategy 2 — Complementary markets (true arbitrage)
  Group markets covering the same event (same competition, different participants).
  If sum(YES_ask) > 1 + fees, the group is collectively overpriced.
  Only ONE outcome can resolve YES, so buying NO on the most overpriced market
  is a real arbitrage: if that market resolves NO, you win; if it resolves YES,
  exactly one of the other markets also must resolve NO — covering you.
  More precisely: sell the most overpriced implied probability.

Strategy 3 — Stale price detection (directional, NOT arbitrage)
  Markets where bid-ask spread is abnormally wide relative to price level,
  suggesting the quote hasn't tracked recent information.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from polymarket_client import Market

TAKER_FEE     = 0.002
MIN_ARB_GAP   = 0.005   # flag opportunities with >0.5% edge
MIN_LIQUIDITY = 100.0
MIN_VOLUME    = 500.0

# Stopwords stripped before keyword grouping
_STOPS = frozenset({
    "will", "the", "a", "an", "in", "on", "at", "to", "of", "be", "by",
    "or", "and", "for", "with", "is", "are", "was", "were", "have", "has",
    "had", "not", "that", "this", "from", "into", "who", "what", "when",
    "which", "before", "after", "over", "between", "versus", "win", "wins",
    "winner", "first", "get", "its", "his", "her", "their", "than", "more",
    "can", "could", "would", "should",
})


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
    market2_slug: str = ""   # pipe-separated slugs of other group members


# ── Strategy 1: Intra-market ──────────────────────────────────────────────────

def detect_intra_arb(markets: list[Market]) -> list[ArbOpportunity]:
    """
    YES_ask + NO_ask < 1 → buying both sides locks in risk-free profit.
    Extremely rare on Polymarket in practice (market makers price sum > 1),
    but included for completeness.
    """
    opps = []
    for m in markets:
        if m.closed or not m.active:
            continue
        if m.liquidity < MIN_LIQUIDITY or m.volume < MIN_VOLUME:
            continue
        if not m.best_ask_yes or not m.best_ask_no:
            continue

        cost   = m.best_ask_yes + m.best_ask_no
        fees   = cost * TAKER_FEE * 2
        edge   = 1.0 - cost - fees

        if edge >= MIN_ARB_GAP:
            budget = min(50.0, m.liquidity * 0.01)
            shares = budget / max(cost, 0.01)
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
                    f"sum={cost:.3f} edge={edge*100:.2f}%"
                ),
            ))

    return sorted(opps, key=lambda o: o.edge, reverse=True)


# ── Strategy 2: Complementary markets (real arbitrage) ───────────────────────

def _keywords(question: str) -> frozenset[str]:
    """Significant words in a question, for event-grouping."""
    return frozenset(
        w for w in re.findall(r'[a-z]{3,}', question.lower())
        if w not in _STOPS
    )


def _group_markets(markets: list[Market], min_shared: int = 3) -> list[list[Market]]:
    """
    Cluster markets that share >= min_shared keywords.
    Markets in the same cluster likely cover the same underlying event.
    Returns only clusters of size >= 2.
    """
    kws = [_keywords(m.question) for m in markets]
    n   = len(markets)
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if len(kws[i] & kws[j]) >= min_shared:
                adj[i].add(j)
                adj[j].add(i)

    seen, groups = set(), []
    for start in range(n):
        if start in seen or not adj[start]:
            continue
        component, stack = [], [start]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            component.append(markets[node])
            stack.extend(adj[node] - seen)
        if len(component) >= 2:
            groups.append(component)
    return groups


def _is_nested_market(question: str) -> bool:
    """
    Return True if the market is nested/cumulative rather than mutually exclusive.
    e.g. "Will X happen by April?" and "Will X happen by June?" can BOTH resolve
    YES if X happens in March — they are NOT mutually exclusive.
    """
    q = question.lower()
    # "by [month/date]" — cumulative deadline markets
    if re.search(r'\bby\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)', q):
        return True
    # "before [something]" — nested
    if re.search(r'\bbefore\s+\w', q):
        return True
    # Dollar thresholds: "hit $X", "reach $X", "above $X"
    if re.search(r'\$\d', q):
        return True
    # Percentage thresholds
    if re.search(r'\d+\s*%', q):
        return True
    # "reach / hit / above / below" + number — threshold markets
    if re.search(r'\b(reach|hit|above|below|over|under)\s+\d', q):
        return True
    return False


def detect_complementary_arb(markets: list[Market]) -> list[ArbOpportunity]:
    """
    Real arbitrage via mutually exclusive outcomes.

    Within a group of N markets covering the same event (e.g. "Who wins the
    2026 World Cup?"), only ONE can resolve YES.  If sum(YES_ask) > 1 + fees,
    the group is collectively overpriced — buying NO on the most overpriced
    market extracts the excess implied probability as risk-free edge.

    Edge = sum(YES_ask) - 1.0 - total_fees
    Action: buy NO on the market with the highest YES_ask.

    Nested/cumulative markets ("by April", "reach $X") are excluded because
    multiple of them can resolve YES simultaneously — not mutually exclusive.
    """
    candidates = [
        m for m in markets
        if not m.closed and m.active
        and m.liquidity >= MIN_LIQUIDITY
        and m.volume >= MIN_VOLUME
        and 0.03 < m.best_ask_yes < 0.97
        and not _is_nested_market(m.question)   # exclude nested/threshold markets
    ]

    opps = []
    for group in _group_markets(candidates):
        sum_yes  = sum(m.best_ask_yes for m in group)
        n        = len(group)
        fee_cost = sum_yes * TAKER_FEE * n
        edge     = sum_yes - 1.0 - fee_cost

        if edge < MIN_ARB_GAP:
            continue

        # Sanity check: genuine complementary arb rarely exceeds 15%.
        # Higher values almost always indicate non-mutually-exclusive groupings
        # (e.g. sub-event markets like "wins map 1" + "wins map 2" for the same match).
        if edge > 0.15:
            continue

        # Target: buy NO on the most overpriced market
        target = max(group, key=lambda m: m.best_ask_yes)
        others = [m for m in group if m is not target]
        budget = 30.0
        shares = round(budget / max(target.best_ask_no, 0.01), 2)

        opps.append(ArbOpportunity(
            strategy="COMPLEMENTARY",
            market_slug=target.slug,
            market2_slug="|".join(m.slug for m in others),
            question=target.question,
            yes_ask=target.best_ask_yes,
            no_ask=target.best_ask_no,
            edge=round(edge, 6),
            confidence=0.0,
            recommended_shares=shares,
            notes=(
                f"group={n} sum_YES={sum_yes:.3f} edge={edge*100:.2f}% "
                f"vs [{'; '.join(m.question[:25] for m in others[:2])}]"
            ),
        ))

    return sorted(opps, key=lambda o: o.edge, reverse=True)


# ── Strategy 3: Stale price (directional — NOT arbitrage) ────────────────────

def detect_stale_price(markets: list[Market]) -> list[ArbOpportunity]:
    """
    Directional spread-fade: buy the cheaper side when bid-ask spread is
    abnormally wide relative to the mid price.
    NOT risk-free — included as a secondary signal only.
    """
    STALE_MIN_VOLUME = 100.0
    REL_SPREAD_MIN   = 0.20   # spread / mid > 20%
    TOTAL_GAP_MIN    = 0.04   # or total book width > 4¢

    opps = []
    for m in markets:
        if m.closed or not m.active:
            continue
        if m.volume < STALE_MIN_VOLUME:
            continue
        if not m.best_ask_yes or not m.best_bid_yes:
            continue
        if m.yes_mid < 0.02 or m.yes_mid > 0.98:
            continue

        yes_spread = m.best_ask_yes - m.best_bid_yes
        rel_spread = yes_spread / m.yes_mid
        total_gap  = (m.best_ask_yes + m.best_ask_no) - (m.best_bid_yes + m.best_bid_no)

        if rel_spread < REL_SPREAD_MIN and total_gap < TOTAL_GAP_MIN:
            continue

        edge   = yes_spread / 2
        budget = 20.0
        price  = min(m.best_ask_yes, m.best_ask_no)
        shares = round(budget / max(price, 0.01), 1)

        opps.append(ArbOpportunity(
            strategy="STALE",
            market_slug=m.slug,
            question=m.question,
            yes_ask=m.best_ask_yes,
            no_ask=m.best_ask_no,
            edge=round(edge, 6),
            confidence=0.0,
            recommended_shares=shares,
            notes=(
                f"yes_mid={m.yes_mid:.3f} spread={yes_spread:.3f} "
                f"rel={rel_spread*100:.0f}% total_gap={total_gap:.3f}"
            ),
        ))

    return sorted(opps, key=lambda o: o.edge, reverse=True)[:10]


# ── Watchlist & aggregator ────────────────────────────────────────────────────

def find_watchlist(markets: list[Market], top_n: int = 10) -> list[Market]:
    """Markets closest to intra-market arb threshold (lowest implied sum)."""
    candidates = [
        m for m in markets
        if not m.closed and m.active
        and m.liquidity >= MIN_LIQUIDITY
        and m.volume >= MIN_VOLUME
        and m.best_ask_yes > 0 and m.best_ask_no > 0
    ]
    return sorted(candidates, key=lambda m: m.implied_sum)[:top_n]


def find_all_opportunities(markets: list[Market]) -> list[ArbOpportunity]:
    # COMPLEMENTARY first — it's real arb; STALE last — it's speculative
    intra = detect_intra_arb(markets)
    comp  = detect_complementary_arb(markets)
    stale = detect_stale_price(markets)
    return sorted(intra + comp + stale, key=lambda o: o.edge, reverse=True)
