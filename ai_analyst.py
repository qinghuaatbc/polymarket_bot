"""
AI analyst — uses Claude to score arbitrage opportunities and decide
whether to execute them on the paper account.
"""
import os
import json
from typing import Optional
import anthropic
from arbitrage import ArbOpportunity

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are an expert quantitative analyst specialising in prediction market arbitrage.
You review arbitrage opportunities on Polymarket (a binary prediction market).

Your job:
1. Assess whether the opportunity is genuinely risk-free or carries hidden risks.
2. Assign a confidence score (0.0 to 1.0) — how confident are you this is real edge?
3. Decide whether to EXECUTE or SKIP the trade.
4. Briefly explain your reasoning.

Key risks to check:
- Market resolution risk: could the market resolve in an unexpected / controversial way?
- Liquidity risk: can we actually fill both legs at quoted prices?
- Stale quote risk: are the prices real or just phantom liquidity?
- Correlated resolution: for complementary pairs, could both resolve YES/NO unexpectedly?
- Fee miscalculation: account for 0.2% taker fee per leg.

Output ONLY valid JSON with this schema:
{
  "confidence": <float 0.0-1.0>,
  "decision": "EXECUTE" | "SKIP",
  "reasoning": "<one or two sentences>",
  "risk_flags": ["<flag1>", "<flag2>"]
}"""


class AIAnalyst:
    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=key) if key else None
        self._cache: dict[str, dict] = {}

    def is_available(self) -> bool:
        return self.client is not None

    def analyse(self, opp: ArbOpportunity, account_summary: dict) -> dict:
        """Score an opportunity with Claude. Falls back to rule-based if no API key."""
        if not self.is_available():
            return self._rule_based_fallback(opp)

        cache_key = f"{opp.market_slug}:{opp.strategy}:{opp.edge:.4f}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = self._build_prompt(opp, account_summary)
        try:
            msg = self.client.messages.create(
                model=MODEL,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            text = msg.content[0].text.strip()
            # Strip markdown code fences if present
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            result = json.loads(text)
        except Exception as e:
            result = self._rule_based_fallback(opp)
            result["reasoning"] += f" [AI unavailable: {e}]"

        self._cache[cache_key] = result
        return result

    def _build_prompt(self, opp: ArbOpportunity, account: dict) -> str:
        return f"""Evaluate this Polymarket arbitrage opportunity:

Strategy: {opp.strategy}
Market: {opp.question}
YES ask price: {opp.yes_ask:.4f}  ($1 = certainty)
NO ask price:  {opp.no_ask:.4f}
Calculated edge (after fees): {opp.edge*100:.3f}%
Recommended shares to trade: {opp.recommended_shares}
Notes: {opp.notes}

Current paper account state:
  Balance: ${account['balance']:.2f} USDC
  Open positions: {account['open_positions']}
  Total P&L so far: ${account['total_pnl']:+.2f}

Is this a genuine risk-free arbitrage? Should we execute it?"""

    def _rule_based_fallback(self, opp: ArbOpportunity) -> dict:
        """Simple rule-based scoring when Claude API is not available."""
        confidence = min(0.95, opp.edge * 5)  # scale edge to confidence
        decision = "EXECUTE" if (
            (opp.edge >= 0.01 and opp.strategy == "INTRA") or
            (opp.edge >= 0.02 and opp.strategy == "STALE")
        ) else "SKIP"

        flags = []
        if opp.edge < 0.02:
            flags.append("thin_edge")
        if opp.strategy != "INTRA":
            flags.append("not_risk_free")

        return {
            "confidence": round(confidence, 3),
            "decision": decision,
            "reasoning": (
                f"Rule-based: {opp.strategy} edge={opp.edge*100:.2f}%. "
                f"{'Safe intra-market arb.' if opp.strategy == 'INTRA' else 'Needs manual review.'}"
            ),
            "risk_flags": flags,
        }

    def summarise_session(self, trades: list[dict], pnl: float) -> str:
        """Ask Claude for a session debrief."""
        if not self.is_available() or not trades:
            return f"Session ended. Total P&L: ${pnl:+.2f}"

        prompt = f"""Summarise this paper trading session on Polymarket arbitrage:
Trades executed: {len(trades)}
Total P&L: ${pnl:+.4f}
Recent trades: {json.dumps(trades[-5:], indent=2)}

Give a 3-bullet debrief: what worked, what to watch, suggested improvements."""

        try:
            msg = self.client.messages.create(
                model=MODEL,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text.strip()
        except Exception:
            return f"Session ended. Total P&L: ${pnl:+.2f}"
