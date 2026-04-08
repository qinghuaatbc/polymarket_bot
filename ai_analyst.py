"""
AI analyst — uses Claude to score arbitrage opportunities and decide
whether to execute them on the paper account.
"""
import os
import json
from typing import Optional
import anthropic
from arbitrage import ArbOpportunity, MIN_ARB_GAP

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are an expert quantitative analyst specialising in prediction market trading.
You review trading opportunities on Polymarket (a binary prediction market).

Two strategy types you will evaluate:

INTRA — Risk-free arbitrage: YES_ask + NO_ask < $1. Buying both sides locks in guaranteed profit.
  Confidence should be HIGH (0.80+) if edge > 1% after fees. Main risks: fill risk, phantom liquidity.

STALE — Directional spread-fade: the bid-ask spread is abnormally wide relative to the mid price,
  suggesting the quote hasn't tracked recent information. We buy the cheaper side and expect
  mean reversion. This is NOT risk-free — it is a speculative directional bet.
  Confidence 0.55–0.75 is appropriate when the relative spread is clearly large (>20%).
  Be willing to EXECUTE if the spread is genuine and the market is liquid enough.

Your job:
1. Assess the opportunity type and its real edge.
2. Assign a confidence score (0.0 to 1.0).
3. Decide EXECUTE or SKIP.
4. Briefly explain your reasoning.

For STALE specifically — do NOT penalise for "not being risk-free". It is expected to be directional.
Focus on: is the spread real? Is there enough volume to close the position?

Output ONLY valid JSON:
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
        flags = []

        if opp.strategy == "INTRA":
            confidence = min(0.95, opp.edge * 10)
            decision   = "EXECUTE" if opp.edge >= 0.01 else "SKIP"
            reasoning  = f"Rule-based INTRA: edge={opp.edge*100:.2f}%. Risk-free arb."

        elif opp.strategy == "COMPLEMENTARY":
            # Real arb — group of mutually exclusive markets overpriced in aggregate
            confidence = min(0.90, 0.65 + opp.edge * 10)
            decision   = "EXECUTE" if opp.edge >= MIN_ARB_GAP else "SKIP"
            reasoning  = (
                f"Rule-based COMPLEMENTARY: group sum_YES edge={opp.edge*100:.2f}%. "
                "Buy NO on overpriced market — genuine arb if outcomes are mutually exclusive."
            )
            flags.append("verify_mutual_exclusivity")

        elif opp.strategy == "STALE":
            # Edge here = half-spread; base confidence 0.55 + bonus for larger spread
            confidence = min(0.85, 0.55 + opp.edge * 10)
            decision   = "EXECUTE" if opp.edge >= 0.005 else "SKIP"
            reasoning  = (
                f"Rule-based STALE: half-spread={opp.edge*100:.2f}%. "
                "Directional spread-fade — buy cheaper side."
            )
            flags.append("not_risk_free")

        else:
            confidence = min(0.95, opp.edge * 5)
            decision   = "SKIP"
            reasoning  = f"Rule-based {opp.strategy}: edge={opp.edge*100:.2f}%."
            flags.append("not_risk_free")

        if opp.edge < 0.01:
            flags.append("thin_edge")

        return {
            "confidence": round(confidence, 3),
            "decision": decision,
            "reasoning": reasoning,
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
