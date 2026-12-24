"""Adaptive context budget + token accounting that never mixes measured and estimated counts."""


def adaptive_budget_chars(model_ctx_tokens, pending_steps, fixed_prompt_chars,
                          reserve_output_tokens=1024, chars_per_token=4,
                          floor=800, share=0.5):
    """Characters of memory context to allow. Uses `share` of the room the prompt leaves,
    never less than `floor`, and grows a little with the number of unfinished steps."""
    room = (model_ctx_tokens - reserve_output_tokens) * chars_per_token - fixed_prompt_chars
    base = int(max(room, 0) * share)
    return max(floor, min(base, floor + 150 * max(pending_steps, 0) + 1200))


def count_tokens(text, provider_reported=None):
    """Return (tokens, provenance). Provider numbers win; otherwise a labelled estimate."""
    if provider_reported is not None:
        return int(provider_reported), "provider_reported"
    return max(1, len(str(text)) // 4), "estimated"


# Share of the base budget each tier allows.
TIER_SCALE = {0: 1.0, 1: 0.7, 2: 0.45}


def context_tier(failures, replans, pressure=0.0):
    """(tier, reason). failures: rejected attempts on this step. pressure: share of a token
    budget already used (0 if there is none). The idea of tightening context under pressure
    follows agent/context.py in github.com/d4rk3stV0id/AdaLongHorizon; the triggers differ."""
    for tier, f, r, p in ((2, 2, 2, 0.75), (1, 1, 1, 0.50)):
        why = [name for name, hit in (("failed_attempts", failures >= f),
                                      ("replans", replans >= r),
                                      ("token_pressure", pressure >= p)) if hit]
        if why:
            return tier, "+".join(why)
    return 0, "no_pressure"


class TieredBudget:
    """budget_fn for MemoryHook: a smaller memory section when the run is struggling."""

    def __init__(self, base_chars=1200, token_limit=0):
        self.base, self.last = base_chars, None
        self.token_limit = token_limit           # token budget for the run, 0 = none
        self.tokens_used = None                  # callable set by the agent

    def __call__(self, contract, step, state):
        replans = len(state.get("replans", [])) + sum(
            1 for e in state.get("llm_replans", []) if e.get("applied"))
        pressure = (self.tokens_used() / self.token_limit
                    if self.token_limit > 0 and self.tokens_used else 0.0)
        tier, reason = context_tier(contract.get("attempt", 1) - 1, replans, pressure)
        self.last = {"tier": tier, "reason": reason}
        return int(self.base * TIER_SCALE[tier])
