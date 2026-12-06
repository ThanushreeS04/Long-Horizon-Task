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
