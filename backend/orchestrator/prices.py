"""What tokens cost on Gemini's paid tier, for the admin page's estimate.

Google's price list, read 2026-12-25 (https://ai.google.dev/gemini-api/docs/pricing).
Add a model here before using it, or the page shows no cost for it."""

from __future__ import annotations

# US dollars for a million tokens: sent, sent but cached, and answered (thinking too).
_PER_MILLION = {
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
}


def cost_usd(model: str, tokens_in: int, tokens_cached: int, tokens_out: int) -> float | None:
    """The price of these tokens (cached ones are part of `tokens_in`), or None
    if the model's price is not known."""
    price = _PER_MILLION.get(model.removeprefix("models/"))
    if price is None:
        return None
    sent, cached, answered = price
    return ((tokens_in - tokens_cached) * sent + tokens_cached * cached
            + tokens_out * answered) / 1_000_000
