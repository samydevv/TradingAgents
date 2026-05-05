"""Shared 5-tier rating vocabulary and a deterministic heuristic parser.

The same five-tier scale (Buy, Overweight, Hold, Underweight, Sell) is used by:
- The Research Manager (investment plan recommendation)
- The Portfolio Manager (final position decision)
- The signal processor (rating extracted for downstream consumers)
- The memory log (rating tag stored alongside each decision entry)

Centralising it here avoids drift between those call sites.
"""

from __future__ import annotations

import logging
import re
from typing import Tuple

logger = logging.getLogger(__name__)

# Canonical, ordered 5-tier scale (most bullish to most bearish).
RATINGS_5_TIER: Tuple[str, ...] = (
    "Buy", "Overweight", "Hold", "Underweight", "Sell",
)

_RATING_SET = {r.lower() for r in RATINGS_5_TIER}

# Anchored per-line match: optional numbering/bold, then "Rating:", then the word.
# Prevents false positives from prose like "a buy rating on the stock".
_RATING_LABEL_RE = re.compile(
    r"^\s*(?:\d+\.\s*)?(?:\*{1,2})?\s*rating\s*(?:\*{1,2})?\s*[:\-]\s*(?:\*{1,2})?\s*(\w+)",
    re.MULTILINE | re.IGNORECASE,
)


def parse_rating(text: str, default: str = "Hold") -> str:
    """Heuristically extract a 5-tier rating from an explicit 'Rating: X' label.

    Returns a Title-cased rating string, or ``default`` if no label is found.
    """
    if not text:
        return default

    m = _RATING_LABEL_RE.search(text)
    if m and m.group(1).lower() in _RATING_SET:
        return m.group(1).capitalize()

    logger.warning("parse_rating: no explicit Rating label found; returning default %r", default)
    return default
