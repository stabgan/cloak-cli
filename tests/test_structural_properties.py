"""Property-based tests for StructuralPerturber."""

import re

from hypothesis import given, settings
import hypothesis.strategies as st

from cloak.text.structural import StructuralPerturber, ALL_INVISIBLE, ZERO_WIDTH_CHARS


# ---------------------------------------------------------------------------
# Property 10: Structural perturbation round-trip
# **Validates: Requirements 7.2**
# ---------------------------------------------------------------------------

_ZW_SET = frozenset(ZERO_WIDTH_CHARS)

# Strategy: text that does not already contain zero-width chars the perturber
# inserts.  This lets us verify the round-trip by simply stripping those chars.
_safe_text = st.text(min_size=1, max_size=500).filter(
    lambda t: not any(c in _ZW_SET for c in t)
)


@given(text=_safe_text)
@settings(max_examples=200)
def test_round_trip_stripping_invisible(text: str) -> None:
    """Stripping all inserted zero-width chars from perturbed output yields the original text."""
    perturber = StructuralPerturber(seed=42)
    result, _ = perturber.perturb(text)
    # Strip only the chars the perturber actually inserts
    pattern = "[" + re.escape("".join(ZERO_WIDTH_CHARS)) + "]"
    stripped = re.sub(pattern, "", result)
    assert stripped == text
