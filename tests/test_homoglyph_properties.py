"""Property-based tests for HomoglyphInjector."""

from hypothesis import given, settings
import hypothesis.strategies as st

from cloak.text.homoglyph import HomoglyphInjector


# ---------------------------------------------------------------------------
# Property 5: Homoglyph character count preservation
# **Validates: Requirements 5.2**
# ---------------------------------------------------------------------------

@given(text=st.text(min_size=1, max_size=500))
@settings(max_examples=200)
def test_character_count_preserved(text: str) -> None:
    """For any non-empty string, homoglyph injection preserves character count."""
    injector = HomoglyphInjector(density=0.10, seed=42)
    result, _ = injector.inject(text)
    assert len(result) == len(text)


# ---------------------------------------------------------------------------
# Property 6: Homoglyph non-Latin character invariance
# **Validates: Requirements 5.5**
# ---------------------------------------------------------------------------

@given(
    text=st.text(
        alphabet=st.characters(categories=("Lo",)),
        min_size=1,
        max_size=200,
    )
)
@settings(max_examples=200)
def test_non_latin_chars_unchanged(text: str) -> None:
    """Non-Latin characters (CJK, Arabic, etc.) are never modified."""
    injector = HomoglyphInjector(density=0.15, seed=42)
    result, count = injector.inject(text)
    assert result == text
    assert count == 0


# ---------------------------------------------------------------------------
# Property 7: Homoglyph density within tolerance
# **Validates: Requirements 5.3, 5.4**
# ---------------------------------------------------------------------------

@given(text=st.text(alphabet="aeopcy", min_size=50, max_size=500))
@settings(max_examples=200)
def test_density_within_tolerance(text: str) -> None:
    """Replacement count is within tolerance of expected density."""
    density = 0.10
    injector = HomoglyphInjector(density=density, seed=42)
    result, count = injector.inject(text)
    replaceable = sum(1 for c in text if c in injector._confusable_map)
    if replaceable > 0:
        expected = density * replaceable
        # Allow wide tolerance due to per-paragraph variation and rounding
        assert count <= expected * 1.5 + 2
        assert count >= expected * 0.3 - 2 or replaceable < 5
