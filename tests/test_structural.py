"""Unit tests for StructuralPerturber."""

from cloak.text.structural import StructuralPerturber, ZERO_WIDTH_CHARS


def test_hello_world_inserts_at_word_boundary() -> None:
    """With 'hello world', zero-width chars are inserted at the word boundary."""
    perturber = StructuralPerturber(seed=42)
    result, count = perturber.perturb("hello world")
    # "hello world" has one word boundary (after the space, before 'w')
    assert count == 1
    # The inserted char should be a zero-width char
    # Original: h e l l o   w o r l d  (indices 0-10)
    # Boundary at index 6 (before 'w'), so result[6] should be a zero-width char
    assert result[6] in ZERO_WIDTH_CHARS
    # The rest of the text should be intact
    assert result[:6] == "hello "
    assert result[7:] == "world"


def test_deterministic_same_seed() -> None:
    """Same seed produces identical output twice."""
    text = "The quick brown fox jumps over the lazy dog"
    r1, c1 = StructuralPerturber(seed=99).perturb(text)
    r2, c2 = StructuralPerturber(seed=99).perturb(text)
    assert r1 == r2
    assert c1 == c2


def test_empty_string() -> None:
    """Empty string returns ('', 0)."""
    perturber = StructuralPerturber(seed=42)
    result, count = perturber.perturb("")
    assert result == ""
    assert count == 0


def test_chars_inserted_positive_for_nontrivial_text() -> None:
    """Non-trivial text with word boundaries should have chars_inserted > 0."""
    perturber = StructuralPerturber(seed=42)
    result, count = perturber.perturb("hello world foo bar")
    assert count > 0
    assert len(result) > len("hello world foo bar")
