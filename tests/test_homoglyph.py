"""Unit tests for HomoglyphInjector."""

from cloak.text.homoglyph import CONFUSABLE_MAP, HomoglyphInjector


def test_known_string_fixed_seed() -> None:
    """With a known string and fixed seed, verify specific chars are replaced."""
    injector = HomoglyphInjector(density=0.50, seed=123)
    result, count = injector.inject("apple")
    # "apple" has replaceable chars: a(0), p(1), p(2), e(4)  — 4 replaceable
    # At density 0.50, expect ~2 replacements
    assert count > 0
    assert len(result) == len("apple")
    # Verify at least one character differs from original
    assert result != "apple"
    # Verify replaced chars are valid confusables
    for i, (orig, new) in enumerate(zip("apple", result)):
        if orig != new:
            assert orig in CONFUSABLE_MAP
            assert new in CONFUSABLE_MAP[orig]


def test_empty_string() -> None:
    """Empty string returns ('', 0)."""
    injector = HomoglyphInjector(density=0.10, seed=42)
    result, count = injector.inject("")
    assert result == ""
    assert count == 0


def test_all_cjk_text_unchanged() -> None:
    """All-CJK text returns unchanged with 0 replacements."""
    injector = HomoglyphInjector(density=0.15, seed=42)
    text = "日本語テスト"
    result, count = injector.inject(text)
    assert result == text
    assert count == 0


def test_deterministic_same_seed() -> None:
    """Same seed produces identical output twice."""
    text = "The quick brown fox jumps over the lazy dog"
    result1, count1 = HomoglyphInjector(density=0.10, seed=99).inject(text)
    result2, count2 = HomoglyphInjector(density=0.10, seed=99).inject(text)
    assert result1 == result2
    assert count1 == count2


def test_no_position_replaced_more_than_once() -> None:
    """Each position is replaced at most once (no double-replacement)."""
    text = "aaa eee ooo ppp ccc"
    injector = HomoglyphInjector(density=0.80, seed=42)
    result, count = injector.inject(text)
    # Every replaced char should be a single confusable, not a confusable of a confusable
    for i, (orig, new) in enumerate(zip(text, result)):
        if orig != new:
            # The replacement must come from the original char's confusable list
            assert orig in CONFUSABLE_MAP
            assert new in CONFUSABLE_MAP[orig]
