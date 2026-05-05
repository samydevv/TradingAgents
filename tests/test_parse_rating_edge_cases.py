"""Unit tests for parse_rating edge cases (BUG-04, BUG-05, BUG-06)."""

import pytest
from tradingagents.agents.utils.rating import parse_rating, RATINGS_5_TIER


class TestNullAndEmptyInput:
    def test_none_returns_default(self):
        assert parse_rating(None) == "Hold"

    def test_none_custom_default(self):
        assert parse_rating(None, default="Sell") == "Sell"

    def test_empty_string_returns_default(self):
        assert parse_rating("") == "Hold"

    def test_whitespace_only_returns_default(self):
        assert parse_rating("   \n\t  ") == "Hold"


class TestExplicitRatingLabel:
    def test_simple_rating_colon(self):
        assert parse_rating("Rating: Buy") == "Buy"

    def test_rating_with_hyphen(self):
        assert parse_rating("Rating - Sell") == "Sell"

    def test_rating_bold_markdown(self):
        assert parse_rating("**Rating: Hold**") == "Hold"

    def test_rating_bold_value(self):
        assert parse_rating("Rating: **Overweight**") == "Overweight"

    def test_rating_lowercase(self):
        assert parse_rating("rating: buy") == "Buy"

    def test_rating_mixed_case(self):
        assert parse_rating("RATING: SELL") == "Sell"

    def test_rating_with_numbering(self):
        assert parse_rating("1. Rating: Underweight") == "Underweight"

    def test_rating_in_multiline(self):
        text = "Some analysis here.\n\nRating: Buy\n\nMore text."
        assert parse_rating(text) == "Buy"

    def test_rating_all_five_tiers(self):
        for tier in RATINGS_5_TIER:
            assert parse_rating(f"Rating: {tier}") == tier


class TestFalsePositivePrevention:
    """The second-pass free scan was removed; prose should NOT match."""

    def test_prose_buy_no_label(self):
        text = "The analyst recommends to buy this stock based on fundamentals."
        assert parse_rating(text) == "Hold"

    def test_prose_sell_no_label(self):
        text = "Investors should sell their positions immediately."
        assert parse_rating(text) == "Hold"

    def test_prose_hold_no_label(self):
        text = "We suggest investors hold their current positions."
        assert parse_rating(text) == "Hold"

    def test_standalone_word_no_label(self):
        text = "Buy Buy Buy!"
        assert parse_rating(text) == "Hold"

    def test_partial_word_not_matched(self):
        text = "Rating: Buyers should proceed cautiously"
        # "Buyers" → starts with "Buy" but is not in _RATING_SET
        assert parse_rating(text) == "Hold"


class TestDefaultParameter:
    def test_custom_default_returned_when_no_label(self):
        assert parse_rating("No rating here", default="Sell") == "Sell"

    def test_default_not_used_when_label_found(self):
        assert parse_rating("Rating: Buy", default="Sell") == "Buy"
