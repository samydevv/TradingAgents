"""Unit tests for BUG-06 (None response guard) and ERR-01 (LLM retry logic)."""
import pytest
from unittest.mock import MagicMock, patch, call
from tradingagents.agents.utils.structured import invoke_structured_or_freetext, _is_retryable


# ---------------------------------------------------------------------------
# _is_retryable
# ---------------------------------------------------------------------------

def test_rate_limit_is_retryable():
    assert _is_retryable(Exception("rate limit exceeded")) is True


def test_429_is_retryable():
    assert _is_retryable(Exception("HTTP 429 Too Many Requests")) is True


def test_503_is_retryable():
    assert _is_retryable(Exception("503 overloaded")) is True


def test_auth_not_retryable():
    assert _is_retryable(Exception("api key invalid")) is False


def test_401_not_retryable():
    assert _is_retryable(Exception("401 Unauthorized")) is False


# ---------------------------------------------------------------------------
# BUG-06: None content guard
# ---------------------------------------------------------------------------

def test_none_content_returns_empty_string():
    """When LLM returns content=None the result must be '' not None."""
    plain_llm = MagicMock()
    plain_llm.invoke.return_value = MagicMock(content=None)

    result = invoke_structured_or_freetext(
        None, plain_llm, "some prompt", lambda x: x, "TestAgent"
    )
    assert result == "", f"Expected '' for None content, got {result!r}"


# ---------------------------------------------------------------------------
# ERR-01: Retry behaviour
# ---------------------------------------------------------------------------

def test_retries_on_rate_limit():
    """A rate-limit error should be retried; success on 3rd attempt is returned."""
    plain_llm = MagicMock()
    plain_llm.invoke.side_effect = [
        Exception("rate limit 429"),
        Exception("rate limit 429"),
        MagicMock(content="success"),
    ]

    with patch("time.sleep"):
        result = invoke_structured_or_freetext(
            None, plain_llm, "prompt", lambda x: x, "TestAgent"
        )

    assert result == "success"
    assert plain_llm.invoke.call_count == 3


def test_no_retry_on_auth_error():
    """An auth error must NOT be retried — it should propagate immediately."""
    plain_llm = MagicMock()
    plain_llm.invoke.side_effect = Exception("401 authentication failed")

    with patch("time.sleep") as mock_sleep:
        with pytest.raises(RuntimeError, match="free-text fallback failed"):
            invoke_structured_or_freetext(
                None, plain_llm, "prompt", lambda x: x, "TestAgent"
            )

    # Called once, no retry.
    assert plain_llm.invoke.call_count == 1
    mock_sleep.assert_not_called()


def test_raises_after_all_retries_exhausted():
    """After _MAX_RETRIES attempts all failing, a RuntimeError must be raised."""
    plain_llm = MagicMock()
    plain_llm.invoke.side_effect = Exception("503 overloaded")

    with patch("time.sleep"):
        with pytest.raises(RuntimeError, match="free-text fallback failed"):
            invoke_structured_or_freetext(
                None, plain_llm, "prompt", lambda x: x, "TestAgent"
            )

    assert plain_llm.invoke.call_count == 3  # _MAX_RETRIES
