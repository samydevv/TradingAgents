"""Unit tests for SEC-01: _safe_date_component path traversal prevention."""
import re
import pytest
from tradingagents.graph.trading_graph import _safe_date_component


def test_valid_date_passes_through():
    """A standard YYYY-MM-DD date must be returned unchanged."""
    assert _safe_date_component("2024-01-15") == "2024-01-15"


def test_path_traversal_sanitized():
    """Path traversal sequences must be stripped."""
    result = _safe_date_component("../../../etc/passwd")
    # Must not contain slashes or dots (the original traversal chars).
    assert "/" not in result
    assert "\\" not in result
    assert ".." not in result
    # Must not be the original dangerous string.
    assert result != "../../../etc/passwd"
    # Result should only contain safe characters.
    assert re.fullmatch(r"[0-9\-_]*", result), f"Unsafe chars in: {result!r}"


def test_script_injection_sanitized():
    """Shell metacharacters must be stripped from date strings."""
    result = _safe_date_component("2024-01-15; rm -rf /")
    assert ";" not in result
    assert " " not in result
    assert "/" not in result
    # The numeric date portion should survive.
    assert "20240115" in result or "2024" in result or result.startswith("2024")


def test_null_bytes_sanitized():
    """Null bytes embedded in the value must not appear in the result."""
    result = _safe_date_component("2024\x00malicious")
    assert "\x00" not in result
    # Only safe characters remain.
    assert re.fullmatch(r"[0-9\-_]*", result), f"Unsafe chars in: {result!r}"


def test_all_valid_formats():
    """A selection of valid YYYY-MM-DD dates all pass through unchanged."""
    valid_dates = [
        "2020-01-01",
        "1999-12-31",
        "2024-06-15",
        "2000-02-29",
        "2099-11-30",
    ]
    for d in valid_dates:
        assert _safe_date_component(d) == d, f"Valid date was mutated: {d!r}"


def test_invalid_date_still_safe():
    """A semantically invalid date string must still produce a path-safe result."""
    result = _safe_date_component("not-a-date")
    # Must only contain characters safe for a filesystem path.
    assert re.fullmatch(r"[0-9\-_]*", result), (
        f"Result contains unsafe characters: {result!r}"
    )
