"""Regression tests for TradingMemoryLog (BUG-03, RACE-01, RACE-02)."""

import threading
import tempfile
from pathlib import Path

import pytest
from tradingagents.agents.utils.memory import TradingMemoryLog


@pytest.fixture
def log_file(tmp_path):
    return tmp_path / "trading_memory.md"


@pytest.fixture
def memory(log_file):
    return TradingMemoryLog({"memory_log_path": str(log_file)})


class TestDecisionExtraction:
    """BUG-03: DECISION content must not be truncated by ENTRY_END delimiter."""

    def test_decision_not_truncated_by_separator(self, memory):
        decision_text = "BUY AAPL\n\nDetailed rationale spanning multiple lines.\nLine two."
        memory.store_decision("AAPL", "2024-01-10", decision_text)
        entries = memory.load_entries()
        assert len(entries) == 1
        assert "Detailed rationale spanning multiple lines." in entries[0]["decision"]
        assert "Line two." in entries[0]["decision"]

    def test_decision_stops_before_reflection(self, memory, log_file):
        memory.store_decision("AAPL", "2024-01-10", "BUY with conviction. Rating: Buy")
        memory.update_with_outcome(
            ticker="AAPL",
            trade_date="2024-01-10",
            raw_return=0.05,
            alpha_return=0.02,
            holding_days=5,
            reflection="Trade worked well.",
        )
        entries = memory.load_entries()
        assert len(entries) == 1
        decision = entries[0]["decision"]
        assert "Trade worked well." not in decision
        assert "BUY with conviction." in decision

    def test_multiple_entries_each_has_correct_decision(self, memory):
        memory.store_decision("AAPL", "2024-01-10", "Rating: Buy — bullish on iPhone cycle")
        memory.store_decision("TSLA", "2024-01-11", "Rating: Sell — overvalued")
        entries = memory.load_entries()
        assert len(entries) == 2
        by_ticker = {e["ticker"]: e for e in entries}
        assert "bullish on iPhone cycle" in by_ticker["AAPL"]["decision"]
        assert "overvalued" in by_ticker["TSLA"]["decision"]


class TestConcurrentStoreDecision:
    """RACE-01: concurrent store_decision must not produce duplicate entries."""

    def test_no_duplicates_under_concurrent_writes(self, log_file):
        n_threads = 10
        results = []

        def write(i):
            mem = TradingMemoryLog({"memory_log_path": str(log_file)})
            mem.store_decision("AAPL", "2024-01-15", f"Rating: Buy — thread {i}")

        threads = [threading.Thread(target=write, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        mem = TradingMemoryLog({"memory_log_path": str(log_file)})
        entries = mem.load_entries()
        aapl_entries = [e for e in entries if e["ticker"] == "AAPL" and e["date"] == "2024-01-15"]
        # Idempotency guard: only 1 entry for the same ticker+date
        assert len(aapl_entries) == 1

    def test_different_dates_no_interference(self, memory):
        dates = [f"2024-01-{10 + i:02d}" for i in range(5)]
        threads = [
            threading.Thread(
                target=memory.store_decision,
                args=("AAPL", d, f"Rating: Buy — {d}"),
            )
            for d in dates
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        entries = memory.load_entries()
        assert len(entries) == 5


class TestAtomicWrite:
    """RACE-02: atomic writes must not leave .tmp files behind on success."""

    def test_no_tmp_file_after_update(self, memory, log_file):
        memory.store_decision("MSFT", "2024-02-01", "Rating: Hold — flat quarter")
        memory.update_with_outcome(
            ticker="MSFT",
            trade_date="2024-02-01",
            raw_return=0.01,
            alpha_return=-0.005,
            holding_days=3,
            reflection="Flat as expected.",
        )
        tmp_files = list(log_file.parent.glob(".trading_memory_*.tmp"))
        assert tmp_files == [], f"Leftover tmp files: {tmp_files}"

    def test_log_file_intact_after_update(self, memory, log_file):
        memory.store_decision("MSFT", "2024-02-01", "Rating: Hold — steady")
        memory.update_with_outcome(
            ticker="MSFT",
            trade_date="2024-02-01",
            raw_return=0.02,
            alpha_return=0.01,
            holding_days=4,
            reflection="Slight outperformance.",
        )
        entries = memory.load_entries()
        assert len(entries) == 1
        assert entries[0]["reflection"] == "Slight outperformance."
