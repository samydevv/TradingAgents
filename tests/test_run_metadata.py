"""Tests for STATS-01 (run metadata persistence) and ERR-03 (.get() defaults on partial state)."""
import json
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path


def _make_graph(tmp_path, checkpoint_enabled=False):
    """Build a TradingAgentsGraph with all heavy dependencies mocked out."""
    with patch("tradingagents.graph.trading_graph.create_llm_client") as mock_llm, \
         patch("tradingagents.graph.trading_graph.GraphSetup") as mock_setup, \
         patch("tradingagents.graph.trading_graph.Propagator"), \
         patch("tradingagents.graph.trading_graph.Reflector"), \
         patch("tradingagents.graph.trading_graph.SignalProcessor"), \
         patch("tradingagents.graph.trading_graph.TradingMemoryLog"), \
         patch("tradingagents.graph.trading_graph.set_config"), \
         patch("os.makedirs"):

        mock_llm.return_value.get_llm.return_value = MagicMock()
        mock_setup.return_value.setup_graph.return_value.compile.return_value = MagicMock()

        config = {
            "llm_provider": "openai",
            "deep_think_llm": "gpt-4",
            "quick_think_llm": "gpt-4",
            "max_debate_rounds": 1,
            "max_risk_discuss_rounds": 1,
            "checkpoint_enabled": checkpoint_enabled,
            "data_cache_dir": str(tmp_path / "cache"),
            "results_dir": str(tmp_path / "results"),
        }
        from tradingagents.graph.trading_graph import TradingAgentsGraph
        g = TradingAgentsGraph(config=config)
    return g


_COMPLETE_STATE = {
    "company_of_interest": "AAPL",
    "trade_date": "2024-01-15",
    "market_report": "Market is bullish.",
    "sentiment_report": "Positive sentiment.",
    "news_report": "No major news.",
    "fundamentals_report": "Strong fundamentals.",
    "investment_debate_state": {
        "bull_history": "Bull argues...",
        "bear_history": "Bear argues...",
        "history": "Full history.",
        "current_response": "Latest exchange.",
        "judge_decision": "BUY",
    },
    "trader_investment_plan": "Buy 100 shares.",
    "risk_debate_state": {
        "aggressive_history": "Aggressive: go all in.",
        "conservative_history": "Conservative: wait.",
        "neutral_history": "Neutral: balance.",
        "history": "Risk history.",
        "judge_decision": "MODERATE",
    },
    "investment_plan": "Diversified plan.",
    "final_trade_decision": "BUY",
}


# ---------------------------------------------------------------------------
# STATS-01: run metadata is written to disk
# ---------------------------------------------------------------------------

def test_run_metadata_written(tmp_path):
    """_log_state must write a run_metadata_<date>.json file with required keys."""
    g = _make_graph(tmp_path)
    g.ticker = "AAPL"

    g._log_state("2024-01-15", dict(_COMPLETE_STATE))

    results_dir = Path(g.config["results_dir"])
    meta_files = list(results_dir.rglob("run_metadata_2024-01-15.json"))
    assert meta_files, "run_metadata_2024-01-15.json was not written"

    with open(meta_files[0]) as f:
        meta = json.load(f)

    for key in ("ticker", "trade_date", "rating", "provider", "timestamp"):
        assert key in meta, f"Missing key {key!r} in run metadata"

    assert meta["ticker"] == "AAPL"
    assert meta["trade_date"] == "2024-01-15"
    assert meta["provider"] == "openai"


# ---------------------------------------------------------------------------
# ERR-03: partial / empty state does not raise KeyError
# ---------------------------------------------------------------------------

def test_partial_state_no_keyerror(tmp_path):
    """_log_state with a completely empty dict must not raise KeyError."""
    g = _make_graph(tmp_path)
    g.ticker = "AAPL"

    # Should complete without raising.
    g._log_state("2024-01-15", {})


def test_none_nested_state_no_keyerror(tmp_path):
    """_log_state with None for nested sub-states must not raise KeyError or AttributeError."""
    g = _make_graph(tmp_path)
    g.ticker = "AAPL"

    state = {
        "investment_debate_state": None,
        "risk_debate_state": None,
    }
    # Should complete without raising.
    g._log_state("2024-01-15", state)
