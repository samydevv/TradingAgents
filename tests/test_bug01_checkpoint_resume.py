"""Unit tests for BUG-01: checkpoint resume passes None to LangGraph invoke."""
import pytest
from unittest.mock import MagicMock, patch, call


def _make_graph(checkpoint_enabled=True):
    """Build a TradingAgentsGraph with all heavy init mocked out."""
    with patch("tradingagents.graph.trading_graph.create_llm_client") as mock_llm, \
         patch("tradingagents.graph.trading_graph.GraphSetup") as mock_setup, \
         patch("tradingagents.graph.trading_graph.Propagator") as mock_prop, \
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
            "data_cache_dir": "/tmp/test_cache",
            "results_dir": "/tmp/test_results",
        }
        from tradingagents.graph.trading_graph import TradingAgentsGraph
        g = TradingAgentsGraph(config=config)
    return g


# Complete state dict that satisfies _log_state without KeyError.
_FULL_STATE = {
    "company_of_interest": "AAPL",
    "trade_date": "2024-01-15",
    "market_report": "",
    "sentiment_report": "",
    "news_report": "",
    "fundamentals_report": "",
    "investment_debate_state": {
        "bull_history": "",
        "bear_history": "",
        "history": "",
        "current_response": "",
        "judge_decision": "",
    },
    "trader_investment_plan": "",
    "risk_debate_state": {
        "aggressive_history": "",
        "conservative_history": "",
        "neutral_history": "",
        "history": "",
        "judge_decision": "",
    },
    "investment_plan": "",
    "final_trade_decision": "HOLD",
}


def test_resume_passes_none_to_invoke(tmp_path):
    """BUG-01: When a checkpoint exists, graph.invoke must receive None (not init_state)."""
    g = _make_graph(checkpoint_enabled=True)
    g.ticker = "AAPL"
    g.config["data_cache_dir"] = str(tmp_path)
    g.config["results_dir"] = str(tmp_path / "results")

    # Patch checkpoint_step to return a non-None value → resuming.
    with patch("tradingagents.graph.trading_graph.checkpoint_step", return_value=3) as mock_cp, \
         patch("tradingagents.graph.trading_graph.thread_id", return_value="abc123"), \
         patch("tradingagents.graph.trading_graph.clear_checkpoint"), \
         patch("tradingagents.graph.trading_graph.get_checkpointer"), \
         patch.object(g, "memory_log") as mock_ml, \
         patch.object(g, "propagator") as mock_prop, \
         patch.object(g, "signal_processor") as mock_sp:

        mock_ml.get_past_context.return_value = ""
        mock_ml.store_decision.return_value = None
        mock_prop.create_initial_state.return_value = {"initial": "state"}
        mock_prop.get_graph_args.return_value = {}
        mock_sp.process_signal.return_value = "HOLD"

        # Make graph.invoke return a complete state dict.
        g.graph = MagicMock()
        g.graph.invoke.return_value = dict(_FULL_STATE)

        g._run_graph("AAPL", "2024-01-15")

    # The first positional argument to invoke must be None (resume path).
    invoke_args = g.graph.invoke.call_args
    first_arg = invoke_args[0][0] if invoke_args[0] else invoke_args[1].get("input")
    assert first_arg is None, (
        f"Expected graph.invoke to be called with None on resume, got {first_arg!r}"
    )


def test_fresh_start_passes_initial_state(tmp_path):
    """BUG-01: When no checkpoint exists, graph.invoke receives the actual init_agent_state."""
    g = _make_graph(checkpoint_enabled=True)
    g.ticker = "AAPL"
    g.config["data_cache_dir"] = str(tmp_path)
    g.config["results_dir"] = str(tmp_path / "results")

    fake_initial_state = {"ticker": "AAPL", "trade_date": "2024-01-15"}

    with patch("tradingagents.graph.trading_graph.checkpoint_step", return_value=None), \
         patch("tradingagents.graph.trading_graph.thread_id", return_value="abc123"), \
         patch("tradingagents.graph.trading_graph.clear_checkpoint"), \
         patch("tradingagents.graph.trading_graph.get_checkpointer"), \
         patch.object(g, "memory_log") as mock_ml, \
         patch.object(g, "propagator") as mock_prop, \
         patch.object(g, "signal_processor") as mock_sp:

        mock_ml.get_past_context.return_value = ""
        mock_ml.store_decision.return_value = None
        mock_prop.create_initial_state.return_value = fake_initial_state
        mock_prop.get_graph_args.return_value = {}
        mock_sp.process_signal.return_value = "HOLD"

        g.graph = MagicMock()
        g.graph.invoke.return_value = dict(_FULL_STATE)

        g._run_graph("AAPL", "2024-01-15")

    invoke_args = g.graph.invoke.call_args
    first_arg = invoke_args[0][0] if invoke_args[0] else invoke_args[1].get("input")
    assert first_arg == fake_initial_state, (
        f"Expected graph.invoke to receive init_agent_state on fresh start, got {first_arg!r}"
    )


def test_checkpoint_disabled_always_uses_initial_state(tmp_path):
    """When checkpoint_enabled=False, graph.invoke always receives init_agent_state."""
    g = _make_graph(checkpoint_enabled=False)
    g.ticker = "AAPL"
    g.config["data_cache_dir"] = str(tmp_path)
    g.config["results_dir"] = str(tmp_path / "results")

    fake_initial_state = {"ticker": "AAPL", "trade_date": "2024-01-15"}

    with patch("tradingagents.graph.trading_graph.checkpoint_step") as mock_cp, \
         patch("tradingagents.graph.trading_graph.thread_id"), \
         patch("tradingagents.graph.trading_graph.clear_checkpoint"), \
         patch("tradingagents.graph.trading_graph.get_checkpointer"), \
         patch.object(g, "memory_log") as mock_ml, \
         patch.object(g, "propagator") as mock_prop, \
         patch.object(g, "signal_processor") as mock_sp:

        # Even if checkpoint_step would return a step, checkpoints are disabled.
        mock_cp.return_value = 5
        mock_ml.get_past_context.return_value = ""
        mock_ml.store_decision.return_value = None
        mock_prop.create_initial_state.return_value = fake_initial_state
        mock_prop.get_graph_args.return_value = {}
        mock_sp.process_signal.return_value = "HOLD"

        g.graph = MagicMock()
        g.graph.invoke.return_value = dict(_FULL_STATE)

        g._run_graph("AAPL", "2024-01-15")

    # checkpoint_step must NOT have been called (checkpoints disabled).
    mock_cp.assert_not_called()

    invoke_args = g.graph.invoke.call_args
    first_arg = invoke_args[0][0] if invoke_args[0] else invoke_args[1].get("input")
    assert first_arg == fake_initial_state, (
        f"Expected graph.invoke to receive init_agent_state when checkpoints disabled, "
        f"got {first_arg!r}"
    )
