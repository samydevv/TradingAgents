"""Unit tests for ConditionalLogic graph routing."""

import pytest
from unittest.mock import MagicMock
from tradingagents.graph.conditional_logic import ConditionalLogic


def _make_message(tool_calls=None):
    msg = MagicMock()
    msg.tool_calls = tool_calls or []
    return msg


def _analyst_state(tool_calls=None):
    return {"messages": [_make_message(tool_calls=tool_calls)]}


def _debate_state(count, current_response="Bull says"):
    return {
        "investment_debate_state": {
            "count": count,
            "current_response": current_response,
        }
    }


def _risk_state(count, latest_speaker="Aggressive"):
    return {
        "risk_debate_state": {
            "count": count,
            "latest_speaker": latest_speaker,
        }
    }


class TestAnalystRouting:
    def setup_method(self):
        self.cl = ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=1)

    def test_market_continues_with_tool_calls(self):
        state = _analyst_state(tool_calls=[MagicMock()])
        assert self.cl.should_continue_market(state) == "tools_market"

    def test_market_clears_without_tool_calls(self):
        state = _analyst_state()
        assert self.cl.should_continue_market(state) == "Msg Clear Market"

    def test_social_continues_with_tool_calls(self):
        state = _analyst_state(tool_calls=[MagicMock()])
        assert self.cl.should_continue_social(state) == "tools_social"

    def test_social_clears_without_tool_calls(self):
        state = _analyst_state()
        assert self.cl.should_continue_social(state) == "Msg Clear Social"

    def test_news_continues_with_tool_calls(self):
        state = _analyst_state(tool_calls=[MagicMock()])
        assert self.cl.should_continue_news(state) == "tools_news"

    def test_news_clears_without_tool_calls(self):
        state = _analyst_state()
        assert self.cl.should_continue_news(state) == "Msg Clear News"

    def test_fundamentals_continues_with_tool_calls(self):
        state = _analyst_state(tool_calls=[MagicMock()])
        assert self.cl.should_continue_fundamentals(state) == "tools_fundamentals"

    def test_fundamentals_clears_without_tool_calls(self):
        state = _analyst_state()
        assert self.cl.should_continue_fundamentals(state) == "Msg Clear Fundamentals"


class TestDebateTermination:
    def test_debate_terminates_at_limit(self):
        cl = ConditionalLogic(max_debate_rounds=2)
        state = _debate_state(count=4, current_response="Bull says X")
        assert cl.should_continue_debate(state) == "Research Manager"

    def test_debate_terminates_exactly_at_limit(self):
        cl = ConditionalLogic(max_debate_rounds=1)
        state = _debate_state(count=2, current_response="Bull says Y")
        assert cl.should_continue_debate(state) == "Research Manager"

    def test_debate_continues_below_limit_bull_turn(self):
        cl = ConditionalLogic(max_debate_rounds=3)
        state = _debate_state(count=1, current_response="Bull argues")
        assert cl.should_continue_debate(state) == "Bear Researcher"

    def test_debate_continues_below_limit_bear_turn(self):
        cl = ConditionalLogic(max_debate_rounds=3)
        state = _debate_state(count=1, current_response="Bear argues")
        assert cl.should_continue_debate(state) == "Bull Researcher"

    def test_single_round_terminates_at_two(self):
        cl = ConditionalLogic(max_debate_rounds=1)
        state = _debate_state(count=2)
        assert cl.should_continue_debate(state) == "Research Manager"

    def test_zero_rounds_terminates_immediately(self):
        cl = ConditionalLogic(max_debate_rounds=0)
        state = _debate_state(count=0)
        assert cl.should_continue_debate(state) == "Research Manager"


class TestRiskSequencing:
    def test_risk_terminates_at_limit(self):
        cl = ConditionalLogic(max_risk_discuss_rounds=1)
        state = _risk_state(count=3, latest_speaker="Aggressive")
        assert cl.should_continue_risk_analysis(state) == "Portfolio Manager"

    def test_risk_terminates_at_two_rounds(self):
        cl = ConditionalLogic(max_risk_discuss_rounds=2)
        state = _risk_state(count=6, latest_speaker="Neutral")
        assert cl.should_continue_risk_analysis(state) == "Portfolio Manager"

    def test_aggressive_routes_to_conservative(self):
        cl = ConditionalLogic(max_risk_discuss_rounds=3)
        state = _risk_state(count=1, latest_speaker="Aggressive Analyst")
        assert cl.should_continue_risk_analysis(state) == "Conservative Analyst"

    def test_conservative_routes_to_neutral(self):
        cl = ConditionalLogic(max_risk_discuss_rounds=3)
        state = _risk_state(count=2, latest_speaker="Conservative Analyst")
        assert cl.should_continue_risk_analysis(state) == "Neutral Analyst"

    def test_neutral_routes_to_aggressive(self):
        cl = ConditionalLogic(max_risk_discuss_rounds=3)
        state = _risk_state(count=1, latest_speaker="Neutral Analyst")
        assert cl.should_continue_risk_analysis(state) == "Aggressive Analyst"
