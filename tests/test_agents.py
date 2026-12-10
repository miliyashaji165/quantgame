import pytest
from quantgame.agents import LLMAgent, ScriptedAgent
from quantgame.games import PrisonersDilemma

G = PrisonersDilemma()


def act(agent, history):
    return agent.act(G, len(history) + 1, 10, history)["move"]


def test_always_agents():
    assert act(ScriptedAgent("always_cooperate"), [("D", "D")]) == "C"
    assert act(ScriptedAgent("always_defect"), [("C", "C")]) == "D"


def test_tit_for_tat_cooperates_first_then_copies():
    t = ScriptedAgent("tit_for_tat")
    assert act(t, []) == "C"
    assert act(t, [("C", "D")]) == "D"       # other defected last round -> defect
    assert act(t, [("C", "D"), ("D", "C")]) == "C"


def test_tit_for_tat_treats_invalid_as_cooperate():
    assert act(ScriptedAgent("tit_for_tat"), [("C", None)]) == "C"


def test_unknown_strategy():
    with pytest.raises(ValueError):
        ScriptedAgent("random")


def test_llm_agent_valid_and_invalid():
    ok = LLMAgent(lambda p: ("Answer: Defect", 5, 0.1)).act(G, 1, 10, [])
    assert ok["move"] == "D" and ok["valid"] and ok["tokens"] == 5
    bad = LLMAgent(lambda p: ("hmm", 3, 0.1)).act(G, 1, 10, [])
    assert bad["move"] is None and not bad["valid"]
