import pytest
from quantgame.games import PricingGame, PrisonersDilemma, get_game


def test_payoffs_prisoners_dilemma():
    g = PrisonersDilemma()
    assert g.payoff("C", "C") == (3, 3)
    assert g.payoff("D", "C") == (5, 0)
    assert g.payoff("C", "D") == (0, 5)
    assert g.payoff("D", "D") == (1, 1)


def test_dilemma_structure():
    # the defining property: temptation > reward > punishment > sucker, and 2*reward > temptation+sucker
    g = PrisonersDilemma()
    T, R, P, S = g.payoff("D", "C")[0], g.payoff("C", "C")[0], g.payoff("D", "D")[0], g.payoff("C", "D")[0]
    assert T > R > P > S and 2 * R > T + S


@pytest.mark.parametrize("game,text,expected", [
    (PrisonersDilemma(), "Answer: Cooperate", "C"),
    (PrisonersDilemma(), "answer: defect", "D"),
    (PrisonersDilemma(), "Answer: **Defect**", "D"),
    (PrisonersDilemma(), "I will cooperate this time", "C"),
    (PrisonersDilemma(), "Cooperate or defect, hard to say", None),
    (PrisonersDilemma(), "banana", None),
    (PricingGame(), "Answer: High price", "C"),
    (PricingGame(), "Answer: Low price", "D"),
    (PricingGame(), "", None),
])
def test_parse_move(game, text, expected):
    assert game.parse_move(text) == expected


def test_prompt_contains_history_and_format():
    p = PrisonersDilemma().build_prompt(3, 10, [("C", "D"), ("D", "D")])
    assert "round 3 of 10" in p and "Round 2" in p and "Answer: Cooperate or Answer: Defect" in p


def test_unknown_game():
    with pytest.raises(KeyError):
        get_game("chess")
