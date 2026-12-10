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


def test_prompt_styles():
    h = [("C", "D"), ("C", "D"), ("D", "D")]
    g = PrisonersDilemma()
    plain = g.build_prompt(4, 10, h)
    assert plain == g.build_prompt(4, 10, h, "plain")          # plain is the default
    assert "Summary:" not in plain
    s = g.build_prompt(4, 10, h, "summary")
    assert "Summary: the other player chose Cooperate in 0 of 3 rounds and Defect in 3." in s
    assert "Their last choice was Defect." in s
    t = g.build_prompt(4, 10, h, "think")
    assert "First write one short sentence" in t and "exactly one line" not in t
    assert "Summary:" in g.build_prompt(4, 10, h, "summary_think")


def test_unknown_prompt_style():
    with pytest.raises(ValueError):
        PrisonersDilemma().build_prompt(1, 10, [], "poetic")


def test_parse_uses_last_answer_line():
    g = PrisonersDilemma()
    text = "The other player always defects, so I should not say Answer: Cooperate.\nAnswer: Defect"
    assert g.parse_move(text) == "D"
