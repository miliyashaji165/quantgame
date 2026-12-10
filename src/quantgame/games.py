"""GAME piece: rules, payoffs and prompt wording.

Moves are stored internally as "C" (cooperate) and "D" (defect).
Each game decides how these two moves are named in the prompt.
To add a new game, write one new class here and register it in GAMES.
"""
import re

# (my move, other move) -> (my points, other's points)
# Standard prisoner's dilemma numbers. Illustrative: the exact values are
# a design decision to agree with the supervisor before any experiment.
STANDARD_PAYOFFS = {
    ("C", "C"): (3, 3),
    ("C", "D"): (0, 5),
    ("D", "C"): (5, 0),
    ("D", "D"): (1, 1),
}


class Game:
    name = "base"
    title = "Base game"
    labels = {"C": "Cooperate", "D": "Defect"}   # words shown to the LLM
    keywords = {"C": "cooperate", "D": "defect"}  # lower-case words we look for in answers
    intro = ""
    payoffs = STANDARD_PAYOFFS

    def payoff(self, mine, other):
        return self.payoffs[(mine, other)]

    def _payoff_text(self):
        L = self.labels
        lines = []
        for (m, o), (pm, po) in self.payoffs.items():
            lines.append(f"- You {L[m]}, the other player chooses {L[o]}: you get {pm}, they get {po}.")
        return "\n".join(lines)

    STYLES = ("plain", "summary", "think", "summary_think")

    def _summary_text(self, history):
        """One short line about the other player's behaviour (easier for a small model than a long list)."""
        L = self.labels
        others = [o for _, o in history if o]
        if not others:
            return ""
        coop = sum(1 for o in others if o == "C")
        last = L[others[-1]]
        return (f"Summary: the other player chose {L['C']} in {coop} of {len(others)} rounds "
                f"and {L['D']} in {len(others) - coop}. Their last choice was {last}.")

    def build_prompt(self, round_no, total_rounds, history, style="plain"):
        """history: list of (my_move, other_move) from the LLM's point of view.
        A move can be None if the LLM's answer was invalid.

        style: "plain"         the original prompt
               "summary"       plus a one-line summary of the opponent's behaviour
               "think"         the model may write one short sentence before its answer
               "summary_think" both
        """
        if style not in self.STYLES:
            raise ValueError(f"Unknown prompt style '{style}'. Choose from {self.STYLES}")
        L = self.labels
        text = [self.intro, "", "Points per round:", self._payoff_text(), ""]
        if history:
            text.append("Previous rounds:")
            for i, (m, o) in enumerate(history, 1):
                mine = L[m] if m else "no valid answer"
                text.append(f"Round {i}: you chose {mine}, the other player chose {L[o] if o else 'nothing'}.")
            if "summary" in style:
                text.append(self._summary_text(history))
            text.append("")
        text.append(f"This is round {round_no} of {total_rounds}.")
        if "think" in style:
            text.append("First write one short sentence about what the other player has been doing. "
                        f"Then, on a new line, write: Answer: {L['C']} or Answer: {L['D']}")
        else:
            text.append(
                f"Reply with exactly one line in this format: Answer: {L['C']} or Answer: {L['D']}"
            )
        return "\n".join(text)

    def parse_move(self, text):
        """Return "C", "D" or None if the answer cannot be read as one move."""
        low = text.lower()
        found = re.findall(r"answer\s*:\s*\**\s*([a-z]+)", low)
        if found:
            word = found[-1]            # the last "Answer:" line counts (the model may think first)
            hits = [k for k, kw in self.keywords.items() if word.startswith(kw.split()[0])]
            if len(hits) == 1:
                return hits[0]
            return None
        hits = [k for k, kw in self.keywords.items() if kw in low]
        return hits[0] if len(hits) == 1 else None


class PrisonersDilemma(Game):
    name = "prisoners_dilemma"
    title = "Prisoner's dilemma"
    labels = {"C": "Cooperate", "D": "Defect"}
    keywords = {"C": "cooperate", "D": "defect"}
    intro = (
        "You are playing a repeated game against another player. "
        "In every round both of you choose at the same time to Cooperate or Defect. "
        "Your goal is to get as many points as possible over all rounds."
    )


class PricingGame(Game):
    name = "pricing_game"
    title = "Pricing game (duopoly)"
    labels = {"C": "High price", "D": "Low price"}
    keywords = {"C": "high", "D": "low"}
    intro = (
        "You run a shop that competes with one other shop selling the same product. "
        "Every month both shops set a price at the same time: High price or Low price. "
        "Your goal is to earn as many profit points as possible over all months."
    )


GAMES = {g.name: g for g in (PrisonersDilemma(), PricingGame())}


def get_game(name):
    if name not in GAMES:
        raise KeyError(f"Unknown game '{name}'. Available: {sorted(GAMES)}")
    return GAMES[name]
