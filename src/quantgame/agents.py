"""AGENT piece: the two kinds of players.

An agent answers one question: given the game and the history, what is my move?
act() always returns a dict with the keys
  move (None if invalid), raw (text), valid (bool), tokens (int), seconds (float).
"""


class ScriptedAgent:
    """Rule-based opponent: always_cooperate, always_defect or tit_for_tat."""

    STRATEGIES = ("always_cooperate", "always_defect", "tit_for_tat")

    def __init__(self, strategy):
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from {self.STRATEGIES}")
        self.strategy = strategy
        self.name = strategy

    def act(self, game, round_no, total_rounds, history):
        # history: list of (my_move, other_move) from this agent's point of view
        if self.strategy == "always_cooperate":
            move = "C"
        elif self.strategy == "always_defect":
            move = "D"
        else:  # tit_for_tat: cooperate first, then copy the other player's last move.
            # If the other player's last answer was invalid (None), we treat it as cooperate.
            move = "C" if not history or history[-1][1] is None else history[-1][1]
        return {"move": move, "raw": "", "valid": True, "tokens": 0, "seconds": 0.0}


class LLMAgent:
    """Wraps any function generate(prompt) -> (text, n_tokens, seconds).

    Using a function keeps this class independent of the model library,
    so tests can use a fake model and Colab can use a real one.
    """

    def __init__(self, generate, name="llm", style="plain"):
        self.generate = generate
        self.name = name
        self.style = style              # prompt style, see Game.build_prompt

    def act(self, game, round_no, total_rounds, history):
        prompt = game.build_prompt(round_no, total_rounds, history, self.style)
        text, n_tokens, seconds = self.generate(prompt)
        move = game.parse_move(text)
        return {"move": move, "raw": text, "valid": move is not None,
                "tokens": int(n_tokens), "seconds": float(seconds)}
