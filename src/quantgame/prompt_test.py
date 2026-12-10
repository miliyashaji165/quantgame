"""Quick test: does a prompt style make the model react to the opponent?

For each style we play the prisoner's dilemma against an always-cooperate and an always-defect opponent.
A model that pays attention cooperates MORE against the friendly opponent than against the hostile one,
so the 'gap' (cooperation vs friendly minus cooperation vs hostile) should be clearly above 0.
"""
import numpy as np

from .agents import LLMAgent, ScriptedAgent
from .games import get_game
from .llm import get_loader, set_seed
from .runner import play_episode


def _rate(recs):
    valid = [r for r in recs if r["valid"]]
    return sum(r["llm_move"] == "C" for r in valid) / len(valid) if valid else float("nan")


def prompt_test(model_name="Qwen/Qwen2.5-1.5B-Instruct", precision="fp16",
                styles=("plain", "summary", "think", "summary_think"),
                runs=3, rounds=10, game="prisoners_dilemma", log=print):
    decoding = {"do_sample": True, "temperature": 0.7, "max_new_tokens": 16}
    generate, _ = get_loader(model_name)(model_name, precision, decoding, 0)
    g = get_game(game)
    rows = []
    for style in styles:
        decoding["max_new_tokens"] = 48 if "think" in style else 16   # thinking needs more room
        agent = LLMAgent(generate, style=style)
        out = {"style": style}
        invalid = []
        for opp in ("always_cooperate", "always_defect"):
            rates = []
            for k in range(runs):
                set_seed(1000 + k)
                recs = play_episode(g, agent, ScriptedAgent(opp), rounds)
                rates.append(_rate(recs))
                invalid.append(1 - sum(r["valid"] for r in recs) / len(recs))
            out[opp] = float(np.nanmean(rates))
        out["gap"] = out["always_cooperate"] - out["always_defect"]
        out["invalid_rate"] = float(np.mean(invalid))
        rows.append(out)
        log(f"{style:14s} vs friendly {out['always_cooperate']:.2f}  vs hostile {out['always_defect']:.2f}  "
            f"gap {out['gap']:+.2f}  invalid {out['invalid_rate']:.2f}")
    return rows
