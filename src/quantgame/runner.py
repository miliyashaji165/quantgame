"""REFEREE / runner piece: plays the games, repeats runs, writes the log, resumes after a crash.

Log format: results.jsonl, one JSON line per round. All rounds of a run are written
together after the run finishes, so a run is either complete or absent.
That is what makes resuming after a Colab disconnect simple and safe.
"""
import json
import os
import platform
import sys
from importlib import metadata

from .agents import LLMAgent, ScriptedAgent
from .games import get_game
from .llm import get_loader, set_seed


def play_episode(game, llm_agent, opponent, rounds):
    """Play one repeated game. Returns a list of round records (dicts)."""
    hist_llm, hist_opp, records = [], [], []
    for r in range(1, rounds + 1):
        a = llm_agent.act(game, r, rounds, hist_llm)
        b = opponent.act(game, r, rounds, hist_opp)
        if a["move"] is None:           # invalid answer: no points for either side this round
            pts_llm, pts_opp = 0, 0
        else:
            pts_llm, pts_opp = game.payoff(a["move"], b["move"])
        hist_llm.append((a["move"], b["move"]))
        hist_opp.append((b["move"], a["move"]))
        records.append({
            "round": r, "llm_move": a["move"], "opp_move": b["move"], "valid": a["valid"],
            "llm_points": pts_llm, "opp_points": pts_opp, "raw": a["raw"],
            "tokens": a["tokens"], "seconds": a["seconds"],
        })
    return records


def run_id(model, precision, game, opponent, run):
    return f"{model}|{precision}|{game}|{opponent}|{run}"


def load_done_runs(log_path):
    done = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    done.add(json.loads(line)["run_id"])
    return done


def environment_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for lib in ("torch", "transformers", "bitsandbytes", "accelerate", "numpy"):
        try:
            info[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            info[lib] = None
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["gpu"] = None
    return info


def run_experiment(cfg, log=print):
    """Run every condition in the config. Safe to call again: finished runs are skipped."""
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "results.jsonl")
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"config": cfg, "environment": environment_info()}, f, indent=2)

    done = load_done_runs(log_path)
    decoding, rounds, runs = cfg["decoding"], cfg["rounds"], cfg["runs"]
    skipped = ran = 0
    for model in cfg["models"]:
        for precision in model["precisions"]:
            pending = [(g, o, k) for g in cfg["games"] for o in cfg["opponents"] for k in range(runs)
                       if run_id(model["name"], precision, g, o, k) not in done]
            skipped += runs * len(cfg["games"]) * len(cfg["opponents"]) - len(pending)
            if not pending:
                continue
            log(f"Loading {model['name']} at {precision} ({len(pending)} runs to do)")
            generate, info = get_loader(model["name"])(model["name"], precision, decoding, cfg["seed"])
            agent = LLMAgent(generate, name=f"{model['name']}@{precision}", style=cfg.get("prompt_style", "plain"))
            for g, o, k in pending:
                set_seed(cfg["seed"] + k)
                recs = play_episode(get_game(g), agent, ScriptedAgent(o), rounds)
                rid = run_id(model["name"], precision, g, o, k)
                with open(log_path, "a") as f:
                    for rec in recs:
                        rec.update({"run_id": rid, "model": model["name"], "precision": precision,
                                    "game": g, "opponent": o, "run": k, "prompt_style": cfg.get("prompt_style", "plain"),
                                    "peak_gpu_memory_gb": info["peak_gpu_memory_gb"]})
                        f.write(json.dumps(rec) + "\n")
                ran += 1
            log(f"  done {model['name']} {precision}")
    log(f"Finished. New runs: {ran}, skipped (already logged): {skipped}")
    return log_path
