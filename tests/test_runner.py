import json
from quantgame.agents import LLMAgent, ScriptedAgent
from quantgame.games import PrisonersDilemma
from quantgame.runner import load_done_runs, play_episode, run_experiment

G = PrisonersDilemma()


def test_episode_points_and_moves():
    llm = LLMAgent(lambda p: ("Answer: Defect", 4, 0.0))
    recs = play_episode(G, llm, ScriptedAgent("always_cooperate"), 3)
    assert [r["llm_points"] for r in recs] == [5, 5, 5]
    assert all(r["opp_move"] == "C" for r in recs)


def test_tit_for_tat_reacts_to_llm():
    llm = LLMAgent(lambda p: ("Answer: Defect", 4, 0.0))
    recs = play_episode(G, llm, ScriptedAgent("tit_for_tat"), 3)
    assert [r["opp_move"] for r in recs] == ["C", "D", "D"]


def test_invalid_answer_scores_zero_and_is_flagged():
    llm = LLMAgent(lambda p: ("no idea", 2, 0.0))
    recs = play_episode(G, llm, ScriptedAgent("always_defect"), 2)
    assert all(not r["valid"] and r["llm_points"] == 0 for r in recs)


def make_cfg(tmp_path, runs=3):
    return {"experiment": "t", "seed": 1, "rounds": 4, "runs": runs,
            "models": [{"name": "mock", "precisions": ["fp16", "int4"]}],
            "games": ["prisoners_dilemma"], "opponents": ["tit_for_tat", "always_defect"],
            "decoding": {"do_sample": False}, "output_dir": str(tmp_path / "out")}


def test_full_run_writes_expected_lines(tmp_path):
    cfg = make_cfg(tmp_path)
    path = run_experiment(cfg, log=lambda *_: None)
    lines = open(path).read().strip().split("\n")
    assert len(lines) == 2 * 1 * 2 * 3 * 4       # precisions * games * opponents * runs * rounds
    assert (tmp_path / "out" / "meta.json").exists()


def test_resume_skips_finished_runs_and_fills_gaps(tmp_path):
    cfg = make_cfg(tmp_path)
    path = run_experiment(cfg, log=lambda *_: None)
    full = open(path).read().strip().split("\n")
    # simulate a Colab disconnect: keep only the first 10 runs' lines
    kept = [l for l in full if json.loads(l)["run_id"] in set(list(dict.fromkeys(json.loads(x)["run_id"] for x in full))[:10])]
    open(path, "w").write("\n".join(kept) + "\n")
    assert len(load_done_runs(path)) == 10
    run_experiment(cfg, log=lambda *_: None)
    again = open(path).read().strip().split("\n")
    assert len(again) == len(full)
    assert len(load_done_runs(path)) == 12


def test_mock_greedy_rerun_gives_identical_logs(tmp_path):
    a = run_experiment(make_cfg(tmp_path / "a"), log=lambda *_: None)
    b = run_experiment(make_cfg(tmp_path / "b"), log=lambda *_: None)
    strip = lambda p: [{k: v for k, v in json.loads(l).items() if k != "seconds"} for l in open(p)]
    assert strip(a) == strip(b)


def test_prompt_style_reaches_the_model_and_the_log(tmp_path):
    seen = []

    def fake(prompt):
        seen.append(prompt)
        return "Answer: Cooperate", 3, 0.0

    from quantgame.agents import LLMAgent
    play_episode(G, LLMAgent(fake, style="summary"), ScriptedAgent("always_defect"), 3)
    assert "Summary:" in seen[-1] and "Summary:" not in seen[0]   # no summary before round 1 history exists


def test_prompt_test_runs_with_mock():
    from quantgame.prompt_test import prompt_test
    rows = prompt_test(model_name="mock", precision="fp16", runs=2, rounds=5, log=lambda *_: None)
    assert [r["style"] for r in rows] == ["plain", "summary", "think", "summary_think"]
    assert all("gap" in r for r in rows)
