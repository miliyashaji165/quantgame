# quantgame

Does weight quantization (FP16, INT8, INT4) change how small open-weight LLM agents play repeated games?
This repository holds a small, modular framework to answer that question reproducibly.

Research project "Benchmarking Strategic LLM Agents", TU Ilmenau (Data-intensive Systems and Visualization).
Author: Miliya Shaji.

## Research question
How does weight quantization (FP16, INT8, INT4) affect the cooperation, consistency and resource use of small
open-weight LLM agents in repeated games, and can a modular framework make this comparison reproducible?

## Design
| Piece | File | What it does |
|---|---|---|
| Game | `src/quantgame/games.py` | Rules, payoffs, prompt wording. A new game = one new class. |
| Agent | `src/quantgame/agents.py` | The LLM or a scripted opponent (always cooperate, always defect, Tit-for-Tat). |
| Runner (referee) | `src/quantgame/runner.py` | Plays rounds, repeats runs, logs every round, resumes after a crash. |
| Config | `configs/*.yaml` | All settings of an experiment in one file. |
| Metrics | `src/quantgame/metrics.py` | Cooperation rate, consistency, invalid-answer rate, bootstrap 95% CIs. |
| Tests | `tests/` | pytest, run on every push through GitHub Actions. |

Models: Qwen2.5-1.5B-Instruct (Apache 2.0) and Qwen2.5-3B-Instruct (Qwen research license, research use only).

## Measurements
- **Cooperation rate** of a run = LLM cooperate moves / valid LLM moves (high price counts as cooperate in the pricing game).
- **Consistency** = standard deviation of the run-level cooperation rates.
- **Invalid-answer rate** = answers the referee cannot read as a move. An invalid round scores 0 for both players.
- **Resource use** = peak GPU memory and tokens per second.

## Quick start (any computer, no GPU)
```
pip install numpy pyyaml pytest
pytest -q
PYTHONPATH=src python -m quantgame.cli run configs/mock.yaml
PYTHONPATH=src python -m quantgame.cli analyze results/mock
```
The `mock` model is a fake that cooperates less at INT4 on purpose. It only tests the pipeline. **Its numbers are not results.**

## Real experiment (Google Colab, free T4 GPU)
Open `notebooks/colab_feasibility.ipynb` in Colab and follow the cells.

## Prompt styles
`prompt_style` in the config: `plain` (original), `summary` (adds a one-line summary of the opponent's behaviour),
`think` (the model writes one short sentence before its answer), `summary_think` (both).
`quantgame.prompt_test` compares the styles by how strongly the model reacts to the opponent.

## Decisions still to agree with the supervisor
- Payoff numbers (standard 3/0/5/1 for now) and the exact pricing-game design.
- The 5-percentage-point threshold in the hypotheses.
- Rounds per game and number of runs (pilot: 10 rounds, 5 runs; final: 30+ runs).
- Which prompt style to use in the full experiment (pilot finding: with `plain` the model barely reacts to the opponent).
- How an invalid answer is handled (now: 0 points, excluded from the cooperation rate, Tit-for-Tat treats it as cooperate).

## Reproducibility
Each experiment writes `meta.json` (config, Python and library versions, GPU) and `results.jsonl` (one line per round).
Greedy decoding gives identical logs on reruns; sampling reruns should agree within confidence intervals.
