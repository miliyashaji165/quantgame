# Roadmap: December to the final presentation in March

Dates are a suggestion. Adjust them with your supervisor and your exam schedule.

| When | Goal | Done when |
|---|---|---|
| Dec, weeks 1-2 | Public GitHub repo, tests pass in CI. Colab feasibility check with Qwen2.5-1.5B-Instruct. | Notebook sections 1-4 run; memory and speed written down at FP16, INT8, INT4. |
| Dec, weeks 3-4 | Validity checks and prompt fixes. Agree the open decisions with the supervisor. | The model answers in the right format, reacts to the opponent, beats a random player. Payoffs, 5-point threshold, rounds and runs agreed. |
| Early Jan | Pilot run (5 runs per condition). Add Qwen2.5-3B-Instruct. | `results/pilot` exists with `summary.md`. |
| Jan | Full experiment: both models, both games, three opponents, 30+ runs. | `results.jsonl` complete; Colab disconnects handled by resume. |
| Early Feb | Analysis: tables, figures, verdict on H1-H3 with confidence intervals. | Each hypothesis marked supported / not supported / inconclusive. |
| Feb | H4 checks: greedy rerun x3 gives identical logs; sampling rerun inside CIs; add one new game as one new module. | Evidence for reproducible and extensible. |
| Late Feb | Write the report (method, results, limits, license note for the 3B model). | Draft sent to supervisor. |
| Early March | Final slides and two practice runs. | Presentation ready. |
