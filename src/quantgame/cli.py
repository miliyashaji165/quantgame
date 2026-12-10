"""Command line: python -m quantgame.cli run configs/pilot.yaml  |  analyze results/pilot"""
import os
import sys

from .config import load_config
from .metrics import read_log, run_level, summarize, to_markdown
from .runner import run_experiment


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) != 2 or argv[0] not in ("run", "analyze"):
        print("usage: python -m quantgame.cli run <config.yaml> | analyze <results_dir>")
        return 1
    if argv[0] == "run":
        run_experiment(load_config(argv[1]))
    else:
        rows = run_level(read_log(os.path.join(argv[1], "results.jsonl")))
        table = to_markdown(summarize(rows))
        with open(os.path.join(argv[1], "summary.md"), "w") as f:
            f.write(table + "\n")
        print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
