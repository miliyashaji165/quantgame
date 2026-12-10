"""Config files: all settings of an experiment live in one YAML file."""
import yaml

REQUIRED = ["experiment", "seed", "rounds", "runs", "models", "games", "opponents", "decoding", "output_dir"]


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"Config is missing: {missing}")
    return cfg
