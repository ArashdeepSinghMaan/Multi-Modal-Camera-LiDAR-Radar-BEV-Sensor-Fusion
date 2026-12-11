from pathlib import Path
import yaml

DEFAULT = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


def load_config(path=None):
    with open(path or DEFAULT) as f:
        cfg = yaml.safe_load(f)
    cfg["class_index"] = {c: i for i, c in enumerate(cfg["classes"])}
    return cfg
