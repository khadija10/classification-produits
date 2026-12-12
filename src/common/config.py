"""Lecture des fichiers de configuration YAML et graine aléatoire."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    """Charge un YAML ; les chemins relatifs sont résolus depuis la racine du dépôt."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(p):
    """Chemin absolu ; les variables d'environnement DATA_DIR / OUTPUT_DIR priment."""
    p = str(p)
    for var, default in (("DATA_DIR", "data"), ("OUTPUT_DIR", "outputs")):
        env = os.environ.get(var)
        if env and (p == default or p.startswith(default + "/")):
            p = env + p[len(default):]
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
