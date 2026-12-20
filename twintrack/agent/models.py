"""Project paths and loading of the trained files in models/."""
import json
import os

import joblib
import numpy as np

from ..learn.qlearning import QTable

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
PROCESSED = os.path.join(DATA, "processed")


def path(*p):
    return os.path.join(MODELS, *p)


def load_json(p):
    """Load a JSON file, or None if missing."""
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


class ModelBundle:
    """All trained files in models/ (each optional)."""
    def __init__(self, models_dir=MODELS):
        self.dir = models_dir
        hp = os.path.join(models_dir, "human_models.pkl")      # fitted scikit-learn models
        self.human = joblib.load(hp) if os.path.exists(hp) else None
        wm = load_json(os.path.join(models_dir, "win_model.json"))
        self.win_lr = {k: np.array(v) for k, v in wm["logreg"].items()} if wm else None
        self.my_hazard = wm.get("my_hazard") if wm else None
        qp = os.path.join(models_dir, "qtable.json")
        self.qtable = QTable.load(qp) if os.path.exists(qp) else None

    @classmethod
    def empty(cls):
        b = cls.__new__(cls)
        b.dir, b.human, b.win_lr, b.my_hazard, b.qtable = None, None, None, None, None
        return b


def current_config_path():
    return path("agent_current.json")


def version_paths():
    """Released versions: name -> path."""
    vdir = path("versions")
    if not os.path.isdir(vdir):
        return {}
    return {f[:-5]: os.path.join(vdir, f) for f in sorted(os.listdir(vdir)) if f.endswith(".json")}
