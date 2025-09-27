from __future__ import annotations
from pathlib import Path
import pickle

def save_precompute(obj: dict, path: Path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f: pickle.dump(obj, f)

def load_precompute(path: Path) -> dict:
    path = Path(path)
    with open(path, "rb") as f: return pickle.load(f)

