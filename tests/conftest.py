"""Общие средства тестов."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def datasets_dir() -> Path:
    """Папка с открытыми датасетами: переменная COLDSTORE_DATASETS или ./datasets."""
    return Path(os.environ.get("COLDSTORE_DATASETS", ROOT / "datasets"))


@pytest.fixture(scope="session")
def mendeley_dir() -> Path:
    path = datasets_dir() / "mendeley_h4sghvyjyt" / "TTH_ColdRoom"
    if not path.is_dir():
        pytest.skip("нет датасета Mendeley (см. datasets/README.md)")
    return path


def make_frame(n: int = 600, step_s: int = 60, t_air: float = 1.0, rh: float = 92.0,
               start: str = "2025-01-01T00:00:00Z", seed: int = 0) -> pd.DataFrame:
    """Ровный ряд с малым шумом — основа для тестов."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq=f"{step_s}s")
    return pd.DataFrame({
        "ts": ts,
        "t_air": t_air + rng.normal(0, 0.05, n),
        "t_fruit": t_air + 0.2 + rng.normal(0, 0.02, n),
        "rh": rh + rng.normal(0, 0.5, n),
    })
