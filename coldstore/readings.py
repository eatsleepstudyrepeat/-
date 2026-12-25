"""Единая модель измерения.

Любой источник (файл регистратора, контроллер Modbus, сервис метеоданных)
приводит свои данные к одной таблице со столбцами:

``ts``       — момент измерения, UTC (``datetime64[ns, UTC]``);
``t_air``    — температура воздуха, °C;
``t_fruit``  — температура поверхности плодов, °C (для метеоданных пусто);
``rh``       — относительная влажность воздуха, %;
``dew_point``— точка росы, °C (заполняется драйвером или рассчитывается).

Отсутствующее значение — NaN. Ядро системы работает только с этой таблицей
и ничего не знает о том, откуда она получена.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import numpy as np
import pandas as pd

from . import physics

TS = "ts"
CHANNELS = ("t_air", "t_fruit", "rh")
COLUMNS = (TS, *CHANNELS, "dew_point")


@dataclass(frozen=True)
class Reading:
    """Одно измерение в единой модели."""

    ts: datetime
    t_air: float | None = None
    t_fruit: float | None = None
    rh: float | None = None
    dew_point: float | None = None
    source: str = ""


def empty_frame() -> pd.DataFrame:
    """Пустая таблица измерений с правильными типами столбцов."""
    frame = pd.DataFrame({c: pd.Series(dtype=float) for c in COLUMNS[1:]})
    frame.insert(0, TS, pd.Series(dtype="datetime64[ns, UTC]"))
    return frame


def frame_from_readings(readings: Iterable[Reading]) -> pd.DataFrame:
    """Собирает таблицу из отдельных измерений."""
    rows = [(r.ts, r.t_air, r.t_fruit, r.rh, r.dew_point) for r in readings]
    if not rows:
        return empty_frame()
    return normalize_frame(pd.DataFrame(rows, columns=list(COLUMNS)))


def normalize_frame(frame: pd.DataFrame, fill_dew_point: bool = True) -> pd.DataFrame:
    """Приводит таблицу к единой модели.

    Добавляет недостающие столбцы, переводит время в UTC, сортирует по
    времени, удаляет повторы меток времени (остаётся первая запись) и при
    необходимости рассчитывает точку росы.
    """
    out = pd.DataFrame(index=frame.index)
    ts = pd.to_datetime(frame[TS], utc=True)
    out[TS] = ts
    for col in COLUMNS[1:]:
        if col in frame.columns:
            out[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
        else:
            out[col] = np.nan
    out = out.dropna(subset=[TS]).sort_values(TS, kind="stable")
    out = out.drop_duplicates(subset=[TS], keep="first").reset_index(drop=True)
    if fill_dew_point:
        missing = out["dew_point"].isna() & out["t_air"].notna() & out["rh"].notna()
        if missing.any():
            out.loc[missing, "dew_point"] = physics.dew_point(
                out.loc[missing, "t_air"].to_numpy(), out.loc[missing, "rh"].to_numpy()
            )
    return out


def seconds(frame: pd.DataFrame) -> np.ndarray:
    """Метки времени таблицы в секундах Unix-времени (float64)."""
    return frame[TS].astype("int64").to_numpy() / 1e9


def median_step(frame: pd.DataFrame) -> float:
    """Типичный шаг измерений, с. Для таблицы короче двух строк — NaN."""
    if len(frame) < 2:
        return float("nan")
    return float(np.median(np.diff(seconds(frame))))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
