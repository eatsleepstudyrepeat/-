"""Оценка достоверности измерений.

Каждой записи присваивается битовая маска ``quality``. По маске можно
восстановить, какие каналы записи пригодны для расчётов, поэтому в базе
данных достаточно хранить одно целое число на измерение.

Выявляются (ТЗ, п. 4.1.1.3):
  * относительная влажность выше 100 %;
  * показания, не меняющиеся дольше заданного времени («залипание» датчика);
  * пропуски данных (разрыв между соседними записями больше порога);
  * значения вне физически возможного диапазона.

Пороги берутся из базы знаний (раздел ``quality.*``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntFlag
from typing import Any

import numpy as np
import pandas as pd

from .readings import TS, median_step, seconds


class Flag(IntFlag):
    """Признаки недостоверности одной записи."""

    RH_OVER = 1  # влажность выше 100 %
    RH_RANGE = 2  # влажность ниже 0 %
    T_AIR_RANGE = 4  # температура воздуха вне допустимого диапазона
    T_FRUIT_RANGE = 8  # температура плода вне допустимого диапазона
    STUCK_T_AIR = 16  # температура воздуха не меняется слишком долго
    STUCK_T_FRUIT = 32
    STUCK_RH = 64
    GAP_BEFORE = 128  # перед записью был пропуск данных


#: Какие признаки делают непригодным каждый канал.
CHANNEL_BITS = {
    "t_air": Flag.T_AIR_RANGE | Flag.STUCK_T_AIR,
    "t_fruit": Flag.T_FRUIT_RANGE | Flag.STUCK_T_FRUIT,
    "rh": Flag.RH_OVER | Flag.RH_RANGE | Flag.STUCK_RH,
}

FLAG_TITLES = {
    Flag.RH_OVER: "влажность выше 100 %",
    Flag.RH_RANGE: "влажность ниже 0 %",
    Flag.T_AIR_RANGE: "температура воздуха вне диапазона",
    Flag.T_FRUIT_RANGE: "температура плода вне диапазона",
    Flag.STUCK_T_AIR: "неизменная температура воздуха",
    Flag.STUCK_T_FRUIT: "неизменная температура плода",
    Flag.STUCK_RH: "неизменная влажность",
    Flag.GAP_BEFORE: "пропуск данных",
}


@dataclass
class QualityConfig:
    """Пороги оценки достоверности."""

    rh_max: float = 100.0
    t_min: float = -40.0
    t_max: float = 60.0
    stuck_minutes: float = 180.0  # дольше — показания считаются «залипшими»
    stuck_eps: float = 1e-9  # допуск на равенство соседних значений
    gap_factor: float = 3.0  # пропуск = разрыв больше gap_factor шагов...
    gap_min_minutes: float = 10.0  # ...и не короче этого времени

    @classmethod
    def from_kb(cls, kb) -> "QualityConfig":
        """Читает пороги из базы знаний; отсутствующие остаются по умолчанию."""
        cfg = cls()
        for name in cfg.__dataclass_fields__:
            value = kb.param(f"quality.{name}", None)
            if value is not None:
                setattr(cfg, name, float(value))
        return cfg


@dataclass
class QualityReport:
    """Сводка по достоверности ряда измерений."""

    total: int = 0
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    step_s: float = float("nan")
    counts: dict[str, int] = field(default_factory=dict)  # признак -> число записей
    reliable_share: dict[str, float] = field(default_factory=dict)  # канал -> доля
    gaps: list[tuple[pd.Timestamp, pd.Timestamp, float]] = field(default_factory=list)
    gap_minutes: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "start": self.start.isoformat() if self.start is not None else None,
            "end": self.end.isoformat() if self.end is not None else None,
            "step_s": None if np.isnan(self.step_s) else round(self.step_s, 1),
            "counts": self.counts,
            "reliable_share": {k: round(v, 4) for k, v in self.reliable_share.items()},
            "gaps": [(a.isoformat(), b.isoformat(), round(m, 1)) for a, b, m in self.gaps],
            "gap_minutes": round(self.gap_minutes, 1),
        }


def _stuck_mask(t_s: np.ndarray, values: np.ndarray, breaks: np.ndarray, cfg: QualityConfig) -> np.ndarray:
    """Отмечает серии одинаковых значений, длящиеся не меньше ``stuck_minutes``.

    ``breaks`` — записи, перед которыми был пропуск: серия на них обрывается.
    """
    n = len(values)
    if n < 2:
        return np.zeros(n, dtype=bool)
    valid = ~np.isnan(values)
    changed = np.ones(n, dtype=bool)
    changed[1:] = (
        (np.abs(np.diff(values)) > cfg.stuck_eps) | ~valid[1:] | ~valid[:-1] | breaks[1:]
    )
    run_id = np.cumsum(changed) - 1
    first = np.flatnonzero(changed)
    last = np.r_[first[1:] - 1, n - 1]
    long_run = (t_s[last] - t_s[first]) >= cfg.stuck_minutes * 60.0
    return long_run[run_id] & valid


def assess(frame: pd.DataFrame, cfg: QualityConfig | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Размечает достоверность записей.

    Возвращает копию таблицы со столбцом ``quality`` (битовая маска) и сводку.
    Таблица должна быть в единой модели (см. ``readings.normalize_frame``).
    """
    cfg = cfg or QualityConfig()
    out = frame.copy()
    n = len(out)
    report = QualityReport(total=n)
    if n == 0:
        out["quality"] = np.zeros(0, dtype=np.int16)
        return out, report

    t_s = seconds(out)
    quality = np.zeros(n, dtype=np.int16)

    # Пропуски: разрыв между соседними записями заметно больше обычного шага.
    step = median_step(out)
    dt = np.diff(t_s, prepend=t_s[0])
    gap_limit = cfg.gap_min_minutes * 60.0
    if not np.isnan(step):
        gap_limit = max(gap_limit, cfg.gap_factor * step)
    gap_before = dt > gap_limit
    quality[gap_before] |= Flag.GAP_BEFORE

    rh = out["rh"].to_numpy(dtype=float)
    t_air = out["t_air"].to_numpy(dtype=float)
    t_fruit = out["t_fruit"].to_numpy(dtype=float)

    with np.errstate(invalid="ignore"):
        quality[rh > cfg.rh_max] |= Flag.RH_OVER
        quality[rh < 0.0] |= Flag.RH_RANGE
        quality[(t_air < cfg.t_min) | (t_air > cfg.t_max)] |= Flag.T_AIR_RANGE
        quality[(t_fruit < cfg.t_min) | (t_fruit > cfg.t_max)] |= Flag.T_FRUIT_RANGE

    for values, flag in ((t_air, Flag.STUCK_T_AIR), (t_fruit, Flag.STUCK_T_FRUIT), (rh, Flag.STUCK_RH)):
        quality[_stuck_mask(t_s, values, gap_before, cfg)] |= flag

    out["quality"] = quality

    report.start, report.end, report.step_s = out[TS].iloc[0], out[TS].iloc[-1], step
    report.counts = {
        flag.name: int(np.count_nonzero(quality & flag)) for flag in Flag if np.any(quality & flag)
    }
    for channel in CHANNEL_BITS:
        present = out[channel].notna().to_numpy()
        ok = ok_mask(out, channel)
        report.reliable_share[channel] = float(ok.sum() / present.sum()) if present.any() else 0.0
    idx = np.flatnonzero(gap_before)
    report.gaps = [(out[TS].iloc[i - 1], out[TS].iloc[i], float(dt[i] / 60.0)) for i in idx]
    report.gap_minutes = float(dt[idx].sum() / 60.0)
    return out, report


def ok_mask(frame: pd.DataFrame, channel: str) -> np.ndarray:
    """Булева маска записей, в которых канал ``channel`` пригоден для расчётов."""
    values = frame[channel].to_numpy(dtype=float)
    if "quality" not in frame.columns:
        return ~np.isnan(values)
    bad = (frame["quality"].to_numpy() & int(CHANNEL_BITS[channel])) != 0
    return ~np.isnan(values) & ~bad


def describe_flags(quality: int) -> list[str]:
    """Расшифровка маски достоверности для вывода пользователю."""
    return [title for flag, title in FLAG_TITLES.items() if quality & flag]
