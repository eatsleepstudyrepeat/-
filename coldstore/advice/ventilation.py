"""Рекомендация о допустимости проветривания камеры наружным воздухом.

На каждый час ближайших суток по прогнозу метеосервиса (температура,
влажность и точка росы наружного воздуха) и текущему состоянию камеры
правила базы знаний определяют: проветривание допустимо, ограничено или
недопустимо (ТЗ, п. 4.1.1.1). Главная опасность — конденсация: если точка
росы наружного воздуха выше температуры поверхности плодов, на них выпадет влага.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .. import physics
from ..kb import Engine, Inference, KnowledgeBase, Variety
from ..readings import seconds

STATUS_TITLES = {"allowed": "допустимо", "limited": "ограничено", "forbidden": "недопустимо"}


class AdviceError(Exception):
    """Рекомендацию сформировать нельзя (например, нет прогноза)."""


@dataclass
class HourAdvice:
    ts: pd.Timestamp
    status: str  # allowed | limited | forbidden
    reasons: list[str]
    t_out: float
    dew_out: float
    rh_out: float
    rh_after: float  # влажность наружного воздуха после доведения до температуры камеры
    inference: Inference = field(repr=False, default=None)

    @property
    def status_title(self) -> str:
        return STATUS_TITLES[self.status]


@dataclass
class VentilationAdvice:
    now: pd.Timestamp
    hours: list[HourAdvice]
    windows: list[tuple[pd.Timestamp, pd.Timestamp]]  # интервалы, когда проветривание допустимо
    best: tuple[pd.Timestamp, pd.Timestamp] | None  # самый длинный из них
    text: str
    facts: dict[str, Any]

    def chain(self) -> list[str]:
        """Цепочка вывода по часам (подряд идущие часы с одинаковым итогом объединены)."""
        lines, k = [], 0
        while k < len(self.hours):
            j = k
            while j + 1 < len(self.hours) and self.hours[j + 1].status == self.hours[k].status \
                    and self.hours[j + 1].reasons[:1] == self.hours[k].reasons[:1]:
                j += 1
            h = self.hours[k]
            rules = ", ".join(s.rule_id for s in h.inference.steps)
            span = f"{h.ts:%d.%m %H:%M}–{self.hours[j].ts + pd.Timedelta(hours=1):%H:%M}"
            lines.append(f"{span}: {h.status_title} (правила {rules}). {' '.join(h.reasons)}")
            k = j + 1
        return lines


def advise(kb: KnowledgeBase, variety: Variety, forecast: pd.DataFrame, now, t_room: float,
           t_surface: float | None = None, day_of_storage: float = 1e9, hours: int = 24,
           tz: str = "UTC") -> VentilationAdvice:
    """Определяет допустимость проветривания на ближайшие ``hours`` часов.

    ``forecast`` — прогноз наружного воздуха в единой модели (драйвер
    ``open_meteo``); ``t_room`` — текущая температура воздуха в камере;
    ``t_surface`` — температура поверхности плодов (если не измеряется,
    берётся температура воздуха).
    """
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    if t_room is None or not np.isfinite(t_room):
        raise AdviceError("Нет достоверной температуры воздуха в камере — рекомендация не может быть дана.")
    surface = t_room if t_surface is None or not np.isfinite(t_surface) else float(t_surface)
    t_min, t_max, rh_min, rh_max = variety.limits(day_of_storage)
    grid = pd.date_range(now.ceil("h"), periods=hours, freq="h")
    w_t = seconds(forecast) if len(forecast) else np.array([])
    if not len(w_t) or w_t[0] > grid[0].timestamp() or w_t[-1] < grid[-1].timestamp():
        raise AdviceError("Нет прогноза наружного воздуха на ближайшие сутки — рекомендация не может быть дана.")
    at = np.array([g.timestamp() for g in grid])
    t_out = np.interp(at, w_t, forecast["t_air"].to_numpy(dtype=float))
    dew_out = np.interp(at, w_t, forecast["dew_point"].to_numpy(dtype=float))
    rh_out = 100.0 * physics.saturation_pressure(dew_out) / physics.saturation_pressure(t_out)
    rh_after = np.minimum(physics.rh_at_temperature(t_out, rh_out, t_room), 100.0)

    engine = Engine(kb)
    result = []
    for k, ts in enumerate(grid):
        facts = {"t_out": round(float(t_out[k]), 1), "dew_out": round(float(dew_out[k]), 1),
                 "rh_out": round(float(rh_out[k]), 0), "rh_after": round(float(rh_after[k]), 0),
                 "t_room": round(float(t_room), 1), "t_surface": round(surface, 1),
                 "t_min": t_min, "t_max": t_max, "rh_min": rh_min,
                 "dew_gap": round(surface - float(dew_out[k]), 2),
                 "warm_delta": round(float(t_out[k]) - t_max, 2), "cold_delta": round(t_min - float(t_out[k]), 2)}
        inference = engine.run(facts, "ventilation")
        result.append(HourAdvice(ts, inference.facts.get("status", "forbidden"),
                                 [o.text for o in inference.of_kind("reason")], facts["t_out"], facts["dew_out"],
                                 facts["rh_out"], facts["rh_after"], inference))

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for h in result:
        if h.status != "allowed":
            continue
        if windows and windows[-1][1] == h.ts:
            windows[-1] = (windows[-1][0], h.ts + pd.Timedelta(hours=1))
        else:
            windows.append((h.ts, h.ts + pd.Timedelta(hours=1)))
    best = max(windows, key=lambda w: w[1] - w[0]) if windows else None

    def clock(ts: pd.Timestamp) -> str:
        return f"{ts.tz_convert(tz):%d.%m %H:%M}"

    limited = [h for h in result if h.status == "limited"]
    if best:
        length = int((best[1] - best[0]).total_seconds() // 3600)
        text = (f"Проветривание допустимо. Лучшее время — с {clock(best[0])} до {clock(best[1])} ({length} ч); "
                f"всего допустимых часов за сутки: {sum(h.status == 'allowed' for h in result)}.")
    elif limited:
        text = (f"Проветривание возможно только с ограничениями (часов: {len(limited)}), ближайшее время — "
                f"{clock(limited[0].ts)}. {limited[0].reasons[0]}")
    else:
        text = f"В ближайшие {hours} ч проветривание недопустимо. {result[0].reasons[0]}"
    facts = {"t_room": round(float(t_room), 1), "t_surface": round(surface, 1), "t_min": t_min, "t_max": t_max,
             "allowed_hours": sum(h.status == "allowed" for h in result), "limited_hours": len(limited),
             "forbidden_hours": sum(h.status == "forbidden" for h in result)}
    return VentilationAdvice(now, result, windows, best, text, facts)
