"""Тревоги по текущему состоянию камеры (ТЗ, п. 4.1.1.1).

По последним измерениям и журналу распознанных событий собираются факты о
текущем состоянии; правила базы знаний (группа ``alarm``) выдают тревоги.
Квитирование тревог ведёт веб-слой: одинаковые по коду тревоги камеры
объединяются там в одну запись до её закрытия.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .. import physics, quality
from ..kb import Engine, Inference, KnowledgeBase, Variety
from ..quality import Flag
from ..readings import seconds
from .hotspot import current_hot_spot, find_hot_spots

LEVEL_TITLES = {"warning": "предупреждение", "critical": "авария", "info": "сведения"}


@dataclass
class Alarm:
    code: str
    level: str  # warning | critical
    text: str
    rule_id: str
    ts: pd.Timestamp


def _trailing_minutes(t: np.ndarray, bad: np.ndarray, valid: np.ndarray) -> float:
    """Сколько минут подряд до конца ряда условие ``bad`` выполняется (по достоверным записям)."""
    idx = np.flatnonzero(valid)
    if not len(idx) or not bad[idx[-1]]:
        return 0.0
    good = idx[~bad[idx]]
    first_bad = idx[idx > good[-1]][0] if len(good) else idx[0]
    return float(t[idx[-1]] - t[first_bad]) / 60.0


def state_facts(kb: KnowledgeBase, variety: Variety, frame: pd.DataFrame, now, events: Iterable = (),
                day_of_storage: float = 1e9, sensors: Mapping[str, pd.DataFrame] | None = None,
                notes=None) -> dict[str, Any]:
    """Факты о текущем состоянии камеры по последним измерениям.

    ``sensors`` — ряды всех датчиков камеры (ключ — место установки) для поиска
    очага нагрева; ``notes`` — журнал работ технолога (пары время, вид записи).
    """
    events = list(events)
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    t_min, t_max, rh_min, rh_max = variety.limits(day_of_storage)
    facts: dict[str, Any] = {"t_min": t_min, "t_max": t_max, "rh_min": rh_min, "rh_max": rh_max}
    if not len(frame):
        return facts
    if "quality" not in frame.columns:
        frame, _ = quality.assess(frame, quality.QualityConfig.from_kb(kb))
    t = seconds(frame)
    facts["minutes_since_last"] = round(max(now.timestamp() - t[-1], 0.0) / 60.0, 1)
    tol_t = float(kb.param("regime.t_tolerance", 0.5))
    tol_rh = float(kb.param("regime.rh_tolerance", 3.0))
    ok_t, ok_rh = quality.ok_mask(frame, "t_air"), quality.ok_mask(frame, "rh")
    temp, hum = frame["t_air"].to_numpy(dtype=float), frame["rh"].to_numpy(dtype=float)
    if ok_t.any():
        facts["t_now"] = round(float(temp[ok_t][-1]), 2)
        facts["t_excess_now"] = round(facts["t_now"] - t_max, 2)
        with np.errstate(invalid="ignore"):
            facts["t_over_minutes"] = round(_trailing_minutes(t, temp > t_max + tol_t, ok_t), 0)
            facts["t_under_minutes"] = round(_trailing_minutes(t, temp < t_min - tol_t, ok_t), 0)
    if ok_rh.any():
        facts["rh_now"] = round(float(hum[ok_rh][-1]), 1)
        with np.errstate(invalid="ignore"):
            facts["rh_under_minutes"] = round(_trailing_minutes(t, hum < rh_min - tol_rh, ok_rh), 0)

    # Конденсация на плодах сейчас: точка росы воздуха выше температуры поверхности плода.
    if "t_fruit" in frame.columns:
        ok_f = quality.ok_mask(frame, "t_fruit") & np.isfinite(frame["t_fruit"].to_numpy(dtype=float))
        valid = ok_f & ok_t & ok_rh
        if valid.any():
            dew = frame["dew_point"].to_numpy(dtype=float) if "dew_point" in frame.columns                 else physics.dew_point(temp, hum)
            gap = dew - frame["t_fruit"].to_numpy(dtype=float)
            margin = float(kb.param("regime.condensation_margin", 0.3))
            with np.errstate(invalid="ignore"):
                facts["condensation_minutes"] = round(_trailing_minutes(t, gap > margin, valid), 0)
            last = np.flatnonzero(valid)[-1]
            facts["dew_now"] = round(float(dew[last]), 2)
            facts["t_fruit_now"] = round(float(frame["t_fruit"].iloc[last]), 2)

    last_flags = int(frame["quality"].iloc[-1])
    stuck = [title for flag, title in ((Flag.STUCK_T_AIR, "температура воздуха"),
                                       (Flag.STUCK_T_FRUIT, "температура плода"), (Flag.STUCK_RH, "влажность"))
             if last_flags & flag]
    facts["stuck_channels"] = len(stuck)
    facts["stuck_titles"] = ", ".join(stuck)

    # Событие считается продолжающимся, если оно не закончилось к последним измерениям.
    step = float(np.median(np.diff(t))) if len(t) > 1 else 60.0
    last = frame["ts"].iloc[-1]
    ongoing = [e for e in events if e.end >= last - pd.Timedelta(seconds=3 * step)]
    if ongoing:
        event = max(ongoing, key=lambda e: e.end - e.start)
        facts["active_event"] = event.kind
        facts["active_event_hours"] = round((last - event.start).total_seconds() / 3600.0, 1)
        facts["active_event_review"] = getattr(event, "review", "") or None  # причина сомнения либо None

    if sensors:
        # Очаг ищется по последним суткам с запасом на «обычное» отклонение датчиков за неделю.
        days = float(kb.param("hot_spot.baseline_days", 7)) + 2.0
        recent = {name: f[f["ts"] >= now - pd.Timedelta(days=days)] for name, f in sensors.items()}
        spot = current_hot_spot(find_hot_spots(recent, kb, events=events, notes=notes), now)
        if spot is not None:
            facts["hot_spot_now"] = spot.sensor
            facts["hot_spot_rise_now"] = round(spot.rise, 2)
            facts["hot_spot_offset_now"] = round(spot.offset, 2)
            facts["hot_spot_hours_now"] = round(spot.hours, 0)
            facts["hot_spot_review"] = spot.review or None
    return facts


def check_alarms(kb: KnowledgeBase, variety: Variety, frame: pd.DataFrame, now, events: Iterable = (),
                 day_of_storage: float = 1e9, sensors: Mapping[str, pd.DataFrame] | None = None,
                 notes=None) -> tuple[list[Alarm], Inference]:
    """Возвращает действующие тревоги камеры и цепочку вывода (``sensors``, ``notes`` — см. ``state_facts``)."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    facts = state_facts(kb, variety, frame, now, events, day_of_storage, sensors, notes)
    inference = Engine(kb).run(facts, "alarm")
    alarms = [Alarm(o.code, o.level, o.text, o.rule_id, now) for o in inference.of_kind("alarm")]
    return alarms, inference
