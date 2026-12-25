"""Проверка соблюдения режима хранения: поиск нарушений по температуре и влажности.

Режим сорта (границы температуры и влажности, ГОСТ 27819-88) сравнивается с
рядом измерений камеры. Чтобы циклы термостата, оттайка и открытие дверей не
дробили картину, сравнивается медиана за скользящий час. Нарушением считается
выход медианы за границу с учётом допуска на погрешность измерения, длящийся
не меньше заданного времени. Недостоверные измерения в расчёт не входят.

Отдельно ищутся участки конденсации влаги на плодах: температура поверхности
плода ниже точки росы воздуха камеры. Так бывает, когда воздух теплеет быстрее
плодов (после оттайки, открытия ворот, проветривания тёплым воздухом, при
подогреве перед выгрузкой). Влажная поверхность — главное условие развития
гнилей, поэтому даже полчаса конденсации отмечаются в заключении.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .. import physics, quality
from ..events.classifier import TITLES as EVENT_TITLES
from ..kb import KnowledgeBase, Variety
from ..readings import seconds

KIND_TITLES = {
    "t_high": "температура выше допустимой",
    "t_low": "температура ниже допустимой",
    "rh_low": "влажность ниже допустимой",
    "rh_high": "влажность выше допустимой",
}
CONDENSATION_TITLE = "конденсация влаги на плодах"


@dataclass
class Violation:
    """Одно нарушение режима."""

    kind: str  # t_high | t_low | rh_low | rh_high
    start: pd.Timestamp
    end: pd.Timestamp
    hours: float
    extreme: float  # наибольшее отклонение от границы режима (°C или %)
    limit: float  # граница режима, действовавшая в это время
    cause: str = ""  # вид распознанного события, совпавшего по времени

    @property
    def title(self) -> str:
        return CONDENSATION_TITLE if self.kind == "condensation" else KIND_TITLES[self.kind]


@dataclass
class RegimeReport:
    """Итог проверки режима за период."""

    start: pd.Timestamp
    end: pd.Timestamp
    limits: tuple[float, float, float, float]  # действующие границы: t_min, t_max, rh_min, rh_max
    violations: list[Violation] = field(default_factory=list)
    coverage: float = 0.0  # доля периода с достоверной температурой
    covered_hours: float = 0.0
    violation_hours: float = 0.0  # время, когда нарушалась хотя бы одна граница
    explained_hours: float = 0.0  # из них — совпавшее с распознанными событиями
    cooldown_hours: float | None = None  # время доведения температуры до режима после загрузки
    swing_max: float = 0.0  # наибольшие суточные колебания температуры, °C
    t_hour_min: float | None = None  # наименьшая температура воздуха (медиана за час), °C
    t_hour_max: float | None = None
    swing_days: int = 0  # число суток с колебаниями больше допустимых
    # Участки конденсации (kind = "condensation"; extreme — наибольшее превышение точки росы над температурой
    # плода, °C). None — в камере нет датчика температуры плода, конденсацию оценить нельзя.
    condensation: list[Violation] | None = None

    humidity_coverage: float = 0.0

    def of_kind(self, kind: str) -> list[Violation]:
        return [v for v in self.violations if v.kind == kind]

    def facts(self) -> dict[str, Any]:
        """Факты для машины вывода."""
        t_min, t_max, rh_min, rh_max = self.limits
        out: dict[str, Any] = {
            "t_min": t_min, "t_max": t_max, "rh_min": rh_min, "rh_max": rh_max,
            "coverage": self.coverage,
            "humidity_coverage": self.humidity_coverage,
            "period_days": round((self.end - self.start).total_seconds() / 86400.0, 2),
            "violation_count": len(self.violations),
            "violation_hours": round(self.violation_hours, 2),
            "violation_share": round(100.0 * self.violation_hours / self.covered_hours, 2) if self.covered_hours else 0.0,
            "explained_hours": round(self.explained_hours, 2),
            "cooldown_hours": None if self.cooldown_hours is None else round(self.cooldown_hours, 1),
            "swing_max": round(self.swing_max, 2), "swing_days": self.swing_days,
            "t_hour_min": None if self.t_hour_min is None else round(self.t_hour_min, 2),
            "t_hour_max": None if self.t_hour_max is None else round(self.t_hour_max, 2),
        }
        for kind in KIND_TITLES:
            items = self.of_kind(kind)
            out[f"{kind}_count"] = len(items)
            out[f"{kind}_hours"] = round(sum(v.hours for v in items), 2)
            out[f"{kind}_max"] = round(max((v.extreme for v in items), default=0.0), 2)
        if self.condensation is not None:
            out["condensation_count"] = len(self.condensation)
            out["condensation_hours"] = round(sum(v.hours for v in self.condensation), 2)
            out["condensation_max"] = round(max((v.extreme for v in self.condensation), default=0.0), 2)
            causes = [v.cause for v in self.condensation if v.cause]
            # чаще всего совпадавшее событие — название для текста заключения
            out["condensation_cause"] = EVENT_TITLES.get(max(set(causes), key=causes.count)) if causes else None
        return out


def _runs(mask: np.ndarray, breaks: np.ndarray) -> list[tuple[int, int]]:
    """Отрезки подряд идущих истинных значений; на пропусках данных отрезок обрывается."""
    if not mask.any():
        return []
    change = np.ones(len(mask), dtype=bool)
    change[1:] = (mask[1:] != mask[:-1]) | breaks[1:]
    first = np.flatnonzero(change)
    last = np.r_[first[1:] - 1, len(mask) - 1]
    return [(int(a), int(b)) for a, b in zip(first, last) if mask[a]]


def check_regime(frame: pd.DataFrame, variety: Variety, kb: KnowledgeBase, start, end=None,
                 events: Iterable = (), tz: str = "UTC") -> RegimeReport:
    """Ищет нарушения режима хранения партии сорта ``variety`` с момента закладки ``start``."""
    if "quality" not in frame.columns:
        frame, _ = quality.assess(frame)
    start = pd.Timestamp(start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = frame["ts"].iloc[-1] if end is None and len(frame) else pd.Timestamp(end if end is not None else start)
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    t_all = seconds(frame)
    sel = (t_all >= start.timestamp()) & (t_all <= end.timestamp())
    t = t_all[sel]
    days = (t - start.timestamp()) / 86400.0
    report = RegimeReport(start, end, variety.limits(days[-1] if len(days) else 1e9))
    if len(t) < 2:
        return report

    tol_t = float(kb.param("regime.t_tolerance", 0.5))
    tol_rh = float(kb.param("regime.rh_tolerance", 3.0))
    min_s = float(kb.param("regime.min_violation_minutes", 60)) * 60.0
    grace_limit_s = float(kb.param("regime.cooldown_hours", 48)) * 3600.0
    swing_limit = float(kb.param("regime.t_swing_max", 2.0))

    ok_t = quality.ok_mask(frame, "t_air")[sel]
    ok_rh = quality.ok_mask(frame, "rh")[sel]
    index = pd.to_datetime(t, unit="s", utc=True)
    temp = pd.Series(np.where(ok_t, frame["t_air"].to_numpy(dtype=float)[sel], np.nan), index=index)
    hum = pd.Series(np.where(ok_rh, frame["rh"].to_numpy(dtype=float)[sel], np.nan), index=index)
    # Медиана за скользящий час: циклы термостата и короткие всплески (оттайка, дверь) на неё не влияют.
    temp_avg = temp.rolling("3600s", min_periods=1, center=True).median().to_numpy()
    hum_avg = hum.rolling("3600s", min_periods=1, center=True).median().to_numpy()

    # Границы режима для каждой записи (у некоторых сортов режим ступенчатый).
    t_min = np.full(len(t), float(variety.t_min))
    t_max = np.full(len(t), float(variety.t_max))
    previous = 0.0
    for stage in variety.stages:
        in_stage = (days >= previous) & (days < stage.get("until_day", np.inf))
        t_min[in_stage], t_max[in_stage] = stage["t_min"], stage["t_max"]
        previous = stage.get("until_day", np.inf)

    step = float(np.median(np.diff(t)))
    gap_limit = max(600.0, 3.0 * step)
    dt = np.minimum(np.diff(t, append=t[-1] + step), gap_limit)  # вклад записи во время
    breaks = np.zeros(len(t), dtype=bool)
    breaks[1:] = np.diff(t) > gap_limit
    report.covered_hours = float(dt[ok_t].sum() / 3600.0)
    # При оценке покрытия не учитываем длинные пропуски и время после конца периода.
    intervals = np.diff(t, append=end.timestamp())
    spans = np.where(intervals <= gap_limit, intervals, 0.0)
    duration = max(end.timestamp() - start.timestamp(), 1.0)
    report.coverage = float(spans[ok_t].sum() / duration)
    report.humidity_coverage = float(spans[ok_rh].sum() / duration)

    # Охлаждение после загрузки: до выхода на режим превышение температуры нарушением не считается,
    # но не дольше нормативного срока.
    with np.errstate(invalid="ignore"):
        reached = np.flatnonzero(temp_avg <= t_max + tol_t)
    cooldown_s = float(t[reached[0]] - t[0]) if len(reached) else float(t[-1] - t[0])
    report.cooldown_hours = cooldown_s / 3600.0
    grace_end = t[0] + min(cooldown_s, grace_limit_s)
    if np.isfinite(temp_avg).any():
        report.t_hour_min = float(np.nanmin(temp_avg))
        settled = temp_avg[t >= grace_end]
        if np.isfinite(settled).any():
            report.t_hour_max = float(np.nanmax(settled))

    with np.errstate(invalid="ignore"):
        masks = {
            "t_high": (temp_avg > t_max + tol_t) & (t >= grace_end),
            "t_low": temp_avg < t_min - tol_t,
            "rh_low": hum_avg < variety.rh_min - tol_rh,
            "rh_high": hum_avg > variety.rh_max + tol_rh,
        }
        excess = {
            "t_high": temp_avg - t_max, "t_low": t_min - temp_avg,
            "rh_low": variety.rh_min - hum_avg, "rh_high": hum_avg - variety.rh_max,
        }
    limits = {"t_high": t_max, "t_low": t_min, "rh_low": np.full(len(t), variety.rh_min),
              "rh_high": np.full(len(t), variety.rh_max)}
    events = list(events)
    event_starts = np.array([pd.Timestamp(event.start).value for event in events], dtype=np.int64)
    event_ends = np.array([pd.Timestamp(event.end).value for event in events], dtype=np.int64)

    def cause_of(v_start: pd.Timestamp, v_end: pd.Timestamp) -> str:
        """Вид распознанного события, дольше всех совпадающего с участком по времени."""
        if not events:
            return ""
        overlap = np.minimum(v_end.value, event_ends) - np.maximum(v_start.value, event_starts)
        best = int(np.argmax(overlap))
        return events[best].kind if overlap[best] > 0 else ""

    violated = np.zeros(len(t), dtype=bool)
    for kind, mask in masks.items():
        for a, b in _runs(mask, breaks):
            duration = float(t[b] - t[a] + min(step, gap_limit))
            if duration < min_s:
                continue
            violated[a:b + 1] = True
            v_start, v_end = index[a], index[b]
            report.violations.append(Violation(kind, v_start, v_end, duration / 3600.0,
                                               float(np.nanmax(excess[kind][a:b + 1])), float(limits[kind][a]),
                                               cause_of(v_start, v_end)))
    report.violations.sort(key=lambda v: v.start)
    report.violation_hours = float(dt[violated].sum() / 3600.0)
    if events and violated.any():
        in_event = np.zeros(len(t), dtype=bool)
        for event in events:
            left = np.searchsorted(t, event.start.timestamp(), side="left")
            right = np.searchsorted(t, event.end.timestamp(), side="right")
            in_event[left:right] = True
        report.explained_hours = float(dt[violated & in_event].sum() / 3600.0)

    # Конденсация на плодах: точка росы воздуха выше температуры поверхности плода.
    if "t_fruit" in frame.columns:
        ok_f = quality.ok_mask(frame, "t_fruit")[sel] & np.isfinite(frame["t_fruit"].to_numpy(dtype=float)[sel])
        if ok_f.sum() >= max(10, 0.2 * len(t)):
            report.condensation = []
            margin = float(kb.param("regime.condensation_margin", 0.3))
            min_cond = float(kb.param("regime.condensation_minutes", 30)) * 60.0
            dew = frame["dew_point"].to_numpy(dtype=float)[sel] if "dew_point" in frame.columns                 else physics.dew_point(frame["t_air"].to_numpy(dtype=float)[sel], frame["rh"].to_numpy(dtype=float)[sel])
            valid = ok_f & ok_t & ok_rh
            gap = pd.Series(np.where(valid, dew - frame["t_fruit"].to_numpy(dtype=float)[sel], np.nan), index=index)
            # Медиана за 15 мин сглаживает шум датчиков; погрешность точки росы у насыщения — около 0,2 °C.
            gap_avg = gap.rolling("900s", min_periods=1, center=True).median().to_numpy()
            with np.errstate(invalid="ignore"):
                wet = valid & (gap_avg > margin)
            for a, b in _runs(wet, breaks):
                duration = float(t[b] - t[a] + min(step, gap_limit))
                if duration < min_cond:
                    continue
                report.condensation.append(Violation("condensation", index[a], index[b], duration / 3600.0,
                                                     float(np.nanmax(gap_avg[a:b + 1])), margin,
                                                     cause_of(index[a], index[b])))

    # Суточные колебания температуры (после выхода на режим, по суткам с достаточным числом данных).
    after = t >= grace_end
    if after.any():
        local_day = index.tz_convert(tz).normalize()
        daily = pd.DataFrame({"day": local_day[after], "v": temp_avg[after], "w": dt[after] * ok_t[after]})
        daily = daily.dropna(subset=["v"])
        # Размах между 10-м и 90-м процентилями: редкие события (оттайка) в него не попадают.
        grouped = daily.groupby("day").agg(swing=("v", lambda s: s.quantile(0.9) - s.quantile(0.1)),
                                           seconds=("w", "sum"))
        grouped = grouped[grouped["seconds"] >= 0.5 * 86400.0]
        if len(grouped):
            report.swing_max = float(grouped["swing"].max())
            report.swing_days = int((grouped["swing"] > swing_limit).sum())
    return report
