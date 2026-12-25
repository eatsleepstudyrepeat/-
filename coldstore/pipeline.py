"""Сквозной анализ партии: достоверность → события → потери массы → заключение.

Единая точка входа для веб-слоя: по измерениям камеры и сведениям о партии
возвращает всё, что нужно для экрана партии и отчёта PDF. По ТЗ (п. 4.1.3)
заключение и расчёт потерь по одной партии за полный период хранения должны
занимать не более 10 с.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import pandas as pd

from . import massloss, quality
from .advice import Conclusion, conclude
from .advice.hotspot import find_hot_spots
from .advice.regime import check_regime
from .events import Event, EventClassifier, recognize
from .kb import KnowledgeBase, KnowledgeBaseError
from .massloss import InsufficientDataError, MassLossResult, Weighing


@dataclass
class BatchInfo:
    """Сведения о партии, нужные для анализа."""

    name: str
    variety: str  # код сорта в базе знаний
    start: Any  # дата закладки
    mass_kg: float
    price_per_kg: float = 0.0
    weighings: tuple[Weighing, ...] = ()
    cooled: bool = True
    controlled_atmosphere: bool = False  # камера с регулируемой газовой средой


@dataclass
class BatchAnalysis:
    batch: BatchInfo
    quality: quality.QualityReport
    events: list[Event]
    loss: MassLossResult | None
    loss_error: str | None  # почему потери не рассчитаны (например, мало достоверных данных)
    conclusion: Conclusion
    timings: dict[str, float] = field(default_factory=dict)  # длительность шагов, с


def validate_batch(batch: BatchInfo, today=None) -> list[str]:
    """Проверка вводимых сведений о партии (ТЗ, п. 4.2.1). Возвращает перечень ошибок."""
    errors = []
    if not batch.mass_kg or batch.mass_kg <= 0:
        errors.append("Масса партии должна быть больше нуля.")
    if batch.price_per_kg < 0:
        errors.append("Цена не может быть отрицательной.")
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="UTC")
    today = today.tz_localize("UTC") if today.tzinfo is None else today
    start = pd.Timestamp(batch.start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start
    if start > today:
        errors.append("Дата закладки не может быть позже текущей даты.")
    return errors


def analyze_batch(kb: KnowledgeBase, frame: pd.DataFrame, batch: BatchInfo, weather: pd.DataFrame | None = None,
                  classifier: EventClassifier | None = None, end=None, events: Iterable[Event] | None = None,
                  tz: str = "UTC", notes=None, sensors: Mapping[str, pd.DataFrame] | None = None, *,
                  include_other: bool = False, classify_events: bool = True) -> BatchAnalysis:
    """Полный анализ партии по измерениям её камеры.

    ``events`` — уже распознанные события камеры (например, из журнала в
    базе данных); если не переданы, распознавание выполняется здесь.
    ``include_other`` сохраняет участки без класса для показа. При
    ``classify_events=False`` для этих участков выполняется только детекция.
    ``notes`` — журнал работ технолога по камере: пары (время, вид записи),
    виды — ``classifier.NOTE_TITLES`` (загрузка, смена уставки, дверь, обслуживание).
    ``sensors`` — ряды всех датчиков камеры (ключ — место установки) для поиска
    очагов нагрева; если не переданы или датчиков меньше трёх, очаги не ищутся.
    """
    timings: dict[str, float] = {}
    mark = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal mark
        now = time.perf_counter()
        timings[name] = round(now - mark, 3)
        mark = now

    variety = kb.variety(batch.variety)
    start = pd.Timestamp(batch.start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    assessed, report = quality.assess(frame, quality.QualityConfig.from_kb(kb))
    lap("quality")

    if events is None:
        events = recognize(assessed, weather, classifier, tz=tz, include_other=include_other, classify=classify_events,
                           review_confidence=float(kb.param("events.review_confidence", 0.5)),
                           failure_min_hours=float(kb.param("events.failure_min_hours", 3.0)), notes=notes,
                           note_window_hours=float(kb.param("events.note_window_hours", 12.0)))
    stop = pd.Timestamp(end) if end is not None else (assessed["ts"].iloc[-1] if len(assessed) else start)
    stop = stop.tz_localize("UTC") if stop.tzinfo is None else stop.tz_convert("UTC")
    events = [e for e in events if e.end >= start and e.start <= stop]
    lap("events")

    loss, loss_error = None, None
    norm = kb.norm_for(variety, batch.cooled)
    monthly = dict(norm.monthly) if norm else None
    if monthly and batch.controlled_atmosphere:
        factor = float(kb.param("massloss.rgs_norm_factor", 1.0))
        monthly = {m: pct * factor for m, pct in monthly.items()}
    try:
        loss = massloss.estimate(
            assessed, start=start, end=stop, mass_kg=batch.mass_kg, k_t=kb.k_t(variety), a_w=kb.a_w(variety),
            price_per_kg=batch.price_per_kg, weighings=batch.weighings, monthly_norms=monthly,
            min_coverage=float(kb.param("massloss.min_coverage", 0.5)), tz=tz,
            extra_pct_month=kb.extra_loss(variety),
        )
    except (InsufficientDataError, KnowledgeBaseError) as exc:  # мало данных либо нет коэффициента для культуры
        loss_error = str(exc)
    lap("massloss")

    identified_events = [event for event in events if event.kind != "other"]
    regime = check_regime(assessed, variety, kb, start, stop, identified_events, tz)
    hot_spots = None
    if sensors and len(sensors) >= int(kb.param("hot_spot.min_sensors", 3)):
        hot_spots = find_hot_spots(sensors, kb, start, stop, identified_events, notes)
    conclusion = conclude(kb, variety, assessed, start, stop, identified_events, loss, regime, tz, hot_spots)
    lap("conclusion")
    timings["total"] = round(sum(timings.values()), 3)
    return BatchAnalysis(batch, report, events, loss, loss_error, conclusion, timings)
