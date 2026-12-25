"""Очаг нагрева: одна точка камеры теплеет относительно остальных.

В большой камере продукция в отдельном контейнере или штабеле может нагреваться
сама: развивается гниль, плоды дышат интенсивнее, в этом месте застаивается
воздух. Общая температура камеры при этом остаётся в норме, и проверка режима
по одному датчику такого не видит. Признак очага — датчик, который становится
теплее остальных датчиков той же камеры и остаётся теплее несколько часов.

Сравниваются не сами показания, а их отклонение от медианы остальных датчиков:
у каждого датчика есть постоянная поправка на место установки (у двери, у
испарителя, в середине штабеля). Поэтому отклонение сравнивается с его же
обычным значением за предыдущую неделю, и тревогу вызывает только рост
отклонения. Часы распознанных отказов охлаждения и перерывов питания не
рассматриваются: тогда теплеет вся камера, и датчики расходятся из-за разной
инерции, а не из-за очага.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .. import quality
from ..events.classifier import explained_by_note
from ..kb import KnowledgeBase

# Во время этих событий теплеет вся камера: очаги не ищутся.
CHAMBER_EVENTS = ("cooling_failure", "power_outage")


@dataclass
class HotSpot:
    """Участок времени, когда один датчик теплел относительно остальных."""

    sensor: str
    start: pd.Timestamp
    end: pd.Timestamp
    hours: float
    rise: float  # наибольший рост отклонения от остальных датчиков сверх обычного, °C
    offset: float  # наибольшее отклонение от медианы остальных датчиков, °C
    channel: str  # по какому каналу сравнивались датчики: t_fruit или t_air
    review: str = ""  # почему очаг нужно подтвердить технологу (например, начался после загрузки); пусто — не нужно

    @property
    def needs_review(self) -> bool:
        return bool(self.review)


def _hourly(frame: pd.DataFrame, kb: KnowledgeBase) -> tuple[pd.Series, str]:
    """Часовые медианы достоверной температуры датчика: плода, если она есть, иначе воздуха."""
    if "quality" not in frame.columns:
        frame, _ = quality.assess(frame, quality.QualityConfig.from_kb(kb))
    channel = "t_fruit"
    ok = quality.ok_mask(frame, "t_fruit") & frame["t_fruit"].notna().to_numpy()
    if ok.sum() < 0.5 * len(frame):
        channel = "t_air"
        ok = quality.ok_mask(frame, "t_air") & frame["t_air"].notna().to_numpy()
    series = pd.Series(frame[channel].to_numpy(dtype=float)[ok], index=pd.DatetimeIndex(frame["ts"][ok]))
    return series.resample("1h").median(), channel


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Отрезки подряд идущих истинных значений (индексы первого и последнего)."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def find_hot_spots(sensors: Mapping[str, pd.DataFrame], kb: KnowledgeBase, start=None, end=None,
                   events: Iterable = (), notes=None) -> list[HotSpot]:
    """Ищет очаги нагрева по датчикам одной камеры.

    ``sensors`` — ряды датчиков камеры в единой модели измерений, ключ — имя
    датчика (место установки). Нужны хотя бы ``hot_spot.min_sensors`` датчиков
    с данными за одни и те же часы. ``notes`` — журнал работ технолога (пары
    время, вид записи): очаг, начавшийся вскоре после загрузки, открытия двери
    или обслуживания, помечается как требующий подтверждения — на реальной
    камере такие «очаги» оказались следами перестановки контейнеров.
    """
    delta = float(kb.param("hot_spot.delta", 1.0))
    min_hours = float(kb.param("hot_spot.min_hours", 6))
    min_sensors = int(kb.param("hot_spot.min_sensors", 3))
    baseline_days = float(kb.param("hot_spot.baseline_days", 7))
    note_window = float(kb.param("hot_spot.note_window_hours", 24))
    if len(sensors) < min_sensors:
        return []

    hourly, channels = {}, {}
    for name, frame in sensors.items():
        if len(frame):
            hourly[name], channels[name] = _hourly(frame, kb)
    if len(hourly) < min_sensors:
        return []
    table = pd.DataFrame(hourly)  # строки — часы, столбцы — датчики
    if start is not None:
        table = table[table.index >= pd.Timestamp(start)]
    if end is not None:
        table = table[table.index <= pd.Timestamp(end)]
    if table.empty:
        return []
    excluded = np.zeros(len(table), dtype=bool)
    for event in events:
        if event.kind in CHAMBER_EVENTS:
            # Плюс сутки после события: камера возвращается к режиму, датчики сходятся с разной скоростью.
            excluded |= (table.index >= event.start - pd.Timedelta(hours=1)) & \
                        (table.index <= event.end + pd.Timedelta(hours=24))

    spots: list[HotSpot] = []
    values = table.to_numpy(dtype=float)
    for j, name in enumerate(table.columns):
        others = np.delete(values, j, axis=1)
        enough = np.isfinite(others).sum(axis=1) >= min_sensors - 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # часы, когда у остальных датчиков нет данных
            reference = np.where(enough, np.nanmedian(others, axis=1), np.nan)
        offset = pd.Series(values[:, j] - reference, index=table.index)
        offset[excluded] = np.nan
        # Обычное отклонение датчика — медиана за предыдущую неделю без последних суток,
        # чтобы медленный нагрев не успевал «войти» в обычное значение.
        baseline = offset.rolling(f"{baseline_days:g}D", min_periods=24).median().shift(24, freq="h")
        baseline = baseline.reindex(offset.index)
        rise = (offset - baseline).to_numpy()
        with np.errstate(invalid="ignore"):
            # Очаг — датчик, который стал теплее обычного для себя и при этом теплее остальных.
            hot = (rise > delta) & (offset.to_numpy() > 0)
        for a, b in _runs(hot):
            hours = float(b - a + 1)
            if hours < min_hours:
                continue
            spots.append(HotSpot(str(name), table.index[a], table.index[b] + pd.Timedelta(hours=1), hours,
                                 float(np.nanmax(rise[a:b + 1])), float(np.nanmax(offset.to_numpy()[a:b + 1])),
                                 channels[name], explained_by_note(table.index[a], notes, note_window)))
    spots.sort(key=lambda s: s.start)
    return spots


def hot_spot_facts(spots: Iterable[HotSpot]) -> dict:
    """Факты об очагах нагрева за период — для заключения (очаги, требующие подтверждения, не входят)."""
    spots = [s for s in spots if not s.needs_review]
    if not spots:
        return {"hot_spot_count": 0, "hot_spot_hours": 0.0}
    worst = max(spots, key=lambda s: s.rise)
    names = list(dict.fromkeys(s.sensor for s in sorted(spots, key=lambda s: -s.rise)))
    return {"hot_spot_count": len(spots), "hot_spot_hours": round(sum(s.hours for s in spots), 1),
            "hot_spot_rise_max": round(worst.rise, 2), "hot_spot_sensor": worst.sensor,
            "hot_spot_sensors": ", ".join(names)}


def current_hot_spot(spots: Iterable[HotSpot], now, tolerance_hours: float = 2.0) -> HotSpot | None:
    """Очаг, продолжающийся к моменту ``now`` (с наибольшим ростом), либо ``None``."""
    now = pd.Timestamp(now)
    ongoing = [s for s in spots if s.end >= now - pd.Timedelta(hours=tolerance_hours)]
    return max(ongoing, key=lambda s: s.rise) if ongoing else None
