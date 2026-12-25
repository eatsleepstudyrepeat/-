"""Конденсация влаги на плодах и очаг нагрева в камере."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from coldstore.advice import batch_facts, check_alarms, check_regime, conclude, find_hot_spots, rank
from coldstore.kb import KnowledgeBase
from coldstore.pipeline import BatchInfo, analyze_batch
from coldstore.readings import normalize_frame

from .conftest import make_frame

START = pd.Timestamp("2025-01-01T00:00:00Z")


@dataclass
class FakeEvent:
    kind: str
    start: pd.Timestamp
    end: pd.Timestamp


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


def at(hours: float) -> pd.Timestamp:
    return START + pd.Timedelta(hours=hours)


def span(frame: pd.DataFrame, a_h: float, b_h: float) -> pd.Series:
    return (frame.ts >= at(a_h)) & (frame.ts < at(b_h))


def warm_air(frame: pd.DataFrame, a_h: float, b_h: float, t_air: float = 4.0, rh: float = 95.0) -> None:
    """Воздух быстро потеплел и увлажнился, а плоды остались холодными — как после оттайки."""
    mask = span(frame, a_h, b_h)
    noise = np.random.default_rng(int(a_h)).normal(0, 0.03, int(mask.sum()))
    frame.loc[mask, "t_air"] = t_air + noise
    frame.loc[mask, "rh"] = rh + noise


# --- Конденсация -----------------------------------------------------------

def test_no_condensation_in_normal_storage(kb):
    frame = normalize_frame(make_frame(2 * 288, step_s=300, t_air=0.5))
    regime = check_regime(frame, kb.variety("lobo"), kb, START)
    assert regime.condensation == [] and regime.facts()["condensation_count"] == 0
    conclusion = conclude(kb, kb.variety("lobo"), frame, START, regime=regime)
    assert conclusion.verdict == "compliant"
    assert "condensation" not in {f.code for f in conclusion.findings}


def test_condensation_found_with_cause(kb):
    frame = make_frame(2 * 288, step_s=300, t_air=0.5)
    warm_air(frame, 20, 20.75)  # 45 мин: для нарушения температуры мало (60 мин), для конденсации достаточно
    frame = normalize_frame(frame)
    events = [FakeEvent("defrost", at(19.9), at(20.8))]
    regime = check_regime(frame, kb.variety("lobo"), kb, START, events=events)
    assert regime.violations == []
    assert len(regime.condensation) == 1
    wet = regime.condensation[0]
    assert wet.kind == "condensation" and wet.cause == "defrost" and 0.5 < wet.hours < 1.0
    assert wet.extreme > 2.0  # точка росы около 3,3 °C при температуре плодов 0,7 °C

    conclusion = conclude(kb, kb.variety("lobo"), frame, START, events=events, regime=regime)
    codes = {f.code for f in conclusion.findings}
    assert {"condensation", "condensation_cause"} <= codes
    assert conclusion.verdict == "minor" and conclusion.condensation == regime.condensation
    cause = next(f.text for f in conclusion.findings if f.code == "condensation_cause")
    assert "оттайка испарителя" in cause
    assert "C23" in "\n".join(conclusion.chain())


def test_condensation_needs_fruit_sensor(kb):
    frame = make_frame(288, step_s=300).drop(columns="t_fruit")
    regime = check_regime(normalize_frame(frame), kb.variety("lobo"), kb, START)
    assert regime.condensation is None and "condensation_count" not in regime.facts()


def test_condensation_alarm(kb):
    frame = make_frame(288, step_s=300, t_air=0.5)
    warm_air(frame, 23.25, 24)
    frame = normalize_frame(frame)
    last = frame.ts.iloc[-1]
    alarms, inference = check_alarms(kb, kb.variety("lobo"), frame, last)
    assert [(a.code, a.level) for a in alarms] == [("condensation", "warning")]
    assert inference.facts["condensation_minutes"] >= 30
    assert "выпадает влага" in alarms[0].text


# --- Очаг нагрева ----------------------------------------------------------

OFFSETS = {"A": -0.5, "B": 0.0, "C": 0.4, "D": 0.8}  # постоянные поправки на место установки


def chamber(days: float = 10, hot: str | None = "C", rise: float = 2.0, rise_from_h: float = 8 * 24,
            common: float = 0.0) -> dict[str, pd.DataFrame]:
    """Четыре датчика камеры; у датчика ``hot`` с ``rise_from_h`` часа температура растёт на ``rise`` за 12 ч."""
    sensors = {}
    for i, (name, offset) in enumerate(OFFSETS.items()):
        frame = make_frame(int(days * 144), step_s=600, t_air=0.5 + offset, seed=i)
        hours = (frame.ts - START).dt.total_seconds() / 3600.0
        if common:
            frame["t_air"] += common * np.clip((hours - rise_from_h) / 12.0, 0, 1)
            frame["t_fruit"] += common * np.clip((hours - rise_from_h) / 12.0, 0, 1)
        if name == hot:
            frame["t_fruit"] += rise * np.clip((hours - rise_from_h) / 12.0, 0, 1)
        sensors[name] = normalize_frame(frame)
    return sensors


def test_no_hot_spot_with_constant_offsets_or_common_warming(kb):
    assert find_hot_spots(chamber(hot=None), kb) == []
    assert find_hot_spots(chamber(hot=None, common=3.0), kb) == []  # теплеет вся камера — это не очаг


def test_hot_spot_found(kb):
    spots = find_hot_spots(chamber(), kb)
    assert len(spots) == 1
    spot = spots[0]
    assert spot.sensor == "C" and spot.channel == "t_fruit" and not spot.needs_review
    assert 1.5 < spot.rise < 2.3 and spot.hours >= 24
    assert spot.start >= at(8 * 24)


def test_hot_spot_needs_review_after_loading_and_ignored_during_failure(kb):
    sensors = chamber()
    notes = [(at(8 * 24 - 2), "loading")]
    spots = find_hot_spots(sensors, kb, notes=notes)
    assert len(spots) == 1 and "загрузка плодов" in spots[0].review
    failure = [FakeEvent("cooling_failure", at(8 * 24 - 1), at(10 * 24))]
    assert find_hot_spots(sensors, kb, events=failure) == []
    assert find_hot_spots({k: sensors[k] for k in "AB"}, kb) == []  # двух датчиков мало


def test_hot_spot_alarms(kb):
    variety = kb.variety("lobo")
    sensors = chamber()
    frame = sensors["B"]
    now = frame.ts.iloc[-1]
    alarms, inference = check_alarms(kb, variety, frame, now, sensors=sensors)
    assert [(a.code, a.level) for a in alarms] == [("hot_spot", "warning")]
    assert inference.facts["hot_spot_now"] == "C" and "«C»" in alarms[0].text

    strong = chamber(rise=4.0)
    alarms, _ = check_alarms(kb, variety, strong["B"], now, sensors=strong)
    assert [(a.code, a.level) for a in alarms] == [("hot_spot", "critical")]

    alarms, _ = check_alarms(kb, variety, frame, now, sensors=sensors, notes=[(at(8 * 24 - 2), "loading")])
    assert [(a.code, a.level) for a in alarms] == [("hot_spot", "info")]


def test_hot_spot_in_batch_analysis_and_ranking(kb):
    sensors = chamber()
    batch = BatchInfo("Лобо, камера 2", "lobo", START, mass_kg=40_000, price_per_kg=55.0)
    result = analyze_batch(kb, sensors["B"], batch, events=[], sensors=sensors)
    conclusion = result.conclusion
    assert [s.sensor for s in conclusion.hot_spots] == ["C"]
    finding = next(f for f in conclusion.findings if f.code == "hot_spot")
    assert "«C»" in finding.text and "осмотрите" in finding.text
    assert conclusion.verdict == "compliant"  # очаг — замечание к продукции, а не нарушение режима ГОСТ

    single = analyze_batch(kb, sensors["B"], batch, events=[])
    assert "hot_spot_count" not in single.conclusion.facts  # один датчик — очаги не искались

    now = sensors["B"].ts.iloc[-1]
    ranked = rank(kb, [
        (1, "с очагом", batch_facts(kb.variety("lobo"), START, now, conclusion=conclusion)),
        (2, "без очага", batch_facts(kb.variety("lobo"), START, now, conclusion=single.conclusion)),
    ])
    assert ranked[0].name == "с очагом" and "hot_spot" in {r.code for r in ranked[0].reasons}
