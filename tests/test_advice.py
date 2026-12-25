"""Проверка режима, заключение по ГОСТ, очерёдность, проветривание, тревоги."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from coldstore import advice, massloss, quality
from coldstore.advice import AdviceError, batch_facts, check_alarms, check_regime, conclude, rank
from coldstore.kb import KnowledgeBase
from coldstore.readings import normalize_frame

from .conftest import make_frame

START = pd.Timestamp("2025-01-01T00:00:00Z")


@dataclass
class FakeEvent:
    kind: str
    start: pd.Timestamp
    end: pd.Timestamp
    review: str = ""


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


def series(days: float, t_air: float = 0.5, rh: float = 92.0) -> pd.DataFrame:
    """Ровный ряд с шагом 5 мин."""
    return make_frame(int(days * 288), step_s=300, t_air=t_air, rh=rh)


def span(frame: pd.DataFrame, a_h: float, b_h: float) -> pd.Series:
    return (frame.ts >= START + pd.Timedelta(hours=a_h)) & (frame.ts < START + pd.Timedelta(hours=b_h))


def put(frame: pd.DataFrame, a_h: float, b_h: float, column: str, value: float) -> None:
    """Задаёт значение на отрезке; малый шум нужен, чтобы показания не выглядели «залипшими».

    Температура плодов следует за температурой воздуха (как при долгом отклонении режима):
    иначе холодные плоды в тёплом воздухе давали бы ещё и конденсацию влаги.
    """
    mask = span(frame, a_h, b_h)
    frame.loc[mask, column] = value + np.random.default_rng(int(a_h)).normal(0, 0.02, int(mask.sum()))
    if column == "t_air" and "t_fruit" in frame.columns:
        frame.loc[mask, "t_fruit"] = frame.loc[mask, "t_air"] + 0.2


# --- Нарушения режима -----------------------------------------------------

def test_regime_is_kept(kb):
    report = check_regime(normalize_frame(series(10)), kb.variety("lobo"), kb, START)
    assert report.violations == [] and report.coverage > 0.99
    facts = report.facts()
    assert facts["violation_count"] == 0 and facts["violation_share"] == 0 and facts["t_high_count"] == 0
    assert facts["cooldown_hours"] == 0 and facts["swing_days"] == 0
    assert (facts["t_min"], facts["t_max"], facts["rh_min"], facts["rh_max"]) == (0, 1, 90, 95)


def test_long_excursions_are_violations_and_short_are_not(kb):
    frame = series(10)
    put(frame, 72, 77, "t_air", 3.0)  # пять часов на 2 °C выше верхней границы
    put(frame, 100, 100.4, "t_air", 6.0)  # 25 минут: оттайка или дверь — не нарушение
    put(frame, 150, 156, "rh", 84.0)  # шесть часов сухого воздуха
    put(frame, 200, 204, "t_air", -1.2)  # четыре часа ниже нижней границы
    events = [FakeEvent("cooling_failure", START + pd.Timedelta(hours=71), START + pd.Timedelta(hours=77))]
    report = check_regime(normalize_frame(frame), kb.variety("lobo"), kb, START, events=events)
    kinds = [v.kind for v in report.violations]
    assert kinds == ["t_high", "rh_low", "t_low"]
    high, dry, low = report.violations
    assert 4.5 < high.hours < 6.0 and high.extreme == pytest.approx(2.0, abs=0.1) and high.limit == 1
    assert high.cause == "cooling_failure" and dry.cause == ""
    assert high.title == "температура выше допустимой"
    assert 5.0 < dry.hours < 7.0 and dry.extreme == pytest.approx(6.0, abs=0.3)
    assert low.extreme == pytest.approx(1.2, abs=0.1)
    facts = report.facts()
    assert facts["violation_count"] == 3 and 14 < facts["violation_hours"] < 18
    assert facts["violation_share"] == pytest.approx(100 * facts["violation_hours"] / 240, abs=0.1)
    assert 4.5 < facts["explained_hours"] < 6.0  # нарушение температуры объяснено распознанным событием


def test_tolerance_and_unreliable_data(kb):
    frame = series(6, t_air=1.3)  # выше границы 1 °C, но в пределах погрешности измерения 0,5 °C
    frame.loc[span(frame, 48, 60), "rh"] = 104.0  # датчик влажности врёт
    assessed, _ = quality.assess(normalize_frame(frame))
    report = check_regime(assessed, kb.variety("lobo"), kb, START)
    assert report.violations == []  # недостоверная влажность нарушением не считается


def test_cooldown_after_loading(kb):
    frame = series(8)
    hours = (frame.ts - START).dt.total_seconds() / 3600.0
    frame["t_air"] += np.maximum(8.0 - hours * 8.0 / 30.0, 0.0)  # плоды остывают 30 часов
    fast = check_regime(normalize_frame(frame), kb.variety("lobo"), kb, START)
    assert 24 < fast.cooldown_hours < 31 and fast.violations == []

    slow = series(8)
    slow["t_air"] += np.maximum(8.0 - hours * 8.0 / 90.0, 0.0)  # 90 часов — дольше нормативных двух суток
    report = check_regime(normalize_frame(slow), kb.variety("lobo"), kb, START)
    assert report.cooldown_hours > 48
    assert [v.kind for v in report.violations] == ["t_high"]
    assert report.violations[0].start == pytest.approx(START + pd.Timedelta(hours=48), abs=pd.Timedelta(minutes=10))


def test_staged_regime_and_daily_swing(kb):
    frame = series(80, t_air=3.0)
    report = check_regime(normalize_frame(frame), kb.variety("jonathan"), kb, START)
    # Первый месяц 2–4 °C, второй 1–3 °C — норма; с 61-х суток 0–2 °C — нарушение.
    assert len(report.violations) == 1 and report.violations[0].kind == "t_high"
    assert report.violations[0].start == pytest.approx(START + pd.Timedelta(days=60), abs=pd.Timedelta(hours=1))
    assert report.violations[0].limit == 2 and report.limits[:2] == (0, 2)

    wavy = series(6)
    hours = (wavy.ts - START).dt.total_seconds() / 3600.0
    wavy["t_air"] = 0.5 + 1.6 * np.sin(2 * np.pi * hours / 24.0)  # суточный ход ±1,6 °C
    swing = check_regime(normalize_frame(wavy), kb.variety("banan_zimniy"), kb, START)
    assert swing.swing_max == pytest.approx(3.0, abs=0.2) and swing.swing_days >= 5


# --- Заключение -----------------------------------------------------------

def test_conclusion_compliant(kb):
    result = conclude(kb, kb.variety("lobo"), normalize_frame(series(10)), START)
    assert result.verdict == "compliant" and result.verdict_title == "режим соблюдён"
    assert "соответствует ГОСТ 27819-88" in result.text and result.findings == []
    assert [line[:16] for line in result.chain()] == ["1. Правило C90 «"]


def test_conclusion_minor_and_noncompliant(kb):
    frame = series(30)
    put(frame, 72, 77, "t_air", 2.2)
    minor = conclude(kb, kb.variety("lobo"), normalize_frame(frame), START)
    assert minor.verdict == "minor" and [f.code for f in minor.findings] == ["t_high"]
    assert "нарушений — 1" in minor.findings[0].text and len(minor.violations) == 1

    put(frame, 200, 320, "t_air", 4.5)  # пять суток без охлаждения
    events = [
        FakeEvent("cooling_failure", START + pd.Timedelta(hours=199), START + pd.Timedelta(hours=320)),
        FakeEvent("cooling_failure", START + pd.Timedelta(hours=72), START + pd.Timedelta(hours=77), "смена уставки"),
    ]
    loss = massloss.estimate(normalize_frame(frame), start=START, mass_kg=1000, k_t=42,
                             monthly_norms={1: 0.05})
    bad = conclude(kb, kb.variety("lobo"), normalize_frame(frame), START, events=events, loss=loss)
    assert bad.verdict == "noncompliant"
    codes = [f.code for f in bad.findings]
    assert {"t_high", "t_high_severe", "share", "cause_failure", "loss_excess"} <= set(codes)
    assert bad.facts["n_cooling_failure"] == 1 and bad.facts["failure_hours"] == pytest.approx(121.0)
    assert bad.chain()[-1].startswith(f"{len(bad.chain())}. Правило C92")


def test_conclusion_refused_without_data(kb):
    frame = series(4)
    result = conclude(kb, kb.variety("lobo"), normalize_frame(frame), START, end=START + pd.Timedelta(days=20))
    assert result.verdict == "insufficient" and result.verdict_title == "недостаточно данных"
    assert "не может быть сделано" in result.text


# --- Очерёдность реализации ----------------------------------------------

def test_ranking_orders_batches_with_reasons(kb):
    now = pd.Timestamp("2025-04-01T00:00:00Z")
    lossy = massloss.MassLossResult(START, now, 1000, 42, 42, 1.0, 1.0, 0.02, 20, 2.0, 0, 40.0, norm_pct=1.2)
    batches = [
        ("fresh", "Айдаред, камера 3", batch_facts(kb.variety("idared"), "2025-02-20", now)),
        ("expired", "Мелба, камера 1", batch_facts(kb.variety("melba"), "2024-12-01", now)),
        ("lossy", "Голден, камера 2", batch_facts(kb.variety("golden_delicious"), "2025-01-01", now, loss=lossy,
                                                    events=[FakeEvent("cooling_failure", now - pd.Timedelta(days=5),
                                                                      now - pd.Timedelta(days=4))], t_now=1.5)),
    ]
    ranked = rank(kb, batches)
    assert [b.batch_id for b in ranked] == ["expired", "lossy", "fresh"]
    assert [b.position for b in ranked] == [1, 2, 3]
    first, second, last = ranked
    assert first.score > second.score > last.score > 0
    assert [r.code for r in first.reasons][:2] == ["expired", "shelf_used"]
    assert "истёк 60 сут назад" in first.reasons[0].text
    assert {"loss_excess", "recent_failure", "warm_now"} <= {r.code for r in second.reasons}
    assert second.facts["excess_pct"] == pytest.approx(0.8)
    assert [r.code for r in last.reasons] == ["shelf_used"]
    assert first.chain()[0].startswith("1. Правило R10")


# --- Проветривание --------------------------------------------------------

def forecast(now: pd.Timestamp, blocks: list[tuple[int, float, float]]) -> pd.DataFrame:
    """Прогноз из блоков (часов, температура, точка росы)."""
    rows, ts = [], now.floor("h")
    for hours, t_out, dew in blocks:
        for _ in range(hours):
            rows.append({"ts": ts, "t_air": t_out, "dew_point": dew, "rh": 80.0})
            ts += pd.Timedelta(hours=1)
    return normalize_frame(pd.DataFrame(rows))


def test_ventilation_hours_and_window(kb):
    now = pd.Timestamp("2025-03-10T05:20:00Z")
    weather = forecast(now, [(7, 9.0, 6.0), (10, 2.0, -0.5), (12, -4.0, -8.0)])
    result = advice.advise(kb, kb.variety("lobo"), weather, now, t_room=1.0, t_surface=1.2)
    statuses = [h.status for h in result.hours]
    assert len(statuses) == 24
    assert statuses[:6] == ["forbidden"] * 6  # тёплый влажный воздух: точка росы выше температуры плодов
    assert statuses[6:16] == ["allowed"] * 10
    assert statuses[16:] == ["limited"] * 8  # морозный сухой воздух
    assert "выпадет влага" in result.hours[0].reasons[0]
    assert result.hours[20].inference.steps[0].rule_id == "V22" and result.hours[20].rh_after < 75
    assert result.best == (pd.Timestamp("2025-03-10T12:00:00Z"), pd.Timestamp("2025-03-10T22:00:00Z"))
    assert "с 10.03 12:00 до 10.03 22:00 (10 ч)" in result.text
    assert result.facts["allowed_hours"] == 10 and result.facts["forbidden_hours"] == 6
    chain = result.chain()
    assert len(chain) == 3 and "недопустимо (правила V10)" in chain[0] and "допустимо (правила V90)" in chain[1]
    local = advice.advise(kb, kb.variety("lobo"), weather, now, t_room=1.0, tz="Europe/Moscow")
    assert "с 10.03 15:00" in local.text  # время в поясе объекта


def test_ventilation_forbidden_all_day_and_missing_forecast(kb):
    now = pd.Timestamp("2025-05-10T00:00:00Z")
    hot = advice.advise(kb, kb.variety("lobo"), forecast(now, [(30, 18.0, 10.0)]), now, t_room=1.0)
    assert hot.best is None and hot.windows == [] and hot.text.startswith("В ближайшие 24 ч проветривание недопустимо")
    with pytest.raises(AdviceError, match="Нет прогноза"):
        advice.advise(kb, kb.variety("lobo"), forecast(now, [(10, 2.0, 0.0)]), now, t_room=1.0)
    with pytest.raises(AdviceError, match="Нет достоверной температуры"):
        advice.advise(kb, kb.variety("lobo"), forecast(now, [(30, 2.0, 0.0)]), now, t_room=float("nan"))


# --- Тревоги --------------------------------------------------------------

def test_no_alarms_in_normal_state(kb):
    frame = normalize_frame(series(2))
    alarms, inference = check_alarms(kb, kb.variety("lobo"), frame, frame.ts.iloc[-1] + pd.Timedelta(minutes=5))
    assert alarms == [] and inference.facts["minutes_since_last"] == 5


def test_alarms_for_temperature_data_and_events(kb):
    frame = series(2)
    put(frame, 45, 48, "t_air", 3.4)  # последние три часа тепло
    put(frame, 40, 48, "rh", 85.0)
    frame = normalize_frame(frame)
    last = frame.ts.iloc[-1]
    events = [FakeEvent("cooling_failure", last - pd.Timedelta(hours=3), last)]
    alarms, inference = check_alarms(kb, kb.variety("lobo"), frame, last + pd.Timedelta(minutes=45), events)
    got = {(a.code, a.level) for a in alarms}
    assert got == {("no_data", "warning"), ("t_high", "critical"), ("rh_low", "warning"),
                   ("cooling_failure", "critical")}
    assert inference.facts["t_over_minutes"] >= 170 and inference.facts["active_event"] == "cooling_failure"
    text = next(a.text for a in alarms if a.code == "t_high")
    assert "выше допустимую 1 °C" in text or "превышает допустимую 1 °C" in text
    late, _ = check_alarms(kb, kb.variety("lobo"), frame, last + pd.Timedelta(hours=6))
    assert ("no_data", "critical") in {(a.code, a.level) for a in late}


def test_alarm_for_stuck_sensor(kb):
    frame = series(1)
    frame.loc[span(frame, 18, 24), "rh"] = 91.0
    assessed, _ = quality.assess(normalize_frame(frame), quality.QualityConfig.from_kb(kb))
    alarms, _ = check_alarms(kb, kb.variety("lobo"), assessed, assessed.ts.iloc[-1])
    assert [(a.code, a.level) for a in alarms] == [("sensor", "warning")]
    assert "влажность" in alarms[0].text
