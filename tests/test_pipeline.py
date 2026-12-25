"""Сквозной анализ партии и ограничения по времени (ТЗ, п. 4.1.3)."""

from __future__ import annotations

import pandas as pd
import pytest

from coldstore import massloss
from coldstore.events import classifier as clf
from coldstore.kb import KnowledgeBase
from coldstore.massloss import Weighing
from coldstore.pipeline import BatchInfo, analyze_batch, validate_batch
from coldstore.simulator import demo_scenario, generate_dataset


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


@pytest.fixture(scope="module")
def classifier() -> clf.EventClassifier:
    """Модель из поставки, а если её ещё не обучали — небольшая модель для теста."""
    if clf.DEFAULT_MODEL_PATH.exists():
        return clf.default_classifier()
    return clf.train(clf.build_training_data(generate_dataset(12, 14, seed=4)), n_splits=3)


@pytest.fixture(scope="module")
def demo():
    return demo_scenario(days=45)


def test_batch_analysis_end_to_end(kb, classifier, demo):
    start = demo.frame.ts.iloc[0]
    batch = BatchInfo("Лобо, камера 1", "lobo", start, mass_kg=40_000, price_per_kg=55.0)
    result = analyze_batch(kb, demo.frame, batch, demo.weather, classifier)

    assert result.quality.total == len(demo.frame) and result.quality.reliable_share["t_air"] > 0.9
    kinds = {e.kind for e in result.events}
    assert "defrost" in kinds and "other" not in kinds
    truth_defrosts = sum(l.kind == "defrost" for l in demo.labels)
    found_defrosts = sum(e.kind == "defrost" for e in result.events)
    assert 0.7 * truth_defrosts <= found_defrosts <= 1.2 * truth_defrosts

    loss = result.loss
    assert result.loss_error is None and loss.coverage > 0.9
    assert 0.1 < loss.loss_pct < 5.0 and loss.loss_kg == pytest.approx(40_000 * loss.loss_frac)
    assert loss.loss_money == pytest.approx(loss.loss_kg * 55.0)
    assert loss.norm_pct is not None and len(loss.daily) in (45, 46)

    conclusion = result.conclusion
    assert conclusion.verdict in ("compliant", "minor", "noncompliant")
    assert conclusion.facts["cooldown_hours"] < 48  # тёплые плоды остыли в срок
    assert conclusion.facts["n_defrost"] == found_defrosts
    assert conclusion.chain() and conclusion.text
    assert set(result.timings) == {"quality", "events", "massloss", "conclusion", "total"}
    assert result.timings["total"] < 10.0


def test_weighings_and_recorded_events_are_used(kb, classifier, demo):
    start = demo.frame.ts.iloc[0]
    base = analyze_batch(kb, demo.frame, BatchInfo("b", "lobo", start, 1000.0), classifier=classifier)
    # Взвешивание показало убыль в полтора раза больше расчётной — коэффициент уточняется.
    weighing = Weighing(demo.frame.ts.iloc[-1], 1.5 * base.loss.loss_frac)
    tuned = analyze_batch(kb, demo.frame, BatchInfo("b", "lobo", start, 1000.0, weighings=(weighing,)),
                          events=base.events)  # события взяты из журнала, распознавание не повторяется
    assert tuned.loss.calibration == pytest.approx(1.5, rel=0.02)
    assert tuned.loss.loss_pct == pytest.approx(1.5 * base.loss.loss_pct, rel=0.02)
    assert tuned.loss.weighings[0]["difference_pct"] == pytest.approx(0.0, abs=0.01)
    assert len(tuned.events) == len(base.events) and tuned.timings["events"] < 0.5

    rgs = analyze_batch(kb, demo.frame, BatchInfo("b", "lobo", start, 1000.0, controlled_atmosphere=True),
                        events=base.events)
    assert rgs.loss.norm_pct == pytest.approx(0.85 * base.loss.norm_pct, rel=1e-6)


def test_analysis_reports_missing_data_instead_of_numbers(kb, classifier, demo):
    start = demo.frame.ts.iloc[0]
    tail = demo.frame[demo.frame.ts > start + pd.Timedelta(days=35)]  # измерения есть только за последние дни
    result = analyze_batch(kb, tail, BatchInfo("b", "lobo", start, 1000.0), classifier=classifier)
    assert result.loss is None and "расчёт потерь массы невозможен" in result.loss_error
    assert result.conclusion.verdict == "insufficient"


def test_batch_input_validation():
    ok = BatchInfo("b", "lobo", "2025-10-01", 1000.0, 50.0)
    assert validate_batch(ok, today="2025-11-01") == []
    bad = BatchInfo("b", "lobo", "2025-12-01", 0.0, -1.0)
    assert validate_batch(bad, today="2025-11-01") == [
        "Масса партии должна быть больше нуля.",
        "Цена не может быть отрицательной.",
        "Дата закладки не может быть позже текущей даты.",
    ]


@pytest.mark.slow
def test_full_season_fits_time_limit(kb, classifier):
    """Полный сезон (8 месяцев, запись раз в минуту): заключение и потери — не дольше 10 с."""
    season = demo_scenario(days=240)
    assert len(season.frame) > 330_000
    batch = BatchInfo("Сезон", "idared", season.frame.ts.iloc[0], 50_000.0, 60.0)
    result = analyze_batch(kb, season.frame, batch, season.weather, classifier)
    assert result.timings["total"] < 10.0, result.timings
    assert result.loss is not None and isinstance(result.loss, massloss.MassLossResult)
