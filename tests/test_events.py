"""Распознавание событий: детектор, признаки, классификатор."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coldstore import events
from coldstore.events import classifier as clf
from coldstore.events.detector import Segment, cycle_period_s, detect
from coldstore.readings import seconds
from coldstore.simulator import ChamberParams, EventLabel, EventSpec, generate_dataset, simulate

H = 3600.0
START = pd.Timestamp("2025-01-10T00:00:00Z")


def hours(ts: pd.Timestamp) -> float:
    return (ts - START).total_seconds() / 3600.0


@pytest.fixture(scope="module")
def scenario():
    specs = [
        EventSpec("defrost", 30 * H, 20 * 60, intensity=3.0, tail_s=8 * 60),
        EventSpec("door", 40 * H, 10 * 60, intensity=4.0),
        EventSpec("cooling_failure", 72 * H, 24 * H),
        EventSpec("power_outage", 120 * H, 4 * H),
        EventSpec("comm_loss", 140 * H, 2 * H),
        EventSpec("spike", 160 * H, 0, intensity=3.0),
    ]
    return simulate(ChamberParams(), specs, START, 7, seed=1)


@pytest.fixture(scope="module")
def training():
    return clf.build_training_data(generate_dataset(10, 14, seed=4))


def find(segments: list[Segment], at_hours: float) -> Segment | None:
    return next((s for s in segments if hours(s.start) - 0.2 <= at_hours <= hours(s.end) + 0.2), None)


def test_cycle_period_is_estimated(scenario):
    frame = scenario.frame
    period = cycle_period_s(seconds(frame), frame["t_air"].to_numpy())
    assert period is not None and 20 * 60 < period < 4 * H
    flat = np.full(len(frame), 1.5) + np.random.default_rng(0).normal(0, 0.01, len(frame))
    assert cycle_period_s(seconds(frame), flat) is None  # циклов нет — период не определяется


def test_detector_finds_each_disturbance(scenario):
    segments = detect(scenario.frame)
    assert 6 <= len(segments) <= 8  # лишних участков почти нет

    defrost = find(segments, 30.1)
    assert defrost.trigger == "t_high" and abs(hours(defrost.start) - 30.0) < 0.1
    assert 20 <= defrost.duration_min <= 90

    assert find(segments, 40.05) is not None  # дверь

    failure = find(segments, 80.0)  # компрессор стоит сутки: рост температуры, нет холодных фаз
    assert failure.trigger in ("stall", "t_high")
    assert abs(hours(failure.start) - 72.0) < 1.5 and abs(hours(failure.end) - 96.0) < 1.5

    outage = find(segments, 122.0)
    assert outage.has_gap and 235 <= outage.gap_min <= 245
    comm = find(segments, 141.0)
    assert comm.trigger == "gap" and comm.has_gap

    spike = find(segments, 160.0)
    assert spike is not None and spike.duration_min <= 5
    # Полоса температуры перед участком соответствует работе термостата.
    assert 0.5 < defrost.base_hi - defrost.base_lo < 3.0


def test_detector_quiet_series_and_short_series():
    calm = simulate(ChamberParams(), [], START, 4, seed=2)
    assert detect(calm.frame) == []
    assert detect(calm.frame.iloc[:10]) == []


def test_detector_follows_setpoint_change():
    """После смены уставки новый режим принимается за норму, а не дробится на события."""
    shifted = simulate(ChamberParams(), [EventSpec("setpoint", 48 * H, 0, intensity=1.0)], START, 8, seed=3)
    segments = detect(shifted.frame)
    assert 1 <= len(segments) <= 4
    assert all(hours(s.start) > 47 for s in segments)
    assert max(hours(s.end) for s in segments) < 48 + 40  # через сутки-полтора детектор снова спокоен


def test_features_reflect_physics(scenario):
    segments = detect(scenario.frame)
    table = events.extract(scenario.frame, segments, scenario.weather)
    assert list(table.columns) == list(events.FEATURES) and len(table) == len(segments)
    assert not table.isna().any().any()
    row = {name: table.iloc[segments.index(find(segments, at))] for name, at in
           [("defrost", 30.1), ("failure", 80.0), ("outage", 122.0), ("comm", 141.0)]}
    assert row["defrost"].t_exc_hi > 1.5 and row["defrost"].rh_exc_lo < -2  # тепло и сухо у испарителя
    assert row["failure"].dur_min > 20 * 60
    assert row["failure"].cold_frac < 0.1 and row["failure"].tf_slope_h > 0  # плоды медленно греются
    assert row["outage"].gap_frac > 0.8 and row["comm"].gap_frac > 0.8
    assert row["outage"].t_after_gap > row["comm"].t_after_gap + 0.3  # без питания у датчика теплее
    assert table.has_weather.eq(1).all()


def test_label_segments_uses_overlap():
    def seg(a: float, b: float) -> Segment:
        return Segment(START + pd.Timedelta(hours=a), START + pd.Timedelta(hours=b), "t_high", False, 0.0,
                       1.5, 0.5, np.nan, np.nan, np.nan, np.nan)

    labels = [EventLabel("door", START + pd.Timedelta(hours=1), START + pd.Timedelta(hours=1.2)),
              EventLabel("cooling_failure", START + pd.Timedelta(hours=10), START + pd.Timedelta(hours=40))]
    got = clf.label_segments([seg(0.9, 1.6), seg(5, 6), seg(12, 39), seg(10.5, 11)], labels)
    # Получасовой обрывок суточного отказа событием не считается.
    assert got == ["door", "other", "cooling_failure", "other"]


def test_cross_validation_report(training):
    assert set(np.unique(training.y)) >= {"defrost", "door", "other"}
    assert len(training.X) == len(training.y) == len(training.groups) == len(training.segments)
    report = clf.cross_validate(training, "rf", n_splits=5)
    assert report["series"] == 10 and report["segments"] == len(training.y)
    assert report["accuracy"] > 0.8 and report["macro_f1"] > 0.5
    assert report["per_class"]["defrost"]["f1"] > 0.9
    matrix = np.array(report["confusion"]["matrix"])
    assert matrix.shape == (6, 6) and matrix.sum() == len(training.y)
    ev = report["events"]["defrost"]
    assert ev["events"] == ev["found"] + ev["missed_by_detector"] + ev["misclassified"]
    assert 0.7 < ev["recall"] <= 1.0 and 0.9 < ev["precision"] <= 1.0
    with pytest.raises(ValueError, match="не меньше двух"):
        clf.cross_validate(clf.build_training_data(generate_dataset(1, 8, seed=1)))


def test_partially_labelled_series_contributes_only_labelled_segments(scenario):
    """Реальный ряд, размеченный не полностью: неразмеченные участки в обучение не попадают."""

    class Partial:
        frame, weather, partial = scenario.frame, scenario.weather, True
        labels = [lab for lab in scenario.labels if lab.kind == "cooling_failure"]

    data = clf.build_training_data([Partial])
    assert list(data.y) == ["cooling_failure"] and len(data.X) == len(data.segments) == 1
    full = clf.build_training_data([scenario])
    assert len(full.y) >= 6 and "other" in set(full.y)


def test_other_models_are_available(training):
    for kind in ("hgb", "logreg"):
        model = clf.make_model(kind).fit(training.X, training.y)
        assert set(model.predict(training.X.iloc[:20])) <= set(clf.CLASSES)
    with pytest.raises(ValueError, match="Неизвестный вид модели"):
        clf.make_model("svm")


def test_train_save_load_and_recognize(training, scenario, tmp_path):
    model = clf.train(training, "rf", version="test-1", n_splits=3)
    assert model.metrics["model"] == "rf" and model.n_train == len(training.y)
    path = tmp_path / "models" / "clf.joblib"
    model.save(path)
    loaded = clf.EventClassifier.load(path)
    assert loaded.version == "test-1" and loaded.metrics["accuracy"] == model.metrics["accuracy"]

    found = clf.recognize(scenario.frame, scenario.weather, classifier=loaded)
    by_kind = {e.kind: e for e in found}
    assert {"defrost", "cooling_failure"} <= set(by_kind)
    assert "other" not in by_kind
    assert abs(hours(by_kind["defrost"].start) - 30.0) < 0.2 and by_kind["defrost"].confidence > 0.5
    assert by_kind["defrost"].title == "оттайка испарителя" and by_kind["defrost"].model_version == "test-1"
    assert abs(hours(by_kind["cooling_failure"].start) - 72.0) < 1.5
    everything = clf.recognize(scenario.frame, scenario.weather, classifier=loaded, include_other=True)
    assert len(everything) >= len(found)
