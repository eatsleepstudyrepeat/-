"""Разметка реальных данных, обучение с весами и проверка сомнительных событий."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from coldstore.datasets import mendeley
from coldstore.events import classifier as clf
from coldstore.events.features import FEATURES
from coldstore.simulator import EventLabel, generate_dataset

START = pd.Timestamp("2025-01-10T00:00:00Z")


def at(hours: float) -> pd.Timestamp:
    return START + pd.Timedelta(hours=hours)


# --- Журнал авторов и правило для оттаек ----------------------------------

def test_journal_rows_become_labels():
    journal = pd.DataFrame([
        {"ts": at(0), "text": "Adding bins to mid row", "kind": "loading"},
        {"ts": at(10), "text": "Door opening", "kind": "door"},
        {"ts": at(20), "text": "Increase set point", "kind": "setpoint"},
        {"ts": at(30), "text": "Power failure of cooling unit", "kind": "failure_start"},
        {"ts": at(90), "text": "Restart cooling unit", "kind": "failure_end"},
        {"ts": at(95), "text": "End of test", "kind": ""},
    ])
    labels = mendeley.journal_labels(journal)
    assert [(l.kind, l.precise) for l in labels] == [("other", False), ("door", False), ("other", True),
                                                   ("cooling_failure", True)]
    assert labels[1].start == at(9.5) and labels[1].end == at(12)
    assert labels[3].start == at(30) and labels[3].end == at(90)


def test_journal_keywords(tmp_path):
    path = tmp_path / "t9._Events.txt"
    path.write_text(
        "Date\tUnixDate\tEvent\n"
        "2025-03-31 18:30\t1743438600\t!!! Change to CEST time !!! Cooling, Ventilation and defrosting switched off\n"
        "2025-04-01 9:00\t1743490800\tAll switched on\n"
        "2025-04-03 16:00\t1743688800\tAdjust set point\n"
        "2025-04-04 12:40\t1743763200\tAdjust pre-ventilation before cooling start\n", encoding="utf-8")
    journal = mendeley.read_journal(path)
    assert list(journal["kind"]) == ["failure_start", "failure_end", "setpoint", ""]
    assert journal["ts"].iloc[0] == pd.Timestamp(1743438600, unit="s", tz="UTC")


def test_handling_near_door_is_not_a_recorded_opening(tmp_path):
    path = tmp_path / "events.txt"
    path.write_text("UnixDate\tEvent\n1729498740\tRemove door side stacks\n"
                    "1729167840\tDoor opening\n1741863600\tRe-arrange bins, door openings\n",
                    encoding="utf-8")
    journal = mendeley.read_journal(path)
    assert list(journal.kind) == ["door", "loading", "door"]
    assert [label.kind for label in mendeley.journal_labels(journal)] == ["door", "other", "door"]


def test_failure_repeated_start_does_not_shorten_outage():
    journal = pd.DataFrame([
        {"ts": at(1), "text": "Power failure", "kind": "failure_start"},
        {"ts": at(2), "text": "All off", "kind": "failure_start"},
        {"ts": at(6), "text": "All switched on", "kind": "failure_end"},
    ])
    (label,) = mendeley.journal_labels(journal)
    assert (label.start, label.end) == (at(1), at(6))


def test_defrost_rule_finds_heater_spikes():
    ts = pd.date_range(START, periods=3 * 24 * 60, freq="60s")
    rng = np.random.default_rng(0)
    temp = 1.0 + 0.4 * np.sin(np.arange(len(ts)) * 2 * np.pi / 50) + rng.normal(0, 0.03, len(ts))
    for day in range(3):  # оттайка раз в сутки: 20 мин нагрева до +9 °C
        i = day * 1440 + 600
        temp[i:i + 20] = 9.0
    temp[2000] = 6.0  # одиночный выброс — не оттайка
    frame = pd.DataFrame({"ts": ts, "t_air": temp})
    labels = mendeley.defrost_labels(frame)
    assert len(labels) == 3 and all(l.kind == "defrost" and l.source == "rule" for l in labels)
    assert abs((labels[0].start - ts[600]).total_seconds()) <= 120
    assert labels[0].end == ts[619] + pd.Timedelta(minutes=15)


@pytest.mark.realdata
def test_mendeley_labels_match_authors_schedule(mendeley_dir):
    """Число найденных правилом оттаек совпадает с расписанием из журналов авторов."""
    rows = mendeley.schedule_check(mendeley_dir)
    expected = sum(r["expected"] for r in rows if r["test"] in ("t4", "t5"))
    found = sum(r["found"] for r in rows if r["test"] in ("t4", "t5"))
    assert abs(found - expected) <= 0.1 * expected
    series = {s.name: s for s in mendeley.load_test(mendeley_dir, "t5", sensors=["LoraS", "LoraA"])}
    assert [l.kind for l in series["t5.LoraA"].labels] == ["cooling_failure", "cooling_failure"]
    assert series["t5.LoraS"].placement == "supply" and series["t5.LoraA"].placement == "container"
    assert sum(l.kind == "defrost" for l in series["t5.LoraS"].labels) >= 30


# --- Обучающая выборка с неполной разметкой и весами -----------------------

def test_partial_series_keeps_explicit_other_and_weight():
    scenario = generate_dataset(1, 10, seed=3)[0]
    defrost = next(l for l in scenario.labels if l.kind == "defrost")
    series = SimpleNamespace(frame=scenario.frame, weather=scenario.weather, partial=True, weight=7.0, name="real",
                             labels=[defrost, EventLabel("other", defrost.end + pd.Timedelta(hours=1),
                                                         defrost.end + pd.Timedelta(hours=1.1))])
    data = clf.build_training_data([series])
    assert "defrost" in set(data.y) and set(data.y) <= {"defrost", "other"}
    assert np.all(data.weights == 7.0) and data.names == {0: "real"}
    assert data.truths[0] == [("defrost", defrost.start, defrost.end)]  # «прочее» не считается событием


def test_concat_and_subset_keep_groups_apart():
    a = clf.build_training_data(generate_dataset(2, 8, seed=1))
    b = clf.build_training_data(generate_dataset(2, 8, seed=2))
    both = clf.TrainingData.concat([a, b])
    assert len(both.y) == len(a.y) + len(b.y) and len(np.unique(both.groups)) == 4
    assert len(both.truths) == 4 and len(both.weights) == len(both.y)
    first = both.subset(both.groups < 2)
    assert len(first.y) == len(a.y) and set(first.truths) == {0, 1}


def test_fit_with_weights_for_every_model_kind():
    data = clf.build_training_data(generate_dataset(3, 8, seed=5))
    weights = np.where(data.y == "door", 5.0, 1.0)
    for kind in clf.MODEL_KINDS:
        model = clf.fit(clf.make_model(kind), data.X, data.y, weights)
        assert len(model.predict(data.X[list(FEATURES)].iloc[:5])) == 5


# --- Сомнительные события ----------------------------------------------------

def features(**kw) -> pd.Series:
    row = dict.fromkeys(FEATURES, 0.0)
    row.update(kw)
    return pd.Series(row)


def test_review_reason():
    long_warm = features(dur_min=600, has_fruit=1, tf_exc_hi=0.4, tf_slope_h=0.05)
    assert clf.review_reason("cooling_failure", 0.9, long_warm) == ""
    assert "низкая уверенность" in clf.review_reason("cooling_failure", 0.35, long_warm)
    assert "короче 3 ч" in clf.review_reason("cooling_failure", 0.9, features(dur_min=90))
    assert "не росла" in clf.review_reason("cooling_failure", 0.9,
                                          features(dur_min=600, has_fruit=1, tf_exc_hi=-0.1, tf_slope_h=-0.01))
    assert clf.review_reason("defrost", 0.9, features(dur_min=20)) == ""
    assert clf.review_reason("defrost", 0.9, features(dur_min=20), review_confidence=0.95) != ""


def test_operator_note_explains_failure():
    notes = [(at(10), "setpoint"), (at(40), "loading")]
    assert "смена уставки" in clf.explained_by_note(at(15), notes)
    assert "загрузка плодов" in clf.explained_by_note(at(39.5), notes)  # запись сделана чуть позже начала
    assert clf.explained_by_note(at(30), notes) == ""
    assert clf.explained_by_note(at(15), []) == ""
    assert clf.explained_by_note(at(15), notes, window_hours=2) == ""
