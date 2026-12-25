"""Физика, единая модель измерения, достоверность."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coldstore import physics, quality
from coldstore.quality import Flag
from coldstore.readings import Reading, frame_from_readings, normalize_frame

from .conftest import make_frame


def test_saturation_pressure_reference_points():
    assert physics.saturation_pressure(0.0) == pytest.approx(610.94)
    # Табличное значение при 20 °C — 2339 Па; формула Магнуса даёт погрешность < 0,5 %.
    assert physics.saturation_pressure(20.0) == pytest.approx(2339, rel=5e-3)


def test_dew_point_is_inverse_of_humidity():
    t, rh = np.array([-2.0, 1.0, 4.0, 15.0]), np.array([95.0, 90.0, 60.0, 35.0])
    td = physics.dew_point(t, rh)
    assert np.all(td < t)
    back = 100.0 * physics.saturation_pressure(td) / physics.saturation_pressure(t)
    assert back == pytest.approx(rh)
    assert physics.dew_point(5.0, 100.0) == pytest.approx(5.0)
    assert np.isnan(physics.dew_point(5.0, 0.0))


def test_vapor_pressure_deficit():
    # Насыщенный воздух и плод той же температуры: движущей силы нет.
    assert physics.vapor_pressure_deficit(1.0, 100.0) == pytest.approx(0.0)
    # Плод теплее воздуха — дефицит растёт.
    cold = physics.vapor_pressure_deficit(1.0, 92.0, 1.0)
    warm = physics.vapor_pressure_deficit(1.0, 92.0, 3.0)
    assert warm > cold > 0
    # Нет температуры плода — берётся температура воздуха; конденсация даёт 0, а не минус.
    assert physics.vapor_pressure_deficit(1.0, 92.0, np.nan) == pytest.approx(cold)
    assert physics.vapor_pressure_deficit(5.0, 99.0, 0.0) == 0.0
    assert np.isnan(physics.vapor_pressure_deficit(np.nan, 90.0))


def test_rh_at_temperature_detects_condensation():
    # Тёплый влажный наружный воздух в холодной камере пересыщается.
    assert physics.rh_at_temperature(10.0, 80.0, 0.0) > 100.0
    assert physics.rh_at_temperature(-5.0, 80.0, 1.0) < 80.0


def test_normalize_frame_sorts_dedupes_and_fills_dew_point():
    frame = pd.DataFrame({
        "ts": ["2025-01-01T00:02:00Z", "2025-01-01T00:01:00Z", "2025-01-01T00:02:00Z"],
        "t_air": [1.0, 2.0, 9.0],
        "rh": [90.0, 95.0, 50.0],
    })
    out = normalize_frame(frame)
    assert list(out.columns) == ["ts", "t_air", "t_fruit", "rh", "dew_point"]
    assert out["t_air"].tolist() == [2.0, 1.0]  # отсортировано, повтор отброшен (осталась первая запись)
    assert out["t_fruit"].isna().all()
    assert out["dew_point"].notna().all()
    assert str(out["ts"].dt.tz) == "UTC"


def test_frame_from_readings():
    ts = pd.Timestamp("2025-01-01T00:00:00Z").to_pydatetime()
    frame = frame_from_readings([Reading(ts=ts, t_air=1.5, rh=91.0)])
    assert len(frame) == 1 and frame["t_air"].iloc[0] == 1.5
    assert len(frame_from_readings([])) == 0


def test_quality_flags_rh_over_100_and_ranges():
    frame = make_frame(100)
    frame.loc[10:14, "rh"] = 103.0
    frame.loc[20, "t_air"] = 99.0
    frame.loc[30, "rh"] = -1.0
    out, report = quality.assess(normalize_frame(frame))
    q = out["quality"].to_numpy()
    assert np.all(q[10:15] & Flag.RH_OVER)
    assert q[20] & Flag.T_AIR_RANGE and q[30] & Flag.RH_RANGE
    assert report.counts["RH_OVER"] == 5
    # Недостоверен только затронутый канал.
    assert not quality.ok_mask(out, "rh")[12] and quality.ok_mask(out, "t_air")[12]
    assert report.reliable_share["rh"] == pytest.approx(0.94)
    assert "влажность выше 100 %" in quality.describe_flags(int(q[12]))


def test_quality_detects_stuck_sensor():
    frame = make_frame(600)
    frame.loc[100:399, "rh"] = 91.3  # 300 мин без изменений
    frame.loc[450:480, "t_air"] = 1.11  # 30 мин — короче порога
    out, report = quality.assess(normalize_frame(frame))
    q = out["quality"].to_numpy()
    assert np.all(q[100:400] & Flag.STUCK_RH)
    assert not np.any(q[:100] & Flag.STUCK_RH) and not np.any(q[400:] & Flag.STUCK_RH)
    assert "STUCK_T_AIR" not in report.counts


def test_quality_detects_gaps():
    frame = make_frame(300)
    frame = frame.drop(index=range(100, 160)).reset_index(drop=True)  # пропуск 61 мин
    out, report = quality.assess(normalize_frame(frame))
    assert report.counts["GAP_BEFORE"] == 1
    assert report.gap_minutes == pytest.approx(61.0)
    assert out["quality"].iloc[100] & Flag.GAP_BEFORE
    assert report.to_dict()["gaps"][0][2] == 61.0


def test_quality_stuck_run_is_broken_by_gap():
    frame = make_frame(200)
    frame["rh"] = 95.0  # датчик выдаёт одно и то же
    frame = frame.drop(index=range(50, 150)).reset_index(drop=True)
    out, _ = quality.assess(normalize_frame(frame), quality.QualityConfig(stuck_minutes=60))
    # По обе стороны пропуска серии короче часа: «залипания» нет.
    assert not np.any(out["quality"].to_numpy() & Flag.STUCK_RH)


def test_quality_config_from_kb():
    class FakeKb:
        def param(self, name, default=None):
            return {"quality.stuck_minutes": 45, "quality.rh_max": 101}.get(name, default)

    cfg = quality.QualityConfig.from_kb(FakeKb())
    assert cfg.stuck_minutes == 45.0 and cfg.rh_max == 101.0 and cfg.gap_factor == 3.0


def test_quality_empty_frame():
    out, report = quality.assess(normalize_frame(make_frame(0)))
    assert len(out) == 0 and report.total == 0
