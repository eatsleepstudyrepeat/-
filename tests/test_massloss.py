"""Модель транспирации: потери массы, уточнение по взвешиваниям, нормы."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from coldstore import massloss, physics, quality
from coldstore.massloss import InsufficientDataError, Weighing
from coldstore.readings import normalize_frame

START = pd.Timestamp("2025-10-01T00:00:00Z")
WINTER_COOLED = {9: 1.0, 10: 0.4, 11: 0.3, 12: 0.3, 1: 0.25, 2: 0.25, 3: 0.3, 4: 0.3, 5: 0.5, 6: 0.5}


def constant_frame(days: int, t_air: float = 1.0, rh: float = 92.0, t_fruit: float | None = 1.0,
                   step_min: int = 10) -> pd.DataFrame:
    ts = pd.date_range(START, START + pd.Timedelta(days=days), freq=f"{step_min}min")
    frame = pd.DataFrame({"ts": ts, "t_air": t_air, "rh": rh})
    if t_fruit is not None:
        frame["t_fruit"] = t_fruit + np.random.default_rng(2).normal(0, 1e-6, len(frame))
    # Небольшой шум, чтобы показания не считались «залипшими».
    frame["t_air"] += np.random.default_rng(0).normal(0, 1e-6, len(frame))
    frame["rh"] += np.random.default_rng(1).normal(0, 1e-6, len(frame))
    return normalize_frame(frame)


def test_constant_conditions_match_closed_form():
    frame = constant_frame(30)
    res = massloss.estimate(frame, start=START, mass_kg=50_000, k_t=42.0, a_w=0.98, price_per_kg=60.0)
    vpd = float(physics.vapor_pressure_deficit(1.0, 92.0, 1.0, 0.98))
    expected = 1.0 - math.exp(-42e-12 * vpd * 30 * 86400)
    assert res.loss_frac == pytest.approx(expected, rel=1e-4)
    assert res.loss_pct == pytest.approx(0.43, abs=0.02)  # порядок величины из справочных данных
    assert res.loss_kg == pytest.approx(50_000 * expected, rel=1e-4)
    assert res.loss_money == pytest.approx(res.loss_kg * 60.0)
    assert res.coverage == pytest.approx(1.0) and res.calibration == 1.0
    assert res.mean_vpd_pa == pytest.approx(vpd, rel=1e-4)
    assert massloss.monthly_rate_pct(42.0, vpd) == pytest.approx(res.loss_pct, rel=1e-4)
    # Суточная таблица: убыль растёт, последняя строка равна итогу.
    daily = res.daily
    assert len(daily) == 30 and daily.loss_pct.is_monotonic_increasing
    assert daily.loss_pct.iloc[-1] == pytest.approx(res.loss_pct, abs=1e-3)
    assert daily.mass_kg.iloc[-1] == pytest.approx(50_000 - res.loss_kg, abs=0.1)


def test_warmer_fruit_and_drier_air_increase_loss():
    base = massloss.estimate(constant_frame(10), start=START, mass_kg=1000, k_t=42.0).loss_pct
    warm = massloss.estimate(constant_frame(10, t_fruit=2.0), start=START, mass_kg=1000, k_t=42.0).loss_pct
    dry = massloss.estimate(constant_frame(10, rh=85.0), start=START, mass_kg=1000, k_t=42.0).loss_pct
    no_sensor = massloss.estimate(constant_frame(10, t_fruit=None), start=START, mass_kg=1000, k_t=42.0).loss_pct
    assert warm > base * 1.5 and dry > base * 1.8
    assert no_sensor == pytest.approx(base, rel=1e-3)  # без датчика плода берётся температура воздуха
    saturated = massloss.estimate(constant_frame(10, rh=99.5), start=START, mass_kg=1000, k_t=42.0, a_w=0.98)
    assert saturated.loss_pct == 0.0  # конденсация не даёт отрицательной убыли


def test_gaps_are_filled_and_reported():
    frame = constant_frame(20)
    hole = (frame.ts >= START + pd.Timedelta(days=5)) & (frame.ts < START + pd.Timedelta(days=9))
    res = massloss.estimate(frame[~hole].reset_index(drop=True), start=START, mass_kg=1000, k_t=42.0)
    full = massloss.estimate(frame, start=START, mass_kg=1000, k_t=42.0)
    assert res.coverage == pytest.approx(0.8, abs=0.01)
    assert res.loss_pct == pytest.approx(full.loss_pct, rel=1e-3)  # пропуск восполнен средним значением
    assert res.daily.coverage.iloc[6] == 0.0 and res.daily.vpd_pa.iloc[6] == pytest.approx(full.mean_vpd_pa, rel=1e-3)


def test_unreliable_humidity_is_excluded():
    frame = constant_frame(10)
    bad = (frame.ts >= START + pd.Timedelta(days=2)) & (frame.ts < START + pd.Timedelta(days=4))
    frame.loc[bad, "rh"] = 104.0  # датчик врёт: без исключения убыль за эти дни была бы нулевой
    assessed, _ = quality.assess(frame)
    res = massloss.estimate(assessed, start=START, mass_kg=1000, k_t=42.0)
    clean = massloss.estimate(constant_frame(10), start=START, mass_kg=1000, k_t=42.0)
    assert res.coverage == pytest.approx(0.8, abs=0.01)
    assert res.loss_pct == pytest.approx(clean.loss_pct, rel=1e-3)


def test_calculation_is_refused_without_enough_reliable_data():
    frame = constant_frame(20)
    keep = frame.ts < START + pd.Timedelta(days=6)
    with pytest.raises(InsufficientDataError, match="расчёт потерь массы невозможен"):
        massloss.estimate(frame[keep], start=START, end=START + pd.Timedelta(days=20), mass_kg=1000, k_t=42.0)
    with pytest.raises(InsufficientDataError, match="нет измерений"):
        massloss.estimate(frame, start=START + pd.Timedelta(days=40), end=START + pd.Timedelta(days=50),
                          mass_kg=1000, k_t=42.0)
    with pytest.raises(ValueError, match="больше нуля"):
        massloss.estimate(frame, start=START, mass_kg=0, k_t=42.0)


@pytest.mark.parametrize("minutes", [499, 500, 501])
def test_half_period_threshold(minutes):
    frame = constant_frame(1, step_min=1).iloc[:minutes + 1]
    args = dict(start=START, end=START + pd.Timedelta(minutes=1000), mass_kg=40000, k_t=42)
    if minutes < 500:
        with pytest.raises(InsufficientDataError, match="49,9 %"):
            massloss.estimate(frame, **args)
    else:
        assert massloss.estimate(frame, **args).coverage == pytest.approx(minutes / 1000)


def test_calibration_recovers_true_coefficient():
    frame = constant_frame(60)
    vpd = float(physics.vapor_pressure_deficit(1.0, 92.0, 1.0, 0.98))
    true_k = 58.0  # истинный коэффициент партии выше справочного

    def measured(day: float, error: float = 0.0) -> Weighing:
        return Weighing(START + pd.Timedelta(days=day), 1.0 - math.exp(-true_k * 1e-12 * vpd * day * 86400) + error)

    res = massloss.estimate(frame, start=START, mass_kg=10_000, k_t=42.0,
                            weighings=[measured(20, 2e-4), measured(40, -2e-4), measured(60)])
    assert res.calibration == pytest.approx(58 / 42, rel=0.03)
    assert res.k_t == pytest.approx(58.0, rel=0.03) and res.k_t_base == 42.0
    assert res.rmse_after < 0.05 < res.rmse_before  # расхождение с взвешиваниями уменьшилось
    assert len(res.weighings) == 3 and abs(res.weighings[-1]["difference_pct"]) < 0.05
    assert res.weighings[0]["calculated_pct"] < res.weighings[0]["measured_pct"]
    w = Weighing.from_masses("2025-10-21", 20.0, 19.9)
    assert w.loss_frac == pytest.approx(0.005) and w.ts.tzinfo is not None
    with pytest.raises(ValueError):
        Weighing.from_masses("2025-10-21", 0, 19.9)


def test_norm_for_period_is_prorated_by_days():
    norm, complete = massloss.norm_for_period("2025-10-01", "2025-12-01", WINTER_COOLED)
    assert norm == pytest.approx(0.7) and complete
    norm, _ = massloss.norm_for_period("2025-10-16T12:00:00Z", "2025-11-16", WINTER_COOLED)
    assert norm == pytest.approx(0.4 * 15.5 / 31 + 0.3 * 15 / 30)
    norm, complete = massloss.norm_for_period("2025-06-20", "2025-07-10", WINTER_COOLED)
    assert norm == pytest.approx(0.5 * 11 / 30) and not complete  # на июль нормы нет


def test_result_compares_loss_with_norm():
    res = massloss.estimate(constant_frame(61, rh=88.0), start=START, mass_kg=1000, k_t=42.0,
                            monthly_norms=WINTER_COOLED)
    assert res.norm_pct == pytest.approx(0.7, abs=0.01)
    assert res.excess_pct == pytest.approx(res.loss_pct - res.norm_pct) and res.excess_pct > 0
    assert res.daily.norm_pct.iloc[-1] == pytest.approx(res.norm_pct, abs=1e-3)
    assert res.daily.norm_pct.is_monotonic_increasing
    out = res.to_dict()
    assert "daily" not in out and out["excess_pct"] == res.excess_pct
