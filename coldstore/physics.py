"""Психрометрические зависимости для влажного воздуха.

Давление насыщенного пара считается по формуле Магнуса с коэффициентами
Alduchov & Eskridge (1996) — те же коэффициенты использованы авторами
датасета Mendeley при расчёте точки росы, поэтому результаты сопоставимы.

Все функции принимают числа или массивы numpy; температура в °C,
относительная влажность в процентах, давление в паскалях.
"""

from __future__ import annotations

import math

import numpy as np

MAGNUS_A = 17.625
MAGNUS_B = 243.04  # °C
MAGNUS_P0 = 610.94  # Па
R_VAPOR = 461.5  # Дж/(кг·К), газовая постоянная водяного пара


def saturation_pressure(t):
    """Давление насыщенного водяного пара над водой, Па."""
    t = np.asarray(t, dtype=float)
    return MAGNUS_P0 * np.exp(MAGNUS_A * t / (MAGNUS_B + t))


def vapor_pressure(t, rh):
    """Парциальное давление водяного пара при температуре t и влажности rh, Па."""
    return np.asarray(rh, dtype=float) / 100.0 * saturation_pressure(t)


def dew_point(t, rh):
    """Температура точки росы, °C. Для rh <= 0 возвращается NaN."""
    t = np.asarray(t, dtype=float)
    rh = np.asarray(rh, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.log(np.where(rh > 0, rh, np.nan) / 100.0) + MAGNUS_A * t / (MAGNUS_B + t)
        return MAGNUS_B * g / (MAGNUS_A - g)


def abs_humidity(t, rh):
    """Абсолютная влажность (плотность водяного пара), г/м³."""
    t = np.asarray(t, dtype=float)
    return 1000.0 * vapor_pressure(t, rh) / (R_VAPOR * (t + 273.15))


def rh_at_temperature(t_src, rh_src, t_dst):
    """Влажность, которую примет воздух (t_src, rh_src), если довести его до t_dst.

    Влагосодержание считается неизменным; результат может превышать 100 % —
    это означает конденсацию.
    """
    return 100.0 * vapor_pressure(t_src, rh_src) / saturation_pressure(t_dst)


def vapor_pressure_deficit(t_air, rh, t_fruit=None, a_w: float = 1.0):
    """Движущая сила транспирации, Па.

    ``a_w * p_s(T_плода) - rh/100 * p_s(T_воздуха)``; если температура
    поверхности плода неизвестна, вместо неё берётся температура воздуха.
    Отрицательные значения (конденсация на плодах) заменяются нулём.
    """
    t_air = np.asarray(t_air, dtype=float)
    if t_fruit is None:
        t_surface = t_air
    else:
        t_fruit = np.asarray(t_fruit, dtype=float)
        t_surface = np.where(np.isnan(t_fruit), t_air, t_fruit)
    deficit = a_w * saturation_pressure(t_surface) - vapor_pressure(t_air, rh)
    return np.where(np.isnan(deficit), np.nan, np.maximum(deficit, 0.0))


# Скалярные варианты для имитатора: вызываются сотни тысяч раз в цикле,
# поэтому обходятся без numpy.

def sat_density(t: float) -> float:
    """Плотность насыщенного пара при температуре t, г/м³ (скаляр)."""
    return 1000.0 * MAGNUS_P0 * math.exp(MAGNUS_A * t / (MAGNUS_B + t)) / (R_VAPOR * (t + 273.15))
