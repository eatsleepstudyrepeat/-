"""Генератор сценариев: случайные камеры, расписания событий, наборы данных."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .chamber import ChamberParams, EventSpec, Scenario, make_weather, simulate

HOUR = 3600.0
DAY = 86400.0


def random_params(rng: np.random.Generator, container_share: float = 0.0) -> ChamberParams:
    """Случайная камера: разные уставки, инерционность, датчики и регистраторы.

    С вероятностью ``container_share`` датчик стоит внутри контейнера с плодами:
    показания сглажены и запаздывают, часть записей теряется (как у беспроводных
    датчиков в контейнерах датасета Mendeley).
    """
    params = ChamberParams(
        setpoint=float(rng.uniform(-0.5, 2.5)),
        diff=float(rng.uniform(0.6, 1.6)),
        tau_af_h=float(rng.uniform(0.3, 0.7)),
        cap_ratio=float(rng.uniform(20.0, 40.0)),
        tau_wall_h=float(rng.uniform(5.0, 18.0)),
        tau_cool_h=float(rng.uniform(0.5, 1.4)),
        evap_dt=float(rng.uniform(4.0, 8.0)),
        tau_h_h=float(rng.uniform(0.3, 1.0)),
        tau_dehum_h=float(rng.uniform(0.6, 2.2)),
        fan_off_factor=float(rng.uniform(0.08, 0.3)),
        a_w=float(rng.uniform(0.975, 0.995)),
        q_fan=float(rng.uniform(0.3, 1.5)),
        vent_cap=float(rng.uniform(5.0, 12.0)),
        wall_weight=float(rng.uniform(0.2, 0.6)),
        t_building=float(rng.uniform(8.0, 15.0)),
        rh_building=float(rng.uniform(45.0, 70.0)),
        step_s=int(rng.choice([60, 60, 120, 150, 300])),
        noise_t=float(rng.uniform(0.01, 0.05)),
        noise_rh=float(rng.uniform(0.1, 0.6)),
        resolution_t=float(rng.choice([0.01, 0.05, 0.1])),
        resolution_rh=float(rng.choice([0.1, 0.5, 1.0])),
        surf_beta=float(rng.uniform(0.1, 0.5)),
        rh_offset=float(rng.normal(0.0, 1.0)),
        rh_sat_gain=float(rng.uniform(0.0, 0.6)),
        has_fruit_sensor=bool(rng.random() < 0.85),
        evap_influence=float(rng.uniform(0.1, 0.7)),
        supply_cool_dt=float(rng.uniform(1.5, 4.0)),
        supply_heat_dt=float(rng.uniform(6.0, 16.0)),
        defrost_humid=float(rng.uniform(0.3, 0.8)),
    )
    if container_share > 0 and rng.random() < container_share:
        params.container_lag_h = float(rng.uniform(1.0, 8.0))
        params.evap_influence = 0.0
        params.packet_loss = float(rng.uniform(0.03, 0.25))
        params.has_fruit_sensor = True
    return params


def _loguniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def random_events(rng: np.random.Generator, days: float, rates: dict[str, float] | None = None) -> list[EventSpec]:
    """Случайное расписание событий и помех.

    ``rates`` — среднее число событий: ``door`` и ``ventilation`` в сутки,
    остальные на 30 суток. События не накладываются друг на друга ближе
    чем на 30 мин: так у каждого интервала ряда остаётся одна метка.
    """
    r = {"door": rng.uniform(0.5, 4.0), "ventilation": rng.uniform(0.2, 1.0), "cooling_failure": 3.5,
         "power_outage": 3.0, "comm_loss": 2.0, "spike": 3.0, "setpoint": 0.7, "stuck": 1.0}
    r.update(rates or {})
    total = days * DAY
    months = days / 30.0
    events: list[EventSpec] = []
    busy: list[tuple[float, float]] = []
    margin = 30 * 60.0

    def place(kind: str, start: float, duration: float, **kw) -> bool:
        end = start + duration + kw.get("tail_s", 0.0)
        if start < 6 * HOUR or end > total - 2 * HOUR:  # начало ряда нужно детектору для базового уровня
            return False
        if any(start < b + margin and end > a - margin for a, b in busy):
            return False
        busy.append((start, end))
        events.append(EventSpec(kind, start, duration, **kw))
        return True

    # Сначала редкие и длинные события, затем частые.
    for _ in range(rng.poisson(r["cooling_failure"] * months)):
        place("cooling_failure", rng.uniform(0, total), _loguniform(rng, 3 * HOUR, 72 * HOUR))
    for _ in range(rng.poisson(r["power_outage"] * months)):
        place("power_outage", rng.uniform(0, total), _loguniform(rng, 1 * HOUR, 12 * HOUR))
    for _ in range(rng.poisson(r["comm_loss"] * months)):
        place("comm_loss", rng.uniform(0, total), _loguniform(rng, 0.25 * HOUR, 8 * HOUR))
    for _ in range(rng.poisson(r["setpoint"] * months)):
        place("setpoint", rng.uniform(0, total), 6 * HOUR, intensity=float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)))
    for _ in range(rng.poisson(r["ventilation"] * days)):
        # Проветривают чаще ранним утром и вечером, когда наружный воздух холоднее.
        hour = rng.choice([rng.uniform(4, 9), rng.uniform(19, 23), rng.uniform(0, 24)], p=[0.45, 0.3, 0.25])
        place("ventilation", int(rng.integers(0, int(days))) * DAY + hour * HOUR,
              rng.uniform(30, 90) * 60.0, intensity=float(rng.uniform(1.5, 5.0)))
    for _ in range(rng.poisson(r["door"] * days)):
        # Двери открывают в рабочее время.
        place("door", int(rng.integers(0, int(days))) * DAY + rng.uniform(7, 19) * HOUR,
              _loguniform(rng, 2 * 60.0, 20 * 60.0), intensity=float(rng.uniform(1.0, 6.0)))

    # Оттайка идёт по расписанию контроллера; при отказе или без питания её нет.
    per_day = int(rng.choice([1, 2, 3, 4, 6]))
    heat = rng.uniform(10, 30) * 60.0
    drip = rng.uniform(5, 12) * 60.0
    power = float(rng.uniform(1.0, 5.0))
    first = rng.uniform(0, DAY / per_day)
    for k in range(int(days * per_day) + 1):
        place("defrost", first + k * DAY / per_day + rng.uniform(-90, 90), heat, intensity=power, tail_s=drip)

    # Помехи датчиков не мешают событиям и могут с ними совпадать.
    for _ in range(rng.poisson(r["spike"] * months)):
        events.append(EventSpec("spike", rng.uniform(6 * HOUR, total - HOUR), 0.0,
                                intensity=float(rng.choice([-1, 1]) * rng.uniform(1.5, 6.0))))
    for _ in range(rng.poisson(r["stuck"] * months)):
        events.append(EventSpec("stuck", rng.uniform(6 * HOUR, total - 30 * HOUR), _loguniform(rng, 4 * HOUR, 24 * HOUR),
                                channel=str(rng.choice(["t_air", "rh", "rh", "t_fruit"]))))
    return sorted(events, key=lambda e: e.start_s)


def generate_dataset(n_scenarios: int = 60, days: float = 30.0, seed: int = 0,
                     start: str = "2025-01-10T00:00:00Z", container_share: float = 0.0) -> list[Scenario]:
    """Набор независимых размеченных сценариев.

    Каждый сценарий — отдельная «камера» со своими параметрами. При
    перекрёстной проверке сценарии целиком попадают либо в обучающую, либо
    в проверочную часть (группы для GroupKFold). ``container_share`` — доля
    сценариев с датчиком внутри контейнера (см. ``random_params``).
    """
    result = []
    for k in range(n_scenarios):
        rng = np.random.default_rng([seed, k])
        params = random_params(rng, container_share)
        events = random_events(rng, days)
        t0 = pd.Timestamp(start) + pd.Timedelta(days=int(rng.integers(0, 60)))
        result.append(simulate(params, events, t0, days, seed=int(rng.integers(0, 2**31)), name=f"sim-{seed}-{k:03d}"))
    return result


def demo_scenario(days: float = 150.0, start: str = "2025-10-01T00:00:00Z", seed: int = 7,
                  keep_truth: bool = False, *, temperature_range: tuple[float, float] = (0.0, 1.0)) -> Scenario:
    """Сценарий для демонстрационного режима: сезон хранения одной камеры.

    Плоды закладываются тёплыми и охлаждаются первые сутки; далее обычная
    работа с редкими отказами, проветриваниями и открытиями дверей.
    Термостат настроен около середины начального диапазона хранения сорта.
    """
    rng = np.random.default_rng(seed)
    lower, upper = temperature_range
    center = (lower + upper) / 2.0
    diff = min(max(upper - lower, 0.5), 1.0)
    params = ChamberParams(setpoint=center - diff / 2.0, diff=diff, fruit_t0=7.0, step_s=60, evap_influence=0.45,
                           rh_sat_gain=0.35, tau_wall_h=9.0, tau_cool_h=0.8)
    events = random_events(rng, days, rates={"door": 1.2, "ventilation": 0.4, "cooling_failure": 0.5,
                                             "power_outage": 0.4, "comm_loss": 0.6, "setpoint": 0.0,
                                             "spike": 1.0, "stuck": 0.4})
    weather = make_weather(start, days, rng, seasonal=True)
    return simulate(params, events, start, days, seed=seed, weather=weather, keep_truth=keep_truth, name="demo")
