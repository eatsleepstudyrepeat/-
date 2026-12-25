"""Имитационная модель камеры хранения.

Сосредоточенная тепло-влажностная модель с двумя тепловыми узлами
(воздух камеры и масса плодов) и одним влажностным (плотность водяного
пара в воздухе). Шаг интегрирования 30 с, постоянные времени заданы в часах.

Воздух:  dT/dt  = (T_огр − T)/τ_огр + (T_пл − T)/τ_вп + [компрессор](T_исп − T)/τ_охл
                  + q_вент + q_оттайки + n_двери(T_коридора − T) + n_проветр(T_нар − T)
Плоды:   dT_пл/dt = (T − T_пл)/(τ_вп·C) + q_дыхания
Влага:   dρ/dt  = (a_w·ρ_нас(T_пл) − ρ)/τ_исп − [компрессор]max(ρ − ρ_нас(T_исп), 0)/τ_осуш
                  + n_двери(ρ_коридора − ρ) + n_проветр(ρ_нар − ρ)

Термостат двухпозиционный: компрессор включается выше ``setpoint + diff`` и
выключается ниже ``setpoint``. Датчик воздуха может стоять вблизи
воздухоохладителя (``evap_influence``): тогда в его показаниях видны фазы
охлаждения и нагрев при оттайке — так ведёт себя датчик подачи в реальной
камере из датасета Mendeley.

Модель не претендует на точный расчёт конкретной камеры: её задача —
давать правдоподобные по форме ряды с известными моментами событий.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .. import physics
from ..readings import TS, normalize_frame, seconds

DT_S = 30  # шаг интегрирования, с

#: События, которые распознаёт классификатор (ТЗ, п. 4.1.1.1).
EVENT_KINDS = ("defrost", "door", "ventilation", "cooling_failure", "power_outage")
#: Помехи, не являющиеся событиями в камере.
FAULT_KINDS = ("comm_loss", "spike", "setpoint", "stuck")


@dataclass
class ChamberParams:
    """Параметры камеры, холодильной установки и датчиков."""

    setpoint: float = 0.5  # температура выключения компрессора, °C
    diff: float = 1.0  # дифференциал термостата, K
    tau_af_h: float = 0.5  # теплообмен воздух — плоды, ч
    cap_ratio: float = 28.0  # теплоёмкость плодов / теплоёмкость воздуха
    tau_wall_h: float = 10.0  # теплопритоки через ограждения, ч
    tau_cool_h: float = 1.0  # действие воздухоохладителя, ч
    evap_dt: float = 6.0  # испаритель холоднее уставки на, K
    tau_h_h: float = 0.6  # испарение влаги с плодов, ч
    tau_dehum_h: float = 1.2  # осушение на испарителе, ч
    a_w: float = 0.98  # активность воды на поверхности плода
    q_resp: float = 0.006  # тепло дыхания, K/ч (в единицах нагрева плодов)
    q_fan: float = 1.0  # тепло вентиляторов воздухоохладителя, K/ч (в единицах нагрева воздуха)
    vent_cap: float = 8.0  # при проветривании приток дросселируют: наружный воздух меняет
    #                        температуру воздуха камеры не быстрее, чем на столько K/ч
    fan_off_factor: float = 0.15  # ослабление обмена воздух — плоды без вентиляторов
    wall_weight: float = 0.4  # доля наружной температуры в температуре за ограждениями
    t_building: float = 12.0  # температура в коридоре, °C
    rh_building: float = 60.0  # влажность в коридоре, %
    fruit_t0: float | None = None  # начальная температура плодов (None — установившаяся)

    # Датчики и регистратор.
    step_s: int = 60  # период записи, с
    noise_t: float = 0.03
    noise_rh: float = 0.3
    resolution_t: float = 0.01
    resolution_rh: float = 0.1
    surf_beta: float = 0.3  # T_поверхности = T_пл + β(T − T_пл)
    rh_offset: float = 0.0  # постоянная погрешность датчика влажности, %
    rh_sat_gain: float = 0.3  # завышение показаний вблизи насыщения (даёт значения > 100 %)
    has_fruit_sensor: bool = True
    fruit_dropout: float = 0.003  # доля пропущенных показаний датчика плода
    evap_influence: float = 0.4  # 0 — датчик в объёме камеры, 1 — в потоке от воздухоохладителя
    container_lag_h: float = 0.0  # > 0 — датчик внутри контейнера с плодами: показания запаздывают на столько
    packet_loss: float = 0.0  # доля потерянных записей (беспроводные датчики теряют пакеты, часто сериями)
    supply_cool_dt: float = 2.5  # поток от испарителя холоднее воздуха камеры на, K
    supply_heat_dt: float = 10.0  # ...и теплее при работе нагревателя оттайки на, K
    supply_tau_s: float = 180.0
    defrost_humid: float = 0.6  # доувлажнение потока талой водой при оттайке (0…1)


@dataclass
class EventSpec:
    """Событие сценария. Время — в секундах от начала сценария."""

    kind: str
    start_s: float
    duration_s: float
    intensity: float = 1.0
    # Смысл intensity: door, ventilation — кратность воздухообмена, 1/ч; defrost — нагрев воздуха
    # камеры, K/ч; spike — выброс, K; setpoint — сдвиг уставки, K.
    tail_s: float = 0.0  # defrost: время стекания талой воды после нагрева
    channel: str = "t_air"  # stuck: «залипший» канал


@dataclass(frozen=True)
class EventLabel:
    """Истинный интервал события или помехи."""

    kind: str
    start: pd.Timestamp
    end: pd.Timestamp


@dataclass
class Scenario:
    """Результат имитации."""

    frame: pd.DataFrame  # показания датчиков в единой модели
    weather: pd.DataFrame  # наружный воздух, почасовые значения
    labels: list[EventLabel]  # события (EVENT_KINDS)
    faults: list[EventLabel]  # помехи (FAULT_KINDS)
    params: ChamberParams
    name: str = ""
    truth: pd.DataFrame | None = field(default=None, repr=False)  # истинное состояние камеры


def make_weather(start, days: float, rng: np.random.Generator, mean_t: float | None = None,
                 seasonal: bool = False) -> pd.DataFrame:
    """Синтетический почасовой ряд наружной температуры и влажности.

    Средний уровень (постоянный либо с годовым ходом), суточная волна и
    медленные случайные колебания с временем корреляции около трёх суток.
    """
    start = pd.Timestamp(start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    hours = int(math.ceil(days * 24)) + 2
    ts = pd.date_range(start.floor("h"), periods=hours, freq="h")
    hour = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0
    if seasonal:
        level = 6.0 + 11.0 * np.cos(2 * np.pi * (ts.dayofyear.to_numpy() - 200) / 365.25)
    else:
        level = np.full(hours, rng.uniform(-8.0, 12.0) if mean_t is None else mean_t)
    phi = math.exp(-1.0 / 72.0)
    slow = np.empty(hours)
    x = rng.normal(0.0, 3.5)
    shocks = rng.normal(0.0, 3.5 * math.sqrt(1 - phi * phi), hours)
    for i in range(hours):
        x = phi * x + shocks[i]
        slow[i] = x
    daily = rng.uniform(2.0, 6.0) * np.cos(2 * np.pi * (hour - 15.0) / 24.0)
    t_out = level + slow + daily
    depression = (rng.uniform(1.0, 3.0) + rng.uniform(1.0, 5.0) * np.clip(np.cos(2 * np.pi * (hour - 15.0) / 24.0), 0, 1)
                  + np.abs(rng.normal(0.0, 0.8, hours)))
    dew = t_out - depression
    rh = 100.0 * physics.saturation_pressure(dew) / physics.saturation_pressure(t_out)
    return normalize_frame(pd.DataFrame({TS: ts, "t_air": np.round(t_out, 1), "rh": np.round(rh, 0),
                                         "dew_point": np.round(dew, 1)}))


def _span(spec: EventSpec, n: int, extra_s: float = 0.0) -> tuple[int, int]:
    i0 = max(0, int(round(spec.start_s / DT_S)))
    i1 = min(n, int(round((spec.start_s + spec.duration_s + extra_s) / DT_S)))
    return i0, max(i0, i1)


def _integrate(n: int, p: ChamberParams, t_amb, t_out, rho_out, block, fans_off, heater, q_heat, door_n,
               vent_n, sp):
    """Численное интегрирование модели (явный метод Эйлера). Обычный цикл Python."""
    exp = math.exp
    c0, a, b = 1000.0 * physics.MAGNUS_P0 / physics.R_VAPOR, physics.MAGNUS_A, physics.MAGNUS_B

    def sat(t: float) -> float:  # плотность насыщенного пара, г/м³
        return c0 * exp(a * t / (b + t)) / (t + 273.15)

    dt = DT_S / 3600.0
    k_af = dt / p.tau_af_h
    k_fa = dt / (p.tau_af_h * p.cap_ratio)
    k_wall = dt / p.tau_wall_h
    k_cool = dt / p.tau_cool_h
    k_h = dt / p.tau_h_h
    k_deh = dt / p.tau_dehum_h
    k_s = min(1.0, DT_S / p.supply_tau_s)
    q_resp = p.q_resp * dt
    q_fan = p.q_fan * dt
    vent_cap = p.vent_cap
    a_w, diff, evap_dt, fan_off = p.a_w, p.diff, p.evap_dt, p.fan_off_factor
    t_bld = p.t_building
    rho_bld = p.rh_building / 100.0 * sat(t_bld)
    cool_dt, heat_dt = p.supply_cool_dt, p.supply_heat_dt

    T = sp[0] + 0.6 * diff
    Tf = sp[0] + 0.5 * diff if p.fruit_t0 is None else p.fruit_t0
    rho = 0.94 * sat(T)
    sd = 0.0
    comp = False
    out_t, out_tf, out_rho, out_sd = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    out_comp = [False] * n
    for i in range(n):
        s = sp[i]
        if block[i]:
            comp = False
        elif T > s + diff:
            comp = True
        elif T < s:
            comp = False
        f = fan_off if fans_off[i] else 1.0
        dn = door_n[i]
        vn = vent_n[i]
        if vn and abs(t_out[i] - T) * vn > vent_cap:
            vn = vent_cap / abs(t_out[i] - T)
        d_t = (t_amb[i] - T) * k_wall + (Tf - T) * k_af * f + (q_heat[i] + dn * (t_bld - T) + vn * (t_out[i] - T)) * dt
        if not fans_off[i]:
            d_t += q_fan
        d_tf = (T - Tf) * k_fa * f + q_resp
        d_rho = (a_w * sat(Tf) - rho) * k_h * f + (dn * (rho_bld - rho) + vn * (rho_out[i] - rho)) * dt
        if comp:
            t_coil = s - evap_dt
            d_t += (t_coil - T) * k_cool
            excess = rho - sat(t_coil)
            if excess > 0.0:
                d_rho -= excess * k_deh
            target = -cool_dt
        elif heater[i]:
            target = heat_dt
        else:
            target = 0.0
        sd += (target - sd) * k_s
        T += d_t
        Tf += d_tf
        rho += d_rho
        rho_sat = sat(T)
        if rho > rho_sat:
            rho = rho_sat
        out_t[i] = T
        out_tf[i] = Tf
        out_rho[i] = rho
        out_sd[i] = sd
        out_comp[i] = comp
    return (np.array(out_t), np.array(out_tf), np.array(out_rho), np.array(out_sd),
            np.array(out_comp, dtype=bool))


def simulate(params: ChamberParams, events: list[EventSpec], start, days: float, seed: int = 0,
             weather: pd.DataFrame | None = None, keep_truth: bool = False, name: str = "") -> Scenario:
    """Имитирует работу камеры и возвращает показания датчиков с разметкой."""
    p = params
    if p.step_s % DT_S:
        raise ValueError(f"Период записи должен быть кратен {DT_S} с.")
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    n = int(days * 86400 / DT_S)
    t_s = np.arange(n) * float(DT_S)
    if weather is None:
        weather = make_weather(start, days, rng)
    w_s = seconds(weather) - start.timestamp()
    t_out = np.interp(t_s, w_s, weather["t_air"].to_numpy())
    rho_out = physics.abs_humidity(np.interp(t_s, w_s, weather["dew_point"].to_numpy()), 100.0)

    block = np.zeros(n, dtype=bool)  # компрессор запрещён
    fans_off = np.zeros(n, dtype=bool)
    heater = np.zeros(n, dtype=bool)
    no_data = np.zeros(n, dtype=bool)
    q_heat, door_n, vent_n = np.zeros(n), np.zeros(n), np.zeros(n)
    sp = np.full(n, float(p.setpoint))
    labels: list[EventLabel] = []
    faults: list[EventLabel] = []

    def stamp(sec: float) -> pd.Timestamp:
        return start + pd.Timedelta(seconds=float(sec))

    for e in sorted(events, key=lambda e: e.start_s):
        if e.start_s >= n * DT_S:
            continue
        i0, i1 = _span(e, n)
        end_s = min(e.start_s + e.duration_s, n * DT_S)
        if e.kind == "defrost":
            _, i2 = _span(e, n, e.tail_s)
            heater[i0:i1] = True
            q_heat[i0:i1] = e.intensity
            block[i0:i2] = True
            end_s = min(e.start_s + e.duration_s + e.tail_s, n * DT_S)
        elif e.kind == "door":
            door_n[i0:i1] = e.intensity
        elif e.kind == "ventilation":
            vent_n[i0:i1] = e.intensity
        elif e.kind == "cooling_failure":
            block[i0:i1] = True
        elif e.kind == "power_outage":
            block[i0:i1] = True
            fans_off[i0:i1] = True
            no_data[i0:i1] = True
        elif e.kind == "comm_loss":
            no_data[i0:i1] = True
        elif e.kind == "setpoint":
            sp[i0:] += e.intensity
            end_s = min(e.start_s + 6 * 3600.0, n * DT_S)
        elif e.kind in ("spike", "stuck"):
            pass  # применяются к показаниям датчиков ниже
        else:
            raise ValueError(f"Неизвестный вид события: {e.kind!r}")
        target = labels if e.kind in EVENT_KINDS else faults
        target.append(EventLabel(e.kind, stamp(e.start_s), stamp(max(end_s, e.start_s + p.step_s))))

    # Температура за ограждениями: смесь наружной и коридорной, но не ниже режима хранения.
    t_amb = np.maximum(p.wall_weight * t_out + (1 - p.wall_weight) * p.t_building, sp + 3.0)
    T, Tf, rho, sd, comp = _integrate(
        n, p, t_amb.tolist(), t_out.tolist(), rho_out.tolist(), block.tolist(), fans_off.tolist(),
        heater.tolist(), q_heat.tolist(), door_n.tolist(), vent_n.tolist(), sp.tolist(),
    )

    # Что видит датчик воздуха: воздух камеры плюс влияние потока от воздухоохладителя.
    t_sens = T + p.evap_influence * sd
    rho_sat_sens = physics.abs_humidity(t_sens, 100.0)
    wet = p.defrost_humid * min(1.0, p.evap_influence / 0.5) * np.clip(sd / p.supply_heat_dt, 0.0, 1.0)
    # Поток из работающего испарителя не только холоднее, но и суше: влажность почти не растёт.
    rho_sens = rho * np.exp(-0.05 * p.evap_influence * np.maximum(-sd, 0.0))
    rh_true = 100.0 * np.minimum((rho_sens + wet * (rho_sat_sens - rho_sens)) / rho_sat_sens, 1.0)
    if p.container_lag_h > 0:
        # Датчик среди плодов: воздух там обменивается с камерой медленно, температура близка к
        # температуре плодов, а влажность — к насыщению (плоды испаряют влагу).
        alpha = DT_S / (p.container_lag_h * 3600.0)
        mix = 0.5 * T + 0.5 * Tf
        t_sens = lfilter([alpha], [1.0, alpha - 1.0], mix, zi=[(1.0 - alpha) * mix[0]])[0]
        rh_lag = lfilter([alpha], [1.0, alpha - 1.0], rh_true, zi=[(1.0 - alpha) * rh_true[0]])[0]
        rh_true = np.minimum(rh_lag + 0.6 * (99.5 - rh_lag), 100.0)

    idx = np.arange(0, n, p.step_s // DT_S)
    m = len(idx)
    t_air = t_sens[idx] + rng.normal(0.0, p.noise_t, m)
    t_fruit = Tf[idx] + p.surf_beta * (T[idx] - Tf[idx]) + rng.normal(0.0, 0.5 * p.noise_t, m)
    rh = (rh_true[idx] + p.rh_offset + p.rh_sat_gain * np.maximum(rh_true[idx] - 95.0, 0.0)
          + rng.normal(0.0, p.noise_rh, m))
    for e in events:
        j0 = int(round(e.start_s / p.step_s))
        if j0 >= m:
            continue
        if e.kind == "spike":
            t_air[j0] += e.intensity
        elif e.kind == "stuck":
            j1 = min(m, int(round((e.start_s + e.duration_s) / p.step_s)))
            {"t_air": t_air, "t_fruit": t_fruit, "rh": rh}[e.channel][j0:j1] = \
                {"t_air": t_air, "t_fruit": t_fruit, "rh": rh}[e.channel][j0]
    t_air = np.round(t_air / p.resolution_t) * p.resolution_t
    t_fruit = np.round(t_fruit / p.resolution_t) * p.resolution_t
    rh = np.round(rh / p.resolution_rh) * p.resolution_rh
    if p.has_fruit_sensor:
        t_fruit[rng.random(m) < p.fruit_dropout] = np.nan
    else:
        t_fruit[:] = np.nan

    keep = ~no_data[idx]
    if p.packet_loss > 0:
        # Потери сериями: длина серии — геометрическая со средним 4 записи.
        lost = np.zeros(m, dtype=bool)
        j = 0
        while j < m:
            if rng.random() < p.packet_loss / 4.0:
                length = int(rng.geometric(0.25))
                lost[j:j + length] = True
                j += length
            j += 1
        keep &= ~lost
    ts = start + pd.to_timedelta(idx[keep] * DT_S, unit="s")
    frame = normalize_frame(pd.DataFrame({TS: ts, "t_air": t_air[keep], "t_fruit": t_fruit[keep], "rh": rh[keep]}))
    truth = None
    if keep_truth:
        truth = pd.DataFrame({
            TS: start + pd.to_timedelta(idx * DT_S, unit="s"), "t_room": T[idx], "t_fruit": Tf[idx],
            "rh_room": 100.0 * rho[idx] / physics.abs_humidity(T[idx], 100.0), "compressor": comp[idx],
            "recorded": keep,
        })
    return Scenario(frame, weather, labels, faults, p, name, truth)
