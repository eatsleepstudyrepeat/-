"""Имитатор камеры, генератор сценариев и имитатор контроллера Modbus."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coldstore import drivers, quality
from coldstore.drivers import DriverError
from coldstore.poller import PollJob
from coldstore.simulator import ChamberParams, EventSpec, demo_scenario, generate_dataset, simulate
from coldstore.simulator.modbus_server import (DRIVER_CONFIG, ModbusSimServer, ScenarioReplay,
                                               process_pdu)

H = 3600.0
START = "2025-01-10T00:00:00Z"


def window(frame: pd.DataFrame, a_h: float, b_h: float) -> pd.DataFrame:
    t0 = pd.Timestamp(START)
    return frame[(frame.ts >= t0 + pd.Timedelta(hours=a_h)) & (frame.ts < t0 + pd.Timedelta(hours=b_h))]


@pytest.fixture(scope="module")
def scenario():
    events = [
        EventSpec("defrost", 30 * H, 20 * 60, intensity=3.0, tail_s=8 * 60),
        EventSpec("door", 40 * H, 10 * 60, intensity=3.0),
        EventSpec("ventilation", 52 * H, 60 * 60, intensity=3.0),
        EventSpec("cooling_failure", 72 * H, 24 * H),
        EventSpec("power_outage", 120 * H, 4 * H),
        EventSpec("comm_loss", 140 * H, 2 * H),
        EventSpec("stuck", 150 * H, 6 * H, channel="rh"),
    ]
    return simulate(ChamberParams(), events, START, 7, seed=1, keep_truth=True)


def test_normal_operation_is_thermostat_cycling(scenario):
    calm = window(scenario.frame, 8, 28)
    truth = window(scenario.truth, 8, 28)
    p = scenario.params
    assert p.setpoint - 0.2 < truth.t_room.min() and truth.t_room.max() < p.setpoint + p.diff + 0.2
    duty = truth.compressor.mean()
    assert 0.05 < duty < 0.6
    starts = np.count_nonzero(np.diff(truth.compressor.to_numpy().astype(int)) == 1)
    assert 8 <= starts <= 60  # циклы длиной от получаса до нескольких часов
    assert 85 < calm.rh.median() < 99
    # Плоды инерционны: их температура почти не колеблется.
    assert calm.t_fruit.std() < 0.3 * calm.t_air.std()


def test_events_leave_expected_traces(scenario):
    f = scenario.frame
    top = window(f, 8, 28).t_air.max()
    assert window(f, 30, 30.5).t_air.max() > top + 1.5  # оттайка: нагрев у воздухоохладителя
    assert window(f, 30, 30.5).rh.min() < window(f, 8, 28).rh.quantile(0.01)
    door = window(f, 40, 40.3)
    assert door.t_air.max() > top + 0.8 and door.dew_point.max() > window(f, 39, 40).dew_point.max()
    vent = window(f, 52.3, 53)  # наружный воздух холоднее и суше
    assert vent.dew_point.mean() < window(f, 50, 52).dew_point.mean() - 0.5
    failure = window(f, 90, 96)  # компрессор стоит сутки: медленный рост и нет холодных фаз
    assert failure.t_air.min() > top and failure.t_fruit.mean() > window(f, 60, 72).t_fruit.mean() + 0.3


def test_outage_and_comm_loss_are_data_gaps(scenario):
    assert len(window(scenario.frame, 120.1, 123.9)) == 0
    assert len(window(scenario.frame, 140.1, 141.9)) == 0
    _, report = quality.assess(scenario.frame)
    assert report.counts["GAP_BEFORE"] == 2
    # После отключения питания воздух у датчика теплее обычного, после обрыва связи — нет.
    top = window(scenario.frame, 8, 28).t_air.max()
    assert window(scenario.frame, 124, 124.05).t_air.iloc[0] > top + 0.3
    assert window(scenario.frame, 142, 142.05).t_air.iloc[0] < top + 0.2


def test_stuck_sensor_and_labels(scenario):
    assessed, report = quality.assess(scenario.frame)
    assert report.counts["STUCK_RH"] >= 300  # шесть часов при шаге 1 мин
    assert [l.kind for l in scenario.labels] == ["defrost", "door", "ventilation", "cooling_failure", "power_outage"]
    assert {l.kind for l in scenario.faults} == {"comm_loss", "stuck"}
    defrost = scenario.labels[0]
    assert (defrost.end - defrost.start).total_seconds() == 28 * 60  # нагрев и стекание
    assert defrost.start == pd.Timestamp(START) + pd.Timedelta(hours=30)


def test_simulation_is_reproducible_and_fast():
    a = generate_dataset(2, 10, seed=5)
    b = generate_dataset(2, 10, seed=5)
    assert a[0].frame.equals(b[0].frame) and a[1].labels == b[1].labels
    assert not a[0].frame.equals(a[1].frame)
    assert a[0].params != a[1].params
    for s in a:
        kinds = {l.kind for l in s.labels}
        assert "defrost" in kinds and "door" in kinds
        ends = sorted((l.start, l.end) for l in s.labels)
        assert all(e1 <= s2 for (_, e1), (s2, _) in zip(ends, ends[1:]))  # события не накладываются


def test_demo_scenario_starts_with_cooldown():
    demo = demo_scenario(days=12, keep_truth=True)
    truth = demo.truth
    assert truth.t_fruit.iloc[0] > 6 and truth.t_fruit.iloc[-1] < 2.5
    two_days = truth[truth.ts < truth.ts.iloc[0] + pd.Timedelta(days=2)]
    assert two_days.t_fruit.iloc[-1] < 3.0  # охлаждение после закладки укладывается в двое суток
    assert len(demo.weather) >= 12 * 24


# --- Имитатор контроллера Modbus ------------------------------------------

def test_process_pdu():
    registers = [10, 65526, 915, 0, 1, 2]
    assert process_pdu(bytes([4, 0, 0, 0, 3]), registers) == bytes([4, 6, 0, 10, 0xFF, 0xF6, 0x03, 0x93])
    assert process_pdu(bytes([3, 0, 4, 0, 2]), registers) == bytes([3, 4, 0, 1, 0, 2])
    assert process_pdu(bytes([4, 0, 5, 0, 2]), registers) == bytes([0x84, 2])  # адрес за пределами карты
    assert process_pdu(bytes([6, 0, 0, 0, 1]), registers) == bytes([0x86, 1])  # запись не поддерживается
    assert process_pdu(bytes([4, 0, 0, 0, 0]), registers) == bytes([0x84, 3])


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def sim_server(scenario):
    clock = FakeClock()
    replay = ScenarioReplay(scenario, speed=60.0, epoch=1_760_000_000, skip_s=10 * H, clock=clock)
    server = ModbusSimServer(("127.0.0.1", 0), replay)
    server.start()
    yield server, clock
    server.shutdown()
    server.server_close()


def test_modbus_driver_reads_simulator(sim_server, scenario):
    server, clock = sim_server
    driver = drivers.create("modbus", {"host": "127.0.0.1", "port": server.port, "timeout": 2, **DRIVER_CONFIG})
    clock.now = 60.0  # прошёл час по часам имитатора
    frame = driver.fetch().frame
    expected = window(scenario.frame, 11, 11.01).iloc[0]
    assert len(frame) == 1
    assert frame["t_air"].iloc[0] == pytest.approx(expected.t_air, abs=0.051)
    assert frame["t_fruit"].iloc[0] == pytest.approx(expected.t_fruit, abs=0.051)
    assert frame["rh"].iloc[0] == pytest.approx(expected.rh, abs=0.051)
    assert frame["ts"].iloc[0] == pd.Timestamp(1_760_000_000 + 3600, unit="s", tz="UTC")
    assert frame["dew_point"].notna().all()


def test_modbus_driver_reports_silent_device_and_poller_recovers(sim_server):
    server, clock = sim_server
    driver = drivers.create("modbus", {"host": "127.0.0.1", "port": server.port, "timeout": 1, **DRIVER_CONFIG})
    data, errors = [], []
    job = PollJob(driver, period_s=10, retry_s=5, on_data=data.append, on_error=errors.append)
    clock.now = (121 - 10) * 60.0  # по сценарию камера обесточена: имитатор молчит
    assert job.run_once() == 5 and len(errors) == 1 and not data
    clock.now = (125 - 10) * 60.0  # питание вернулось
    assert job.run_once() == 10 and len(data) == 1 and job.failures == 0


def test_modbus_driver_unreachable_host():
    driver = drivers.create("modbus", {"host": "127.0.0.1", "port": 1, "timeout": 0.5, **DRIVER_CONFIG})
    with pytest.raises(DriverError):
        driver.fetch()
