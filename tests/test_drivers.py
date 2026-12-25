"""Драйверы источников: файлы, Open-Meteo, реестр, периодический опрос."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from coldstore import drivers
from coldstore.drivers import Driver, DriverError, FetchResult
from coldstore.drivers.csv_file import parse_csv
from coldstore.drivers.open_meteo import OpenMeteoDriver, parse_response
from coldstore.poller import PollJob, validate_poll_period
from coldstore.readings import empty_frame


# --- Файлы регистраторов -------------------------------------------------

def test_csv_comma_iso_with_header():
    raw = (
        "time,temperature,humidity\n"
        "2025-01-01T00:00:00Z,1.5,91.0\n"
        "2025-01-01T00:01:00Z,1.6,91.5\n"
    ).encode()
    frame, report = parse_csv(raw)
    assert report.accepted == 2 and report.rejected == 0
    assert report.delimiter == "запятая" and report.step_s == 60.0
    assert frame["t_air"].tolist() == [1.5, 1.6] and frame["rh"].tolist() == [91.0, 91.5]
    assert frame["ts"].iloc[0] == pd.Timestamp("2025-01-01T00:00:00Z")


def test_csv_semicolon_decimal_comma_and_local_time():
    raw = (
        "Дата и время;Температура воздуха, °C;Температура плода;Влажность, %\n"
        "01.02.2025 10:00:00;1,5;2,1;91,0\n"
        "01.02.2025 10:05:00;1,7;2,1;90,5\n"
    ).encode()
    frame, report = parse_csv(raw, tz="Europe/Moscow")
    assert report.accepted == 2
    assert frame["t_fruit"].tolist() == [2.1, 2.1] and frame["t_air"].iloc[1] == 1.7
    assert frame["ts"].iloc[0] == pd.Timestamp("2025-02-01T07:00:00Z")  # Москва = UTC+3
    assert "Europe/Moscow" in report.time_format


def test_csv_tab_unix_time_without_header():
    raw = "1735689600\t1.5\t91\n1735689660\t1.6\t92\n1735689720\t1.4\t93\n"
    frame, report = parse_csv(raw)
    assert report.delimiter == "табуляция" and report.time_format == "Unix-время, с"
    assert frame["ts"].iloc[0] == pd.Timestamp("2025-01-01T00:00:00Z")
    assert frame["rh"].tolist() == [91.0, 92.0, 93.0]


def test_csv_unix_milliseconds_and_iso_offset():
    frame, report = parse_csv("ts;t_air;rh\n1735689600000;1;90\n1735689660000;1;90\n")
    assert report.time_format == "Unix-время, мс"
    assert frame["ts"].iloc[1] == pd.Timestamp("2025-01-01T00:01:00Z")
    frame, report = parse_csv("ts,t_air,rh\n2025-01-01T03:00:00+03:00,1,90\n2025-01-01T03:01:00+03:00,1,90\n")
    assert frame["ts"].iloc[0] == pd.Timestamp("2025-01-01T00:00:00Z")
    assert report.time_format == "ISO 8601 со смещением"


def test_csv_explicit_offset_among_invalid_timestamps():
    frame, report = parse_csv("ts;t_air;rh\n2025-01-01T00:00:00Z;1;92\nbad;1;92\n", tz="Europe/Moscow")
    assert report.accepted == 1 and report.reasons == {"не распознано время": 1}
    assert frame["ts"].tolist() == [pd.Timestamp("2025-01-01T00:00:00Z")]


def test_csv_mixed_explicit_offsets_and_local_time():
    raw = (
        "ts;t_air;rh\n"
        "2025-01-01T00:00:00Z;1;92\n"
        "2025-01-01T03:01:00;1;92\n"
        "2025-01-01T01:02:00+01:00;1;92\n"
    )
    frame, report = parse_csv(raw, tz="Europe/Moscow")
    assert report.accepted == 3 and report.step_s == 60.0
    assert frame["ts"].tolist() == list(pd.date_range("2025-01-01", periods=3, freq="min", tz="UTC"))
    assert "Europe/Moscow" in report.time_format


def test_csv_report_lists_rejected_rows_with_reasons():
    raw = (
        "time,t_air,rh\n"
        "2025-01-01T00:00:00Z,1.5,91\n"
        "не время,1.5,91\n"                 # строка 3
        "2025-01-01T00:02:00Z,1.5\n"        # строка 4: не хватает поля
        "2025-01-01T00:00:00Z,1.9,95\n"     # строка 5: повтор метки времени
        "2025-01-01T00:03:00Z,,\n"          # строка 6: нет значений
        "2025-01-01T00:04:00Z,abc,90\n"     # принята, температура — пропуск
    )
    frame, report = parse_csv(raw)
    assert report.total == 6 and report.accepted == 2 and report.rejected == 4
    assert report.reasons == {
        "не распознано время": 1, "неверное число полей": 1,
        "повтор метки времени": 1, "нет ни одного значения": 1,
    }
    assert [e["line"] for e in report.errors] == [3, 4, 5, 6]
    assert report.duplicates == 1 and report.bad_values == 1
    assert np.isnan(frame["t_air"].iloc[1]) and frame["rh"].iloc[1] == 90.0


def test_csv_errors_are_reported_as_driver_error():
    with pytest.raises(DriverError, match="UTF-8"):
        parse_csv("время;t\n".encode("cp1251") + b"\xff\xfe")
    with pytest.raises(DriverError, match="не содержит данных"):
        parse_csv("# только комментарий\n\n")
    with pytest.raises(DriverError, match="столбец времени"):
        parse_csv("a,b,c\n1.0,2.0,x\n")
    with pytest.raises(DriverError, match="ни одной записи"):
        parse_csv("time,t_air,rh\nxx,1,2\nyy,1,2\n")


def test_csv_driver_reads_file_and_content(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("time;t_air;rh\n2025-01-01T00:00:00;1,5;91\n", encoding="utf-8-sig")
    result = drivers.create("csv_file", {"path": str(path)}).fetch()
    assert result.report["accepted"] == 1 and result.frame["t_air"].iloc[0] == 1.5
    result = drivers.create("csv_file", {"content": path.read_bytes()}).fetch()
    assert len(result.frame) == 1
    with pytest.raises(DriverError, match="Не удалось прочитать файл"):
        drivers.create("csv_file", {"path": str(tmp_path / "нет.csv")}).fetch()


def test_csv_100k_rows_within_time_limit():
    """ТЗ, п. 4.1.3: 100 тыс. записей — не более 60 с (разбор занимает малую часть)."""
    n = 100_000
    ts = pd.date_range("2025-01-01", periods=n, freq="60s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    rng = np.random.default_rng(1)
    body = "\n".join(
        f"{t};{a:.2f};{f:.2f};{h:.1f}"
        for t, a, f, h in zip(ts, rng.normal(1, 0.2, n), rng.normal(1.3, 0.1, n), rng.normal(92, 1, n))
    )
    started = time.perf_counter()
    frame, report = parse_csv("ts;t_air;t_fruit;rh\n" + body)
    elapsed = time.perf_counter() - started
    assert report.accepted == n and len(frame) == n
    assert elapsed < 15.0


@pytest.mark.realdata
def test_csv_reads_mendeley_logger_file(mendeley_dir):
    path = mendeley_dir / "t3" / "t3.LoraS.txt"
    result = drivers.create("csv_file", {"path": str(path)}).fetch()
    frame, report = result.frame, result.report
    assert report["delimiter"] == "табуляция" and report["time_format"] == "Unix-время, с"
    assert report["columns"]["ts"] == "seconds1970" and report["columns"]["rh"] == "H_Air"
    assert report["accepted"] > 5000 and report["rejected"] == 0
    assert 50 < report["step_s"] < 70
    assert frame["ts"].iloc[0].year == 2025 and -5 < frame["t_air"].median() < 10


# --- Реестр драйверов -----------------------------------------------------

def test_registry_knows_builtin_drivers():
    found = drivers.kinds()
    assert {"csv_file", "modbus", "open_meteo"} <= set(found)
    assert found["open_meteo"].scope == "weather" and found["csv_file"].mode == "file"
    with pytest.raises(DriverError, match="Неизвестный тип источника"):
        drivers.get("нет такого")


def test_new_driver_needs_no_core_changes():
    """ТЗ, п. 4.6.4: новый источник — это новый класс, ядро не меняется."""

    @drivers.register
    class ConstantDriver(Driver):
        kind = "test_constant"
        title = "Постоянные показания"
        params = (drivers.Param("value", "Значение", "float", required=True, minimum=-40, maximum=60),)

        def fetch(self) -> FetchResult:
            frame = empty_frame()
            frame.loc[0] = [pd.Timestamp("2025-01-01T00:00:00Z"), self.config["value"], np.nan, 90.0, np.nan]
            return FetchResult(frame)

    try:
        driver = drivers.create("test_constant", {"value": "2,5"})
        assert driver.config["value"] == 2.5 and driver.fetch().frame["t_air"].iloc[0] == 2.5
        with pytest.raises(DriverError, match="Не задан параметр"):
            drivers.create("test_constant", {})
        with pytest.raises(DriverError, match="вне диапазона"):
            drivers.create("test_constant", {"value": 99})
    finally:
        drivers.base._REGISTRY.pop("test_constant")


def test_modbus_config_validation():
    registers = {"t_air": {"address": 0, "scale": 0.1}}
    ok = drivers.create("modbus", {"registers": registers})
    assert ok.config["registers"]["t_air"] == {
        "address": 0, "table": "input", "scale": 0.1, "offset": 0.0, "signed": True, "nodata": None,
    }
    with pytest.raises(DriverError, match="последовательный порт"):
        drivers.create("modbus", {"mode": "rtu", "registers": registers})
    with pytest.raises(DriverError, match="Неизвестный канал"):
        drivers.create("modbus", {"registers": {"pressure": {"address": 1}}})
    with pytest.raises(DriverError, match="input или holding"):
        drivers.create("modbus", {"registers": {"rh": {"address": 1, "table": "coil"}}})
    with pytest.raises(DriverError, match="Не задан параметр"):
        drivers.create("modbus", {})


# --- Open-Meteo -----------------------------------------------------------

def test_open_meteo_parse_response():
    payload = {
        "hourly": {
            "time": ["2025-01-01T00:00", "2025-01-01T01:00", "2025-01-01T02:00"],
            "temperature_2m": [-3.1, -3.5, None],
            "relative_humidity_2m": [85, 87, None],
            "dew_point_2m": [-5.2, -5.3, None],
        }
    }
    frame = parse_response(payload)
    assert len(frame) == 2  # час без данных отброшен
    assert frame["ts"].iloc[1] == pd.Timestamp("2025-01-01T01:00:00Z")
    assert frame["dew_point"].tolist() == [-5.2, -5.3] and frame["t_fruit"].isna().all()


def test_open_meteo_errors_and_url():
    with pytest.raises(DriverError, match="сообщил об ошибке"):
        parse_response({"error": True, "reason": "Latitude must be in range"})
    with pytest.raises(DriverError, match="нет почасовых значений"):
        parse_response({})
    with pytest.raises(DriverError, match="Неожиданный состав"):
        parse_response({"hourly": {"time": ["2025-01-01T00:00"]}})
    driver = OpenMeteoDriver({"latitude": 43.48, "longitude": 43.6, "forecast_days": 2})
    url = driver.build_url()
    assert "latitude=43.48" in url and "hourly=temperature_2m,relative_humidity_2m,dew_point_2m" in url
    assert "timezone=UTC" in url and "forecast_days=2" in url
    with pytest.raises(DriverError, match="вне диапазона"):
        OpenMeteoDriver({"latitude": 143, "longitude": 0})


def test_open_meteo_unreachable_service_is_driver_error():
    driver = OpenMeteoDriver({"latitude": 1, "longitude": 1, "url": "http://127.0.0.1:9/none", "timeout": 1})
    with pytest.raises(DriverError, match="недоступен"):
        driver.fetch()


# --- Периодический опрос --------------------------------------------------

class FlakyDriver(Driver):
    """Источник, который сначала недоступен, потом отвечает."""

    kind = "test_flaky"

    def __init__(self, fail_times: int):
        super().__init__({})
        self.fail_times = fail_times

    def fetch(self) -> FetchResult:
        if self.fail_times > 0:
            self.fail_times -= 1
            raise DriverError("Нет связи с устройством.")
        return FetchResult(empty_frame())


def test_poll_job_retries_after_failure_and_keeps_working():
    data, errors = [], []
    job = PollJob(FlakyDriver(2), period_s=60, retry_s=15, on_data=data.append, on_error=errors.append)
    assert job.run_once() == 15 and job.run_once() == 15  # сбой: повтор через интервал повтора
    assert job.failures == 2 and errors == ["Нет связи с устройством."] * 2
    assert job.run_once() == 60 and job.failures == 0 and len(data) == 1


def test_poll_job_survives_unexpected_driver_bug():
    class Broken(FlakyDriver):
        def fetch(self):
            raise RuntimeError("boom")

    errors = []
    job = PollJob(Broken(0), 60, 30, on_data=lambda f: None, on_error=errors.append)
    assert job.run_once() == 30 and "Внутренняя ошибка драйвера" in errors[0]


def test_poll_period_limits():
    assert validate_poll_period(10) == 10.0 and validate_poll_period("600") == 600.0
    for bad in (9.9, 601, 0):
        with pytest.raises(ValueError, match="от 10 с до 10 мин"):
            validate_poll_period(bad)
