"""Драйвер контроллеров и датчиков с интерфейсом Modbus RTU/TCP.

Настройка содержит адрес устройства, карту регистров и масштабные
коэффициенты (ТЗ, пп. 4.1.1.2, 4.5.2). Период опроса задаётся снаружи — см.
``coldstore.poller``.

Пример карты регистров::

    {"t_air":   {"address": 0, "table": "input", "scale": 0.1, "signed": true},
     "t_fruit": {"address": 1, "table": "input", "scale": 0.1, "signed": true},
     "rh":      {"address": 2, "table": "input", "scale": 0.1}}

Значение канала = ``raw * scale + offset``. Необязательный ключ ``nodata``
задаёт код «нет показаний» (например, 32767 при обрыве датчика).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..readings import CHANNELS, Reading, frame_from_readings, utcnow
from .base import Driver, DriverError, FetchResult, Param, register

TABLES = ("input", "holding")


@register
class ModbusDriver(Driver):
    kind = "modbus"
    title = "Контроллер или датчик Modbus RTU/TCP"
    scope = "chamber"
    mode = "poll"
    params = (
        Param("mode", "Вид связи", "choice", default="tcp", choices=("tcp", "rtu")),
        Param("host", "Адрес узла (TCP)", default="127.0.0.1"),
        Param("port", "Порт TCP", "int", default=502, minimum=1, maximum=65535),
        Param("serial_port", "Последовательный порт (RTU)", help="Например, COM3 или /dev/ttyUSB0."),
        Param("baudrate", "Скорость, бод", "int", default=9600, minimum=300),
        Param("parity", "Чётность", "choice", default="N", choices=("N", "E", "O")),
        Param("stopbits", "Стоповые биты", "int", default=1, minimum=1, maximum=2),
        Param("bytesize", "Биты данных", "int", default=8, minimum=7, maximum=8),
        Param("device_id", "Адрес устройства", "int", default=1, minimum=0, maximum=247),
        Param("timeout", "Тайм-аут ответа, с", "float", default=3.0, minimum=0.1, maximum=60),
        Param("registers", "Карта регистров", "json", required=True),
        Param("clock", "Регистры часов устройства", "json",
              help="Необязательно: {address, table} — два регистра с Unix-временем (старшее слово первым)."),
    )

    @classmethod
    def validate(cls, config: dict[str, Any]) -> dict[str, Any]:
        config = super().validate(config)
        if config["mode"] == "rtu" and not config.get("serial_port"):
            raise DriverError("Для Modbus RTU нужно указать последовательный порт.")
        registers = config["registers"]
        if not isinstance(registers, dict) or not registers:
            raise DriverError("Карта регистров должна быть непустым словарём «канал — описание регистра».")
        cleaned = {}
        for channel, spec in registers.items():
            if channel not in CHANNELS:
                raise DriverError(f"Неизвестный канал «{channel}»; допустимы: {', '.join(CHANNELS)}.")
            cleaned[channel] = cls._register_spec(channel, spec)
        config["registers"] = cleaned
        if config.get("clock"):
            config["clock"] = cls._register_spec("clock", config["clock"])
        return config

    @staticmethod
    def _register_spec(name: str, spec: Any) -> dict[str, Any]:
        if not isinstance(spec, dict) or "address" not in spec:
            raise DriverError(f"Регистр «{name}»: нужно указать address.")
        try:
            out = {
                "address": int(spec["address"]),
                "table": str(spec.get("table", "input")),
                "scale": float(spec.get("scale", 1.0)),
                "offset": float(spec.get("offset", 0.0)),
                "signed": bool(spec.get("signed", True)),
                "nodata": None if spec.get("nodata") is None else int(spec["nodata"]),
            }
        except (TypeError, ValueError):
            raise DriverError(f"Регистр «{name}»: недопустимое описание {spec!r}.") from None
        if out["table"] not in TABLES:
            raise DriverError(f"Регистр «{name}»: таблица должна быть input или holding.")
        if not 0 <= out["address"] <= 65535:
            raise DriverError(f"Регистр «{name}»: адрес вне диапазона 0…65535.")
        return out

    def _client(self):
        try:
            from pymodbus.client import ModbusSerialClient, ModbusTcpClient
        except ImportError:  # библиотека нужна только этому драйверу
            raise DriverError("Не установлена библиотека pymodbus.") from None
        c = self.config
        if c["mode"] == "tcp":
            return ModbusTcpClient(c["host"], port=c["port"], timeout=c["timeout"], retries=1)
        return ModbusSerialClient(
            c["serial_port"], baudrate=c["baudrate"], parity=c["parity"],
            stopbits=c["stopbits"], bytesize=c["bytesize"], timeout=c["timeout"], retries=1,
        )

    def _read(self, client, spec: dict[str, Any], count: int = 1) -> list[int]:
        reader = client.read_input_registers if spec["table"] == "input" else client.read_holding_registers
        response = reader(spec["address"], count=count, device_id=self.config["device_id"])
        if response.isError():
            raise DriverError(f"Устройство вернуло ошибку при чтении регистра {spec['address']}: {response}.")
        return list(response.registers)

    def fetch(self) -> FetchResult:
        c = self.config
        target = f"{c['host']}:{c['port']}" if c["mode"] == "tcp" else c["serial_port"]
        client = self._client()
        try:
            if not client.connect():
                raise DriverError(f"Нет связи с устройством {target}.")
            values: dict[str, float | None] = {}
            for channel, spec in c["registers"].items():
                raw = self._read(client, spec)[0]
                if spec["nodata"] is not None and raw == spec["nodata"]:
                    values[channel] = None
                    continue
                if spec["signed"] and raw >= 0x8000:
                    raw -= 0x10000
                values[channel] = raw * spec["scale"] + spec["offset"]
            ts = utcnow()
            if c.get("clock"):
                hi, lo = self._read(client, c["clock"], count=2)
                ts = datetime.fromtimestamp((hi << 16) | lo, tz=timezone.utc)
        except DriverError:
            raise
        except Exception as exc:  # ошибки связи pymodbus и операционной системы
            raise DriverError(f"Ошибка обмена с устройством {target}: {exc}.") from None
        finally:
            client.close()
        if all(v is None for v in values.values()):
            raise DriverError(f"Устройство {target} не передало показаний (датчики недоступны).")
        frame = frame_from_readings([Reading(ts=ts, source=self.kind, **values)])
        return FetchResult(frame, {"target": target, "values": values})
