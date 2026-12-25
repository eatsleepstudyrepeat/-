"""Имитатор контроллера камеры с интерфейсом Modbus TCP (ТЗ, п. 4.6.5).

Воспроизводит заранее рассчитанный сценарий работы камеры в ускоренном
времени. Сервер написан на стандартной библиотеке и поддерживает функции
чтения регистров 03 и 04 — этого достаточно для драйвера ``modbus``.

Входные регистры:
    0  температура воздуха, 0,1 °C (со знаком; 32767 — нет показаний)
    1  температура плода, 0,1 °C (со знаком; 32767 — нет показаний)
    2  относительная влажность, 0,1 % (65535 — нет показаний)
    3  состояние: 0 — норма, 1 — нет показаний хотя бы одного датчика
    4, 5  часы имитатора: Unix-время, старшее слово первым

Когда по сценарию камера обесточена или связь потеряна, имитатор не
отвечает на запросы — драйвер фиксирует ошибку, а в данных остаётся пропуск.

Запуск: ``python -m coldstore.simulator.modbus_server --port 5020 --speed 60``.
"""

from __future__ import annotations

import argparse
import math
import socketserver
import struct
import threading
import time

import numpy as np

from ..readings import seconds
from .chamber import Scenario
from .scenarios import demo_scenario

NO_DATA_SIGNED = 32767
NO_DATA_UNSIGNED = 65535

#: Настройка драйвера ``modbus`` для работы с имитатором (адрес и порт добавить).
DRIVER_CONFIG = {
    "registers": {
        "t_air": {"address": 0, "table": "input", "scale": 0.1, "signed": True, "nodata": NO_DATA_SIGNED},
        "t_fruit": {"address": 1, "table": "input", "scale": 0.1, "signed": True, "nodata": NO_DATA_SIGNED},
        "rh": {"address": 2, "table": "input", "scale": 0.1, "signed": False, "nodata": NO_DATA_UNSIGNED},
    },
    "clock": {"address": 4, "table": "input"},
}


def _encode(value: float, scale: float, signed: bool) -> int:
    if value is None or math.isnan(value):
        return NO_DATA_SIGNED if signed else NO_DATA_UNSIGNED
    return int(round(value / scale)) & 0xFFFF


class ScenarioReplay:
    """Отдаёт значения сценария по часам, идущим в ``speed`` раз быстрее настоящих."""

    def __init__(self, scenario: Scenario, speed: float = 60.0, epoch: float | None = None,
                 skip_s: float = 0.0, clock=time.monotonic):
        frame = scenario.frame
        self._t = seconds(frame) - seconds(frame)[0]
        self._values = frame[["t_air", "t_fruit", "rh"]].to_numpy(dtype=float)
        self.duration_s = float(self._t[-1]) + scenario.params.step_s
        self.max_age_s = 2.5 * scenario.params.step_s  # старше — считаем, что устройство молчит
        self.speed = float(speed)
        self.skip_s = float(skip_s)
        self.epoch = time.time() if epoch is None else float(epoch)  # показание часов в момент запуска
        self._clock = clock
        self._started = clock()

    def elapsed_s(self) -> float:
        """Сколько секунд прошло по часам имитатора."""
        return (self._clock() - self._started) * self.speed

    def registers(self) -> list[int] | None:
        """Текущие значения регистров; ``None`` — устройство не отвечает."""
        elapsed = self.elapsed_s()
        pos = (self.skip_s + elapsed) % self.duration_s  # сценарий повторяется по кругу
        i = int(np.searchsorted(self._t, pos, side="right")) - 1
        if i < 0 or pos - self._t[i] > self.max_age_s:
            return None
        t_air, t_fruit, rh = self._values[i]
        now = int(self.epoch + elapsed)
        status = int(any(math.isnan(v) for v in (t_air, t_fruit, rh)))
        return [_encode(t_air, 0.1, True), _encode(t_fruit, 0.1, True), _encode(rh, 0.1, False), status,
                (now >> 16) & 0xFFFF, now & 0xFFFF]


def process_pdu(pdu: bytes, registers: list[int]) -> bytes:
    """Формирует ответ на запрос Modbus (функции 03 и 04) либо ответ-исключение."""
    function = pdu[0]
    if function not in (3, 4):
        return bytes([function | 0x80, 0x01])  # недопустимая функция
    if len(pdu) != 5:
        return bytes([function | 0x80, 0x03])
    address, count = struct.unpack(">HH", pdu[1:5])
    if not 1 <= count <= 125:
        return bytes([function | 0x80, 0x03])  # недопустимое значение
    if address + count > len(registers):
        return bytes([function | 0x80, 0x02])  # недопустимый адрес
    return bytes([function, 2 * count]) + struct.pack(f">{count}H", *registers[address:address + count])


class _Handler(socketserver.BaseRequestHandler):
    def _receive(self, size: int) -> bytes | None:
        data = b""
        while len(data) < size:
            chunk = self.request.recv(size - len(data))
            if not chunk:
                return None
            data += chunk
        return data

    def handle(self) -> None:
        while True:
            try:
                header = self._receive(7)  # заголовок MBAP
                if header is None:
                    return
                transaction, protocol, length, unit = struct.unpack(">HHHB", header)
                if protocol != 0 or not 2 <= length <= 254:
                    return
                pdu = self._receive(length - 1)
                if pdu is None:
                    return
                registers = self.server.source.registers()
                if registers is None:
                    return  # «обесточенное» устройство: рвём соединение без ответа
                reply = process_pdu(pdu, registers)
                self.request.sendall(struct.pack(">HHHB", transaction, 0, len(reply) + 1, unit) + reply)
            except OSError:
                return


class ModbusSimServer(socketserver.ThreadingTCPServer):
    """TCP-сервер имитатора. ``source`` — объект с методом ``registers()``."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], source):
        super().__init__(address, _Handler)
        self.source = source

    @property
    def port(self) -> int:
        return self.server_address[1]

    def start(self) -> threading.Thread:
        """Запускает сервер в фоновом потоке."""
        thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        thread.start()
        return thread


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Имитатор контроллера камеры (Modbus TCP)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5020)
    parser.add_argument("--speed", type=float, default=60.0, help="во сколько раз часы имитатора быстрее настоящих")
    parser.add_argument("--days", type=float, default=150.0, help="длина сценария, сут")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-days", type=float, default=3.0, help="с какого дня сценария начать")
    parser.add_argument("--days-back", type=float, default=0.0,
                        help="на сколько суток в прошлое поставить часы имитатора при запуске")
    args = parser.parse_args(argv)

    print(f"Расчёт сценария на {args.days:.0f} сут...", flush=True)
    scenario = demo_scenario(days=args.days, seed=args.seed)
    replay = ScenarioReplay(scenario, speed=args.speed, epoch=time.time() - args.days_back * 86400.0,
                            skip_s=args.skip_days * 86400.0)
    with ModbusSimServer((args.host, args.port), replay) as server:
        print(f"Имитатор Modbus TCP слушает {args.host}:{server.port}, ускорение времени {args.speed:g}. "
              "Остановка — Ctrl+C.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Имитатор остановлен.")


if __name__ == "__main__":
    main()
