"""Периодический опрос источников.

``PollJob`` связывает драйвер с обработчиками данных и ошибок. При сбое
источника ошибка передаётся в журнал, работа продолжается, а следующая
попытка выполняется через заданный интервал повтора (ТЗ, п. 4.2.4).
Планировщик (APScheduler в веб-слое либо простой цикл ``run``) вызывает
``run_once`` и получает время до следующего вызова.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from .drivers.base import Driver, DriverError

POLL_PERIOD_MIN_S = 10.0  # ТЗ, п. 4.1.3: период опроса от 10 с до 10 мин
POLL_PERIOD_MAX_S = 600.0


def validate_poll_period(period_s: float) -> float:
    """Проверяет период опроса контроллера."""
    period_s = float(period_s)
    if not POLL_PERIOD_MIN_S <= period_s <= POLL_PERIOD_MAX_S:
        raise ValueError(
            f"Период опроса должен быть от {POLL_PERIOD_MIN_S:.0f} с до {POLL_PERIOD_MAX_S / 60:.0f} мин."
        )
    return period_s


@dataclass
class PollJob:
    """Задание опроса одного источника."""

    driver: Driver
    period_s: float
    retry_s: float
    on_data: Callable[[pd.DataFrame], None]
    on_error: Callable[[str], None]
    name: str = ""
    failures: int = field(default=0, init=False)  # число неудач подряд

    def run_once(self) -> float:
        """Один опрос. Возвращает, через сколько секунд опрашивать снова."""
        try:
            result = self.driver.fetch()
        except DriverError as exc:
            self.failures += 1
            self.on_error(str(exc))
            return self.retry_s
        except Exception as exc:  # ошибка в самом драйвере не должна останавливать опрос
            self.failures += 1
            self.on_error(f"Внутренняя ошибка драйвера {self.driver.kind}: {exc!r}")
            return self.retry_s
        self.failures = 0
        self.on_data(result.frame)
        return self.period_s

    def run(self, stop: threading.Event) -> None:
        """Опрашивает источник, пока не установлен флаг ``stop``."""
        while not stop.is_set():
            stop.wait(self.run_once())
