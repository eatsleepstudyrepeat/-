"""Имитатор камеры хранения.

Нужен для трёх задач: получение размеченной обучающей выборки для
классификатора событий, демонстрационный набор данных и имитатор
контроллера Modbus для демонстрационного режима (ТЗ, п. 4.6.5).
"""

from .chamber import (ChamberParams, EventLabel, EventSpec, Scenario,  # noqa: F401
                      make_weather, simulate)
from .scenarios import (demo_scenario, generate_dataset, random_events,  # noqa: F401
                        random_params)
