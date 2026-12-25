"""Интерфейс драйвера источника данных и реестр драйверов."""

from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, ClassVar

import pandas as pd


class DriverError(Exception):
    """Ошибка источника: неверная настройка, недоступность, неверный формат.

    Текст ошибки предназначен для показа пользователю и записи в журнал.
    """


@dataclass(frozen=True)
class Param:
    """Описание параметра настройки драйвера (по нему строится форма)."""

    name: str
    title: str
    type: str = "str"  # str | int | float | bool | choice | json
    required: bool = False
    default: Any = None
    choices: tuple = ()
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None


@dataclass
class FetchResult:
    """Результат обращения к источнику."""

    frame: pd.DataFrame  # измерения в единой модели (см. coldstore.readings)
    report: dict[str, Any] = field(default_factory=dict)  # сведения для отчёта о загрузке


class Driver(ABC):
    """Базовый класс драйвера.

    Наследник задаёт ``kind`` (код), ``title`` (название для интерфейса),
    ``scope`` — что описывают данные: ``"chamber"`` (камера) или
    ``"weather"`` (наружный воздух), ``mode`` — ``"file"`` (разовая загрузка)
    или ``"poll"`` (периодический опрос), перечень ``params`` и метод ``fetch``.
    """

    kind: ClassVar[str] = ""
    title: ClassVar[str] = ""
    scope: ClassVar[str] = "chamber"
    mode: ClassVar[str] = "poll"
    params: ClassVar[tuple[Param, ...]] = ()

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = self.validate(config or {})

    @classmethod
    def validate(cls, config: dict[str, Any]) -> dict[str, Any]:
        """Проверяет настройку и подставляет значения по умолчанию."""
        known = {p.name for p in cls.params}
        result = {k: v for k, v in config.items() if k not in known}
        for p in cls.params:
            value = config.get(p.name, p.default)
            if value is None or value == "":
                if p.required:
                    raise DriverError(f"Не задан параметр «{p.title}» ({p.name}).")
                result[p.name] = p.default
                continue
            try:
                if p.type == "int":
                    value = int(value)
                elif p.type == "float":
                    value = float(str(value).replace(",", "."))
                elif p.type == "bool":
                    value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "да", "yes")
                elif p.type in ("str", "choice"):
                    value = str(value)
            except (TypeError, ValueError):
                raise DriverError(f"Параметр «{p.title}»: недопустимое значение {value!r}.") from None
            if p.type == "choice" and value not in p.choices:
                raise DriverError(
                    f"Параметр «{p.title}»: {value!r}; допустимо: {', '.join(map(str, p.choices))}."
                )
            if p.minimum is not None and value < p.minimum or p.maximum is not None and value > p.maximum:
                raise DriverError(
                    f"Параметр «{p.title}»: значение {value} вне диапазона {p.minimum}…{p.maximum}."
                )
            result[p.name] = value
        return result

    @abstractmethod
    def fetch(self) -> FetchResult:
        """Получает измерения от источника и приводит их к единой модели."""


_REGISTRY: dict[str, type[Driver]] = {}
_discovered = False


def register(cls: type[Driver]) -> type[Driver]:
    """Декоратор: добавляет драйвер в реестр по его коду ``kind``."""
    if not cls.kind:
        raise ValueError(f"У драйвера {cls.__name__} не задан код kind")
    _REGISTRY[cls.kind] = cls
    return cls


def discover() -> None:
    """Находит драйверы: модули этого пакета и точки входа ``coldstore.drivers``."""
    global _discovered
    if _discovered:
        return
    package = importlib.import_module(__package__)
    for info in pkgutil.iter_modules(package.__path__):
        if info.name != "base":
            importlib.import_module(f"{__package__}.{info.name}")
    for entry in metadata.entry_points(group="coldstore.drivers"):
        entry.load()
    _discovered = True


def kinds() -> dict[str, type[Driver]]:
    """Все известные драйверы: код -> класс."""
    discover()
    return dict(sorted(_REGISTRY.items()))


def get(kind: str) -> type[Driver]:
    discover()
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise DriverError(f"Неизвестный тип источника: {kind!r}.") from None


def create(kind: str, config: dict[str, Any] | None = None) -> Driver:
    """Создаёт драйвер по коду и настройке."""
    return get(kind)(config)
