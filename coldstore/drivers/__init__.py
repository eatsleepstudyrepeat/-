"""Драйверы источников данных.

Новый источник подключается без изменения ядра (ТЗ, п. 4.6.4): достаточно
положить в этот каталог модуль с классом-наследником ``Driver``, помеченным
декоратором ``@register``, либо объявить его во внешнем пакете через точку
входа группы ``coldstore.drivers``.
"""

from .base import (
    Driver,
    DriverError,
    FetchResult,
    Param,
    create,
    discover,
    get,
    kinds,
    register,
)

__all__ = [
    "Driver",
    "DriverError",
    "FetchResult",
    "Param",
    "create",
    "discover",
    "get",
    "kinds",
    "register",
]
