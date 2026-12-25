"""Драйвер сервиса метеоданных Open-Meteo.

Получает по координатам объекта почасовые температуру, относительную
влажность и точку росы наружного воздуха в формате JSON (ТЗ, пп. 4.1.2, 4.5.2):
фактические значения за прошедшие дни и прогноз на ближайшие.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd

from ..readings import TS, normalize_frame
from .base import Driver, DriverError, FetchResult, Param, register

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,relative_humidity_2m,dew_point_2m"


@register
class OpenMeteoDriver(Driver):
    kind = "open_meteo"
    title = "Метеоданные Open-Meteo"
    scope = "weather"
    mode = "poll"
    params = (
        Param("latitude", "Широта, °", "float", required=True, minimum=-90, maximum=90),
        Param("longitude", "Долгота, °", "float", required=True, minimum=-180, maximum=180),
        Param("past_days", "Прошедших дней", "int", default=2, minimum=0, maximum=92),
        Param("forecast_days", "Дней прогноза", "int", default=2, minimum=1, maximum=16),
        Param("timeout", "Тайм-аут ответа, с", "float", default=15.0, minimum=1, maximum=120),
        Param("url", "Адрес сервиса", default=FORECAST_URL),
    )

    def build_url(self) -> str:
        c = self.config
        query = urllib.parse.urlencode({
            "latitude": c["latitude"],
            "longitude": c["longitude"],
            "hourly": HOURLY,
            "timezone": "UTC",
            "past_days": c["past_days"],
            "forecast_days": c["forecast_days"],
        }, safe=",")
        return f"{c['url']}?{query}"

    def fetch(self) -> FetchResult:
        url = self.build_url()
        try:
            with urllib.request.urlopen(url, timeout=self.config["timeout"]) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            raise DriverError(f"Сервис метеоданных ответил ошибкой {exc.code}.") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise DriverError(f"Сервис метеоданных недоступен: {getattr(exc, 'reason', exc)}.") from None
        except ValueError:
            raise DriverError("Сервис метеоданных вернул ответ не в формате JSON.") from None
        frame = parse_response(payload)
        return FetchResult(frame, {"url": url, "rows": len(frame)})


def parse_response(payload: dict[str, Any]) -> pd.DataFrame:
    """Преобразует ответ Open-Meteo в единую модель (``t_fruit`` пуст)."""
    if payload.get("error"):
        raise DriverError(f"Сервис метеоданных сообщил об ошибке: {payload.get('reason', 'без пояснения')}.")
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise DriverError("В ответе сервиса метеоданных нет почасовых значений.")
    try:
        frame = pd.DataFrame({
            TS: pd.to_datetime(hourly["time"], utc=True),
            "t_air": hourly["temperature_2m"],
            "rh": hourly["relative_humidity_2m"],
            "dew_point": hourly.get("dew_point_2m"),
        })
    except (KeyError, ValueError) as exc:
        raise DriverError(f"Неожиданный состав ответа сервиса метеоданных: {exc}.") from None
    frame = normalize_frame(frame)
    return frame.dropna(subset=["t_air", "rh"], how="all").reset_index(drop=True)
