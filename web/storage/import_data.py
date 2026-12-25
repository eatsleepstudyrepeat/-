"""Загрузка показаний регистратора и подготовка рядов для вычислительного ядра."""

from datetime import datetime
from typing import Any

import pandas as pd
from django.db import transaction

from coldstore import drivers, quality, readings
from coldstore.kb import KnowledgeBase

from .models import Measurement, Sensor


MEASUREMENT_COLUMNS = (*readings.COLUMNS, "quality")


def _as_frame(query, columns):
    frame = pd.DataFrame.from_records(query.iterator(chunk_size=5000), columns=columns)
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True).astype("datetime64[ns, UTC]")
    return frame.astype({name: float for name in readings.COLUMNS[1:]} | {"quality": "int16"})


def measurement_frame(sensor: Sensor, start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
    """Читает измерения по одному датчику, включая граничные метки времени."""
    rows = Measurement.objects.filter(sensor=sensor)
    if start is not None:
        rows = rows.filter(ts__gte=start)
    if end is not None:
        rows = rows.filter(ts__lte=end)
    return _as_frame(rows.order_by("ts").values_list(*MEASUREMENT_COLUMNS), MEASUREMENT_COLUMNS)


def import_measurements(sensor: Sensor, content: bytes) -> dict[str, Any]:
    """Разбирает содержимое файла и возвращает отчёт парсера и итог записи."""
    result = drivers.create("csv_file", {"content": content, "tz": sensor.chamber.site.timezone}).fetch()
    return result.report | save_measurements(sensor, result.frame)


def _nullable(value):
    return None if pd.isna(value) else float(value)


@transaction.atomic
def save_measurements(sensor: Sensor, frame: pd.DataFrame) -> dict[str, int]:
    """Дополняет ряд и пересчитывает флаги, сохраняя первые показания для каждой метки."""
    # PostgreSQL и datetime Django хранят время с точностью до микросекунд.
    incoming = frame.loc[:, readings.COLUMNS].copy()
    incoming["ts"] = incoming["ts"].dt.floor("us").astype("datetime64[ns, UTC]")
    incoming = incoming.drop_duplicates("ts", keep="first")
    if incoming.empty:
        return {"inserted": 0, "already_stored": 0}

    # Блокировка датчика сериализует загрузку файлов и будущую запись из опроса.
    Sensor.objects.select_for_update().only("id").get(pk=sensor.pk)
    old_rows = Measurement.objects.filter(sensor=sensor).order_by("ts")
    old_columns = ("id", *MEASUREMENT_COLUMNS)
    old = _as_frame(old_rows.values_list(*old_columns), old_columns)
    new = incoming.loc[~incoming["ts"].isin(old["ts"])].copy()
    counts = {"inserted": len(new), "already_stored": len(frame) - len(new)}
    if new.empty:
        return counts

    # Для флагов пропусков и залипания нужны измерения до и после загрузки.
    if old.empty:
        combined = new
    else:
        combined = pd.concat([old.loc[:, readings.COLUMNS], new], ignore_index=True)
    combined = combined.sort_values("ts", kind="stable")
    assessed, _ = quality.assess(combined, quality.QualityConfig.from_kb(KnowledgeBase.load()))
    flags = assessed.set_index("ts")["quality"]
    new["quality"] = new["ts"].map(flags)
    Measurement.objects.bulk_create(
        [
            Measurement(
                sensor=sensor, ts=row.ts.to_pydatetime(), quality=int(row.quality),
                t_air=_nullable(row.t_air), t_fruit=_nullable(row.t_fruit),
                rh=_nullable(row.rh), dew_point=_nullable(row.dew_point),
            )
            for row in new.itertuples(index=False)
        ],
        batch_size=2000,
    )

    old["new_quality"] = old["ts"].map(flags)
    changed = old.loc[old["quality"] != old["new_quality"], ["id", "new_quality"]]
    if not changed.empty:
        Measurement.objects.bulk_update(
            [Measurement(pk=pk, quality=int(value)) for pk, value in changed.itertuples(index=False, name=None)],
            ["quality"],
            batch_size=1000,
        )
    return counts
