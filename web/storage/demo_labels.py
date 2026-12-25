"""Сверка с журналом имитатора после расчёта. На вход модели эти метки не поступают."""

import hashlib
import json
from pathlib import Path

import numpy as np
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from coldstore.readings import CHANNELS


CATALOG = Path(__file__).resolve().parents[2] / "demo" / "season_labels.json"


def series_digest(frame):
    """Сопоставляем весь ряд, а не название партии или номер датчика."""
    digest = hashlib.sha256(frame.ts.to_numpy(dtype="<M8[ns]").tobytes())
    values = frame[list(CHANNELS)].to_numpy(dtype="<f8", copy=True)
    values[values == 0] = 0.0  # PostgreSQL может вернуть +0 вместо −0.
    values[np.isnan(values)] = np.nan
    digest.update(values.tobytes())
    return digest.hexdigest()


def scenario_labels(frame):
    if not CATALOG.is_file():
        return None
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    return catalog.get(series_digest(frame), {}).get("events")


def compare_scenario(timeline, labels):
    """Сравниваем только по классу и пересечению времени. Границы прогноза не заменяем."""
    if labels is None:
        return
    for row in timeline:
        if row["kind"] in {"condensation", "unclassified"}:
            # Эти записи описывают показания. У них нет заявленной технологической причины.
            continue
        start, end = parse_datetime(row["start"]), parse_datetime(row["end"])
        kinds = ({"power_outage", "cooling_failure"} if row["kind"] == "possible_failure"
                 else {row["kind"]})
        matches = [lab for lab in labels if lab["kind"] in kinds
                   and parse_datetime(lab["start"]) < end and parse_datetime(lab["end"]) > start]
        if not matches:
            row["reference"] = "В учебном сценарии такого события в это время нет."
            if row["level"] == "info":
                row["level"] = "review"
            continue
        intervals = []
        for lab in matches:
            times = [timezone.localtime(parse_datetime(lab[key])).strftime("%d.%m.%Y %H:%M:%S")
                     for key in ("start", "end")]
            intervals.append(" — ".join(times))
        row["reference"] = "Интервал в учебном сценарии — " + ", ".join(intervals) + "."
