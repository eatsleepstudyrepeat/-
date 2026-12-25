"""События и рекомендации, привязанные к интервалам измерений."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from django.utils import timezone
from django.utils.dateparse import parse_datetime

from coldstore import quality, readings


_EVENT_TITLES = {
    "cooling_failure": "Признаки отказа охлаждения",
    "power_outage": "Признаки перерыва электроснабжения",
    "possible_failure": "Возможный сбой охлаждения или питания",
}
_LEGACY_ALERT_TYPES = {"A40": "cooling_failure", "A41": "power_outage", "A42": "possible_failure"}
_CONDENSATION_ACTION = (
    "Проверьте приток тёплого влажного воздуха и циркуляцию в камере. "
    "Осмотрите плоды на наличие влаги."
)
_OBSERVED = {
    "t_high": ("Повышение температуры воздуха", "t_air", "°C", max),
    "t_low": ("Понижение температуры воздуха", "t_air", "°C", min),
    "tf_high": ("Повышение температуры поверхности плодов", "t_fruit", "°C", max),
    "tf_low": ("Понижение температуры поверхности плодов", "t_fruit", "°C", min),
    "rh_high": ("Повышение влажности воздуха", "rh", "%", max),
    "rh_low": ("Понижение влажности воздуха", "rh", "%", min),
}
_OTHER_OBSERVED = {"gap": "Пропуск показаний", "stall": "Изменение цикла охлаждения"}
_CHANNEL_OBSERVED = {
    "t_air": "Отклонение температуры воздуха",
    "t_fruit": "Отклонение температуры поверхности плодов",
    "rh": "Отклонение влажности воздуха",
}


def visible_events(events):
    return [event for event in events if event.kind not in {"door", "other"}]


def visible_chain(steps):
    return [step for step in steps if not ("Правило C23b " in step and "«открытие двери»" in step)]


def _display_label(row):
    """Сохраняем прогноз отдельно от категории для фильтра, в том числе у старых расчётов."""
    row = dict(row)
    if row.get("rule") == "A42":
        row.setdefault("model_kind", row["kind"])
        row.update(kind="possible_failure", title=_EVENT_TITLES["possible_failure"], level="warning")
    elif row["level"] == "info" and row.get("text") and row["kind"] in {"defrost", "ventilation"}:
        # У информационных записей text содержит причину проверки от классификатора.
        row["level"] = "review"
    return row


def _observed(event, frame, times):
    observed = _OBSERVED.get(event.trigger)
    if observed is None:
        return _OTHER_OBSERVED.get(event.trigger, ""), ""
    title, channel, unit, extreme = observed
    if times is None:
        return _CHANNEL_OBSERVED[channel], ""
    first = times.searchsorted(event.start.timestamp())
    end = times.searchsorted(event.end.timestamp(), side="right")
    window = frame.iloc[first:end]
    values = window[channel].to_numpy(dtype=float)
    values = values[quality.ok_mask(window, channel) & np.isfinite(values)]
    if values.size == 0:
        return _CHANNEL_OBSERVED[channel], ""
    boundary = extreme(values)
    if boundary == values[0]:
        # Детектор сравнивает со своей полосой. Из этого не следует, что
        # необработанные показания с начала выделенного окна росли или падали.
        title = _CHANNEL_OBSERVED[channel]
    value = f"{boundary:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    label = "Минимум" if extreme is min else "Максимум"
    return title, f"{label} за интервал — {value} {unit}."


def build_timeline(result, alerts, frame=None):
    """Подготавливает JSON-записи истории без повторного расчёта."""
    alert_by_interval = {
        (item.event.kind, item.event.start, item.event.end): item for item in alerts
    }
    rows = []
    times = readings.seconds(frame) if frame is not None else None
    for event in result.events:
        if event.kind == "door":
            continue
        observed, detail = _observed(event, frame, times)
        if event.kind == "other":
            rows.append({
                "kind": "unclassified", "title": observed or "Отклонение в показаниях",
                "start": event.start.isoformat(), "end": event.end.isoformat(),
                "level": "review", "observation_detail": detail,
                "text": "Причина не установлена.",
                "action": "Сверьте график с журналом оборудования и показаниями других датчиков.",
                "rule": "", "confidence": None,
            })
            continue
        alert = alert_by_interval.get((event.kind, event.start, event.end))
        title_key = alert.alarm.code if alert else event.kind
        rows.append({
            "kind": event.kind,
            "title": _EVENT_TITLES.get(title_key, event.title.capitalize()),
            "start": event.start.isoformat(),
            "end": event.end.isoformat(),
            "level": alert.alarm.level if alert else "info",
            "text": alert.alarm.text if alert else event.review,
            "action": alert.action if alert else "",
            "rule": alert.alarm.rule_id if alert else "",
            "confidence": 100 * float(event.confidence),
            "observation": observed,
            "observation_detail": detail,
        })

    # Нарушение границы влажности фиксируем независимо от гипотезы классификатора.
    for interval in getattr(result.conclusion, "violations", ()):
        if interval.kind not in {"rh_low", "rh_high"}:
            continue
        rule = next((f.rule_id for f in result.conclusion.findings if f.code == interval.kind), "")
        rows.append({
            "kind": interval.kind, "title": interval.title.capitalize(),
            "start": interval.start.isoformat(), "end": interval.end.isoformat(),
            "level": "warning", "confidence": None, "rule": rule,
            "text": f"Нарушение режима влажности длилось {interval.hours:.1f} ч.".replace(".", ",", 1),
            "action": "Сверьте показания с другим датчиком. Проверьте увлажнение и воздухообмен.",
        })

    condensation_rule = next((item.rule_id for item in result.conclusion.findings
                              if item.code == "condensation"), "")
    for interval in result.conclusion.condensation:
        excess = f"{interval.extreme:.1f}".replace(".", ",")
        rows.append({
            "kind": "condensation",
            "title": "Риск конденсации",
            "start": interval.start.isoformat(),
            "end": interval.end.isoformat(),
            "level": "warning",
            "text": f"Расчётная точка росы превышала температуру поверхности плодов до {excess} °C.",
            "action": _CONDENSATION_ACTION,
            "rule": condensation_rule,
            "confidence": None,
        })
    # Новые записи идут после известных типов, сохраняя номера прежних ссылок на графики.
    return sorted(map(_display_label, rows),
                  key=lambda row: (row["kind"] != "unclassified", parse_datetime(row["start"])), reverse=True)


def read_timeline(payload):
    """Преобразует даты для страницы камеры, включая сохранённые ранее отчёты."""
    if "timeline" in payload:
        return [
            {**_display_label(row), "start": parse_datetime(row["start"]),
             "end": parse_datetime(row["end"]) if row["end"] else None}
            for row in payload["timeline"] if row["kind"] != "door"
        ]

    zone = ZoneInfo(payload.get("timezone", "UTC"))
    rows = []
    for alert in payload.get("alerts", []):
        kind = _LEGACY_ALERT_TYPES.get(alert["rule"], "alert")
        start = datetime.strptime(alert["time"], "%d.%m.%Y %H:%M")
        rows.append({
            "kind": kind,
            "title": _EVENT_TITLES.get(kind, "Предупреждение"),
            "start": timezone.make_aware(start, zone),
            "end": None,
            "level": "critical" if kind in {"cooling_failure", "power_outage"} else "warning",
            "text": alert["text"],
            "action": alert["action"],
            "rule": alert["rule"],
            "confidence": None,
        })
    return rows
