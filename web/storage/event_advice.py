"""Действия технолога по событиям из анализа партии."""

from dataclasses import dataclass

from coldstore.events import Event
from coldstore.kb import Engine, KnowledgeBase, Output


_ACTIONS = {
    "cooling_failure": (
        "Сверьте событие с журналом холодильной установки. Проверьте, вернулась ли температура к уставке. "
        "Если партия ещё хранится, взвесьте контрольный образец."
    ),
    "power_outage": (
        "Сверьте время с журналом питания и связи. Проверьте, возобновились ли показания датчиков "
        "и восстановился ли режим в камере."
    ),
    "possible_failure": (
        "Сверьте показания с журналом оборудования и связи. Уточните у технолога, "
        "была ли в это время загрузка, оттайка или смена уставки."
    ),
}


@dataclass(frozen=True)
class EventAlert:
    """Сработавшее правило и действие для одного события."""

    event: Event
    alarm: Output
    action: str


def event_alerts(kb: KnowledgeBase, events: list[Event]) -> list[EventAlert]:
    """Применяет правила тревог к эпизодам за период анализа партии."""
    engine = Engine(kb)
    alerts = []
    for event in events:
        if event.kind not in ("cooling_failure", "power_outage"):
            continue
        facts = {
            "active_event": event.kind,
            "active_event_hours": (event.end - event.start).total_seconds() / 3600,
            "active_event_review": event.review or None,
        }
        for alarm in engine.run(facts, "alarm").of_kind("alarm"):
            if alarm.code in _ACTIONS:
                alerts.append(EventAlert(event, alarm, _ACTIONS[alarm.code]))
    return alerts
