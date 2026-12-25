"""Фильтры и страницы сохранённых событий для карточки камеры."""

from urllib.parse import urlencode

from django.core.paginator import Paginator


LEVEL_OPTIONS = (
    ("attention", "Требуют внимания"),
    ("all", "Все уровни"),
    ("critical", "Срочная проверка"),
    ("warning", "Предупреждения"),
    ("review", "Наблюдения без тревоги"),
    ("info", "Штатные события"),
)
TYPE_TITLES = {
    "cooling_failure": "Отказ охлаждения",
    "power_outage": "Перерыв электроснабжения",
    "possible_failure": "Возможный сбой",
    "defrost": "Оттайка испарителя",
    "ventilation": "Проветривание",
    "rh_low": "Пониженная влажность",
    "rh_high": "Повышенная влажность",
    "condensation": "Риск конденсации",
    "unclassified": "Причина не установлена",
}


def browse_events(timeline, query, *, batch, sensor, days):
    """Сохраняет номера эпизодов при фильтрации и перелистывании."""
    types = {row["kind"]: TYPE_TITLES.get(row["kind"], row["title"]) for row in timeline}
    attention = sum(row["level"] in {"critical", "warning"} for row in timeline)
    review = sum(row["level"] == "review" for row in timeline)
    level = query.get("event_level")
    if level not in dict(LEVEL_OPTIONS):
        level = "attention" if attention else "all"
    kind = query.get("event_type", "")
    if kind not in types:
        kind = ""

    filtered = [
        row for row in timeline
        if (not kind or row["kind"] == kind)
        and (level == "all" or level == row["level"]
             or (level == "attention" and row["level"] in {"critical", "warning"}))
    ]
    page = Paginator(filtered, 15).get_page(query.get("event_page"))
    filters = {"event_level": level, "event_type": kind}
    chart = {"days": days}
    if batch:
        chart["batch"] = batch.pk
    if sensor:
        chart["sensor"] = sensor.pk

    rows = []
    for row in page.object_list:
        if "graph_url" in row:
            path, anchor = row["graph_url"].rsplit("#", 1)
            params = urlencode({**filters, "event_page": page.number})
            row = {**row, "graph_url": f"{path}&{params}#{anchor}"}
        rows.append(row)

    return {
        "type_options": sorted(types.items(), key=lambda option: option[1]),
        "level_options": LEVEL_OPTIONS,
        "level": level,
        "kind": kind,
        "items": rows,
        "attention": attention,
        "review": review,
        "routine": len(timeline) - attention - review,
        "page": page,
        "previous_query": (urlencode({**chart, **filters, "event_page": page.previous_page_number()})
                           if page.has_previous() else ""),
        "next_query": (urlencode({**chart, **filters, "event_page": page.next_page_number()})
                       if page.has_next() else ""),
        "reset_query": urlencode(chart),
        "chart_query": urlencode({**chart, **filters, "event_page": page.number}),
    }
