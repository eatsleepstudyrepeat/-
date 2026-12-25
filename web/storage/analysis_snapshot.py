"""Подготовка отчёта без повторного вычисления и обращения к исходным данным."""

from django.utils import timezone
from django.utils.dateparse import parse_datetime

from .demo_labels import compare_scenario
from .incident_timeline import build_timeline, visible_chain


def _date(moment):
    return timezone.localtime(moment).strftime("%d.%m.%Y %H:%M")


def snapshot_data(batch, variety, norm, context, weighings):
    """Фиксирует вывод и использованные данные, чтобы PDF соответствовал расчёту."""
    result = context["result"]
    timeline = build_timeline(result, context["alerts"], context.get("frame"))
    if batch.chamber.site.is_demo:
        compare_scenario(timeline, context.get("scenario_labels"))
    facts = result.conclusion.facts
    limits = ("t_min", "t_max", "rh_min", "rh_max")
    comparisons = {
        parse_datetime(row["ts"]): row for row in result.loss.weighings
    } if result.loss else {}
    measurements = []
    for row in weighings:
        comparison = comparisons.get(row.date, {})
        measurements.append({
            "date": _date(row.date), "mass": float(row.sample_kg),
            "actual": comparison.get("measured_pct"),
            "before": comparison.get("calculated_pct"),
            "after": comparison.get("calibrated_pct"),
        })
    return {
        "batch": batch.name,
        "variety": variety.name,
        "site": batch.chamber.site.name,
        "chamber": batch.chamber.name,
        "sensor_id": context.get("sensor_id"),
        "timezone": batch.chamber.site.timezone,
        "is_demo": batch.chamber.site.is_demo,
        "period_start": _date(batch.loaded_at),
        "period_end": _date(context["end"]),
        "mass_kg": float(batch.mass_kg),
        "regime_source": variety.source,
        "regime_verified": variety.verified,
        "norm_verified": norm.verified if norm else None,
        "limits": {name: facts.get(name) for name in limits},
        "conclusion": result.conclusion.text,
        "chain": visible_chain(result.conclusion.chain()),
        "violations": [
            {"title": item.title, "start": _date(item.start), "end": _date(item.end), "hours": item.hours}
            for item in result.conclusion.violations
        ],
        "violation_hours": facts.get("violation_hours", 0),
        "measurement_count": result.quality.total,
        "measurement_flags": context["flags"],
        "events_count": len(timeline),
        "classifier_warning": context["classifier_warning"],
        "alerts": [
            {"time": _date(parse_datetime(item["start"])), "rule": item["rule"] or "Точка росы",
             "text": item["text"], "action": item["action"]}
            for item in timeline if item["level"] in {"critical", "warning"} and item["action"]
        ],
        "timeline": timeline,
        "loss": result.loss.to_dict() if result.loss else None,
        "loss_error": result.loss_error,
        "weighings": measurements,
    }
