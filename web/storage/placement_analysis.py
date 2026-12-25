"""Расчёт партии, размещённой в нескольких камерах одного объекта."""

from decimal import Decimal
from types import SimpleNamespace

from django.db.models import Count, Max
from django.utils import timezone

from coldstore.kb import KnowledgeBaseError

from .analysis_snapshot import snapshot_data
from .models import Measurement


def _validate_layout(batch, placements):
    chambers = [placement.chamber for placement in placements]
    ids = {chamber.pk for chamber in chambers}
    if len(placements) < 2 or len(ids) != len(chambers) or batch.chamber_id not in ids:
        raise ValueError("Укажите несколько разных камер, включая основную камеру партии.")
    if any(chamber.site_id != batch.chamber.site_id for chamber in chambers):
        raise ValueError("Все камеры партии должны относиться к одному объекту хранения.")
    if (
        any(row.mass_kg <= 0 for row in placements)
        or sum((row.mass_kg for row in placements), Decimal("0")) != batch.mass_kg
    ):
        raise ValueError("Сумма масс по камерам должна равняться массе партии при закладке.")


def _common_end(batch, placements):
    if batch.closed_at:
        return batch.closed_at
    # У открытой партии сравниваем оценки за один период, доступный по всем её рядам.
    latest = Measurement.objects.filter(
        sensor__chamber_id__in=[row.chamber.pk for row in placements],
        sensor__is_main=True,
        ts__gte=batch.loaded_at,
        ts__lte=timezone.now(),
    ).order_by().values("sensor__chamber_id").annotate(
        readings=Count("pk"), latest=Max("ts"),
    ).filter(readings__gte=2).values_list("latest", flat=True)
    return min(latest, default=batch.loaded_at)


def _period_label(moment):
    return timezone.localtime(moment).strftime("%d.%m.%Y %H:%M")


def _empty_room(shared, placement, error):
    return {
        **shared,
        "chamber": placement.chamber.name,
        "chamber_id": placement.chamber.pk,
        "mass_kg": float(placement.mass_kg),
        "analysis_error": error,
        "loss_error": error,
        "conclusion": error,
    }


def analyse_placements(batch, placements, kb, analyse_one):
    """Сохраняет отдельные выводы по камерам и суммирует доступную полную оценку."""
    placements = list(placements)
    _validate_layout(batch, placements)
    primary = batch.chamber
    site = primary.site
    variety = kb.variety(batch.variety_code)
    end = _common_end(batch, placements)
    with timezone.override(site.timezone):
        common = {
            "batch": batch.name,
            "variety": variety.name,
            "site": site.name,
            "timezone": site.timezone,
            "is_demo": site.is_demo,
            "period_start": _period_label(batch.loaded_at),
            "period_end": _period_label(end),
            "regime_source": variety.source,
            "regime_verified": variety.verified,
            "norm_verified": None,
            "measurement_count": 0,
            "measurement_flags": [],
            "limits": {},
            "violations": [],
            "violation_hours": 0,
            "events_count": 0,
            "classifier_warning": "",
            "alerts": [],
            "timeline": [],
            "weighings": [],
            "chain": [],
            "loss": None,
            "sensor_id": None,
        }
        rooms = []
        for placement in placements:
            chamber = placement.chamber
            try:
                context = analyse_one(
                    batch, (), kb, chamber=chamber, mass_kg=placement.mass_kg, end_at=end,
                )
            except (KnowledgeBaseError, ValueError) as exc:
                context = {"analysis_error": str(exc)}
            if "result" not in context:
                rooms.append(_empty_room(common, placement, context["analysis_error"]))
                continue
            room_batch = SimpleNamespace(
                name=batch.name, loaded_at=batch.loaded_at, chamber=chamber, mass_kg=placement.mass_kg,
            )
            report = snapshot_data(room_batch, variety, kb.norm_for(variety, chamber.cooled), context, ())
            report["chamber_id"] = chamber.pk
            rooms.append(report)

    unavailable = [room["chamber"] for room in rooms if not room["loss"]]
    loss_error, total = "", None
    if unavailable:
        loss_error = "Для суммарной оценки убыли нужен расчёт по всем камерам. Нет оценки: " + ", ".join(unavailable) + "."
    else:
        losses = [room["loss"] for room in rooms]
        lost_mass = sum(loss["loss_kg"] for loss in losses)
        total = {
            "loss_kg": lost_mass,
            "loss_pct": 100 * lost_mass / float(batch.mass_kg),
            "loss_money": sum(loss["loss_money"] for loss in losses),
            "coverage": min(loss["coverage"] for loss in losses),
            "norm_pct": None,
            "norm_complete": False,
            "weighings": [],
        }

    return {
        **common,
        "chamber": ", ".join(room["chamber"] for room in rooms),
        "chambers": rooms,
        "mass_kg": float(batch.mass_kg),
        "conclusion": "Показания, заключения и предупреждения приведены отдельно по каждой камере.",
        "measurement_count": sum(room["measurement_count"] for room in rooms),
        "events_count": sum(room["events_count"] for room in rooms),
        "classifier_warning": next((room["classifier_warning"] for room in rooms if room["classifier_warning"]), ""),
        "loss": total,
        "loss_error": loss_error,
    }
