"""Рабочие страницы технолога. Расчёты выполняет ядро coldstore."""

import csv
from datetime import timedelta
from urllib.parse import urlencode

from django.contrib import messages
from django.db import IntegrityError, transaction
from django.db.models import F, OuterRef, Prefetch, Q, Subquery
from django.http import FileResponse, Http404, HttpResponseBadRequest, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.dateparse import parse_datetime
from django.views.decorators.http import require_GET, require_http_methods

from coldstore import readings
from coldstore.drivers import DriverError
from coldstore.events import default_classifier
from coldstore.kb import KnowledgeBase, KnowledgeBaseError
from coldstore.massloss import Weighing as ControlWeighing
from coldstore.pipeline import BatchInfo, analyze_batch
from coldstore.quality import FLAG_TITLES, describe_flags
from web.access import technologist_required

from .analysis_snapshot import snapshot_data
from .apple_kb import apple_varieties
from .chamber_events import browse_events
from .charts import build_chart
from .demo_labels import scenario_labels
from .event_advice import event_alerts
from .forms import BatchForm, ImportMeasurementsForm, WeighingForm
from .import_data import import_measurements, measurement_frame
from .incident_timeline import read_timeline, visible_chain, visible_events
from .models import Batch, BatchAnalysisSnapshot, BatchPlacement, Chamber, Measurement
from .placement_analysis import analyse_placements
from .report_pdf import ReportUnavailableError, build_pdf

PERIODS = {1: "Сутки", 7: "Неделя", 30: "30 дней", 90: "90 дней", 180: "180 дней"}
TEMPERATURE_CHANNELS = (
    ("t_air", "Воздух", "#1761a0"),
    ("t_fruit", "Поверхность плодов", "#ad4a11"),
)
HUMIDITY_CHANNELS = (("rh", "Относительная влажность", "#19704b"),)


def _chamber(pk):
    return get_object_or_404(Chamber.objects.select_related("site"), pk=pk, site__is_archived=False)


def _batches(kb=None):
    return Batch.objects.filter(
        chamber__site__is_archived=False, variety_code__in=apple_varieties(kb),
    ).select_related("chamber__site")


def _batches_for_chamber(chamber):
    return _batches().filter(Q(chamber=chamber) | Q(placements__chamber=chamber)).distinct()


def _chamber_graph_url(batch, episode=None, *, chamber_id=None):
    params = {"batch": batch.pk}
    if episode is not None:
        params["episode"] = episode
    url = reverse("storage:chamber_detail", args=[chamber_id or batch.chamber_id])
    return f"{url}?{urlencode(params)}#charts"


def _camera_reports(snapshot, chamber_id=None):
    if snapshot is None:
        return []
    data = snapshot.payload
    if "chambers" not in data:
        return [data]
    return [item for item in data["chambers"] if chamber_id is None or item["chamber_id"] == chamber_id]


def _timeline_context(batch, snapshot, *, chamber_id=None):
    reports = _camera_reports(snapshot, chamber_id)
    timeline = []
    for data in reports:
        for number, row in enumerate(read_timeline(data), 1):
            row["number"] = number
            if row["start"] is not None:
                row["graph_url"] = _chamber_graph_url(batch, number, chamber_id=data.get("chamber_id", chamber_id))
            if "chamber_id" in data:
                row["chamber_name"] = data["chamber"]
            timeline.append(row)
    if reports:
        timeline.sort(key=lambda row: row["start"] or batch.loaded_at, reverse=True)
    return {
        "timeline": timeline,
        "incident_warnings": [row for row in timeline if row["level"] in {"critical", "warning"}],
        "review_events": [row for row in timeline if row["level"] == "review"],
        "routine_events": [row for row in timeline if row["level"] == "info"],
        "has_analysis": any(not data.get("analysis_error") for data in reports),
        "analysis_chain": visible_chain(reports[0].get("chain", [])) if len(reports) == 1 else [],
    }


def _allocation_rows(batch, snapshot):
    by_chamber = {item["chamber_id"]: item for item in _camera_reports(snapshot) if "chamber_id" in item}
    return [{
        "chamber": allocation.chamber,
        "mass_kg": allocation.mass_kg,
        "report": by_chamber.get(allocation.chamber_id),
        "graph_url": _chamber_graph_url(batch, chamber_id=allocation.chamber_id),
    } for allocation in batch.camera_allocations()]


def _sensor(chamber, selected_id):
    sensors = chamber.sensors.order_by("-is_main", "name", "pk")
    if selected_id:
        try:
            sensor_pk = int(selected_id)
        except ValueError:
            raise Http404("Датчик не найден.") from None
        return get_object_or_404(sensors, pk=sensor_pk)
    return sensors.first()


@technologist_required
@require_GET
def chamber_list(request):
    latest = Measurement.objects.filter(sensor__chamber=OuterRef("pk"), sensor__is_main=True).order_by("-ts")
    latest_batch = _batches().filter(
        Q(chamber=OuterRef("pk")) | Q(placements__chamber=OuterRef("pk")),
    ).order_by("-loaded_at", "-pk")
    chambers = list(Chamber.objects.filter(site__is_archived=False).select_related("site").annotate(
        latest_batch_id=Subquery(latest_batch.values("pk")[:1]),
        latest_ts=Subquery(latest.values("ts")[:1]),
        latest_temperature=Subquery(latest.values("t_air")[:1]),
        latest_humidity=Subquery(latest.values("rh")[:1]),
        latest_quality=Subquery(latest.values("quality")[:1]),
    ).order_by("site__name", "name"))
    batches = Batch.objects.select_related("analysis_snapshot").in_bulk(
        chamber.latest_batch_id for chamber in chambers if chamber.latest_batch_id is not None
    )
    previews = []
    for chamber in chambers:
        batch = chamber.latest_batch = batches.get(chamber.latest_batch_id)
        snapshot = getattr(batch, "analysis_snapshot", None)
        report = _timeline_context(batch, snapshot, chamber_id=chamber.pk)
        warnings = report["incident_warnings"]
        critical = next((row for row in warnings if row["level"] == "critical"), None)
        chamber.warning_count = len(warnings)
        chamber.has_critical = critical is not None
        chamber.has_analysis = report["has_analysis"]
        if warnings:
            previews.append({"chamber": chamber, "event": critical or warnings[0]})

    groups = {
        "all": chambers,
        "warnings": [chamber for chamber in chambers if chamber.warning_count],
        "pending": [chamber for chamber in chambers if chamber.latest_batch and not chamber.has_analysis],
        "no_data": [chamber for chamber in chambers if chamber.latest_ts is None],
    }
    status = request.GET.get("status", "all")
    if status not in groups:
        status = "all"
    previews.sort(key=lambda item: not item["chamber"].has_critical)
    return render(request, "storage/chamber_list.html", {
        "chambers": groups[status],
        "status": status,
        "counts": {key: len(rows) for key, rows in groups.items()},
        "previews": previews[:4],
    })


@technologist_required
@require_GET
def chamber_detail(request, pk):
    chamber = _chamber(pk)
    sensors = chamber.sensors.order_by("-is_main", "name", "pk")
    batches = list(_batches_for_chamber(chamber).order_by("-loaded_at", "-pk"))
    selected_batch = request.GET.get("batch")
    batch = next((b for b in batches if str(b.pk) == selected_batch), None) if selected_batch else next(iter(batches), None)
    if selected_batch and batch is None:
        raise Http404("Партия не найдена в этой камере.")
    snapshot = getattr(batch, "analysis_snapshot", None)
    events = _timeline_context(batch, snapshot, chamber_id=chamber.pk)
    selected_episode = request.GET.get("episode")
    episode = None
    if selected_episode:
        episode = next((row for row in events["timeline"]
                        if str(row["number"]) == selected_episode and row["start"] is not None), None)
        if episode is None:
            raise Http404("Эпизод не найден в этой партии.")
    reports = _camera_reports(snapshot, chamber.pk)
    chart_sensor = reports[0].get("sensor_id") if episode and reports else None
    sensor = sensors.filter(pk=chart_sensor).first() if chart_sensor else _sensor(
        chamber, None if episode else request.GET.get("sensor"),
    )
    periods = PERIODS | ({0: "Весь период партии"} if batch else {})
    days = {str(key): key for key in periods}.get(request.GET.get("days"), 7)
    context = {
        "chamber": chamber, "sensors": sensors, "sensor": sensor, "periods": periods, "days": days,
        "batches": batches, "batch": batch, "episode": episode, **events,
        "event_browser": browse_events(events["timeline"], request.GET, batch=batch, sensor=sensor, days=days),
        "analysis_snapshot": snapshot,
    }
    measurements = sensor.measurements.all() if sensor else None
    if sensor and batch:
        measurements = measurements.filter(ts__gte=batch.loaded_at)
        if batch.closed_at:
            measurements = measurements.filter(ts__lte=batch.closed_at)
    latest = measurements.order_by("-ts").first() if sensor else None
    with timezone.override(chamber.site.timezone):
        if latest:
            context.update({"latest": latest, "latest_flags": describe_flags(latest.quality)})
        if latest:
            highlight = None
            if episode:
                first, last = episode["start"], episode["end"] or episode["start"]
                margin = max(timedelta(hours=1), (last - first) / 8)
                start, end = first - margin, last + margin
                if batch:
                    start = max(start, batch.loaded_at)
                    if batch.closed_at:
                        end = min(end, batch.closed_at)
                highlight = (first, last)
            else:
                end = min(latest.ts, batch.closed_at) if batch and batch.closed_at else latest.ts
                start = end - timedelta(days=days) if days else batch.loaded_at
                if batch:
                    start = max(start, batch.loaded_at)
            if start <= end:
                frame = measurement_frame(sensor, start, end)
                context.update({
                    "start": start,
                    "end": end,
                    "count": len(frame),
                    "temperature_chart": build_chart(
                        frame, TEMPERATURE_CHANNELS + (
                            (("dew_point", "Точка росы воздуха", "#19704b"),)
                            if episode and episode["kind"] == "condensation" else ()
                        ), start, end, highlight=highlight,
                    ),
                    "humidity_chart": build_chart(frame, HUMIDITY_CHANNELS, start, end, highlight=highlight),
                })
        return render(request, "storage/chamber_detail.html", context)


@technologist_required
@require_http_methods(["GET", "POST"])
def measurement_import(request, pk):
    chamber = _chamber(pk)
    batch_id = request.POST.get("batch") if request.method == "POST" else request.GET.get("batch")
    return_batch = None
    if batch_id:
        if not batch_id.isascii() or not batch_id.isdecimal() or len(batch_id) > 19:
            raise Http404("Партия не найдена в этой камере.")
        return_batch = get_object_or_404(_batches_for_chamber(chamber), pk=batch_id)
    sensors = chamber.sensors.all()
    if return_batch:
        sensors = sensors.filter(is_main=True)
    sensor = sensors.first() if return_batch else _sensor(chamber, request.GET.get("sensor"))
    form = ImportMeasurementsForm(
        request.POST if request.method == "POST" else None,
        request.FILES if request.method == "POST" else None,
        chamber=chamber,
        initial={"sensor": sensor},
    )
    if return_batch:
        form.fields["sensor"].queryset = sensors
    report = None
    if form.is_valid():
        sensor = form.cleaned_data["sensor"]
        try:
            report = import_measurements(sensor, form.cleaned_data["file"].read())
        except (DriverError, KnowledgeBaseError) as exc:
            form.add_error("file", str(exc))
    return render(request, "storage/measurement_import.html", {
        "chamber": chamber,
        "form": form,
        "report": report,
        "sensor": sensor,
        "has_sensors": sensors.exists(),
        "return_batch": return_batch,
    })


class _CsvRow:
    def write(self, value):
        return value


@technologist_required
@require_GET
def measurement_export(request, pk):
    chamber = _chamber(pk)
    sensor = _sensor(chamber, request.GET.get("sensor"))
    if sensor is None:
        return HttpResponseBadRequest("Сначала выберите датчик.")
    fields = (*readings.COLUMNS, "quality")
    records = sensor.measurements.order_by("ts").values_list(*fields)

    def rows():
        writer = csv.writer(_CsvRow(), delimiter=";")
        yield "﻿"
        yield writer.writerow(fields)
        for moment, *values in records.iterator(chunk_size=5000):
            yield writer.writerow((moment.isoformat(), *values))

    response = StreamingHttpResponse(rows(), content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="sensor-{sensor.pk}.csv"'
    return response


@technologist_required
@require_GET
def batch_list(request):
    kb = KnowledgeBase.load()
    varieties = apple_varieties(kb)
    batches = list(_batches(kb).prefetch_related(Prefetch(
        "placements", queryset=BatchPlacement.objects.select_related("chamber"),
    )).annotate(
        saved_analysis_id=F("analysis_snapshot__id"),
        saved_loss=F("analysis_snapshot__payload__loss"),
    ).order_by("-loaded_at", "pk"))
    for batch in batches:
        batch.variety_name = varieties[batch.variety_code].name
        batch.rooms = batch.camera_allocations()
    groups = {
        "all": batches,
        "open": [batch for batch in batches if batch.closed_at is None],
        "closed": [batch for batch in batches if batch.closed_at is not None],
        "pending": [batch for batch in batches if batch.saved_analysis_id is None],
    }
    status = request.GET.get("status", "all")
    if status not in groups:
        status = "all"
    return render(request, "storage/batch_list.html", {
        "batches": groups[status],
        "status": status,
        "counts": {key: len(rows) for key, rows in groups.items()},
    })


@technologist_required
@require_GET
def help_page(request):
    return render(request, "storage/help.html")


@technologist_required
@require_http_methods(["GET", "POST"])
def batch_create(request, pk):
    chamber = _chamber(pk)
    with timezone.override(chamber.site.timezone):
        form = BatchForm(request.POST if request.method == "POST" else None, chamber=chamber)
        if form.is_valid():
            batch = form.save()
            messages.success(request, "Партия зарегистрирована.")
            return redirect("storage:batch_detail", pk=batch.pk)
        return render(request, "storage/batch_form.html", {"chamber": chamber, "form": form})


def _analyse(batch, weighings, kb, *, chamber=None, mass_kg=None, end_at=None):
    if chamber is None:
        chamber = batch.chamber
    sensor = chamber.sensors.filter(is_main=True).first()
    if sensor is None:
        return {"analysis_error": "Назначьте основной датчик камеры для расчёта."}
    frame = measurement_frame(sensor, batch.loaded_at, end_at or batch.closed_at)
    if len(frame) < 2:
        return {"analysis_error": "Для расчёта нужно хотя бы два измерения основного датчика за период хранения."}
    end = end_at or batch.closed_at or frame["ts"].iloc[-1].to_pydatetime()
    controls = tuple(
        ControlWeighing.from_masses(item.date, float(batch.sample_initial_kg), float(item.sample_kg))
        for item in weighings
    ) if batch.sample_initial_kg else ()
    info = BatchInfo(
        name=batch.name,
        variety=batch.variety_code,
        start=batch.loaded_at,
        mass_kg=float(batch.mass_kg if mass_kg is None else mass_kg),
        price_per_kg=float(batch.price_per_kg),
        weighings=controls,
        cooled=chamber.cooled,
        controlled_atmosphere=chamber.controlled_atmosphere,
    )
    sensors = None
    if chamber.sensors.count() >= int(kb.param("hot_spot.min_sensors", 3)):
        sensors = {other.name: measurement_frame(other, batch.loaded_at, end) for other in chamber.sensors.exclude(pk=sensor.pk)}
        sensors[sensor.name] = frame
    warning = ""
    try:
        classifier = default_classifier()
    except FileNotFoundError:
        classifier = None
        warning = "Файл модели отсутствует. Для распознавания событий запустите scripts/train_classifier.py."
    result = analyze_batch(
        kb, frame, info, classifier=classifier, end=end,
        tz=chamber.site.timezone, sensors=sensors, include_other=True, classify_events=not warning,
    )
    flags = [(title, result.quality.counts[flag.name]) for flag, title in FLAG_TITLES.items()
             if flag.name in result.quality.counts]
    loss_weighings = [
        {**row, "moment": parse_datetime(row["ts"])} for row in result.loss.weighings
    ] if result.loss else []
    return {
        "result": result, "classifier_warning": warning, "end": end, "frame": frame,
        "scenario_labels": scenario_labels(frame) if chamber.site.is_demo else None,
        "sensor_id": sensor.pk, "alerts": event_alerts(kb, list(reversed(visible_events(result.events)))),
        "flags": flags, "loss_weighings": loss_weighings,
    }


@technologist_required
@require_http_methods(["GET", "POST"])
def batch_detail(request, pk):
    kb = KnowledgeBase.load()
    varieties = apple_varieties(kb)
    batch = get_object_or_404(_batches(kb), pk=pk)
    snapshot = getattr(batch, "analysis_snapshot", None)
    variety = varieties[batch.variety_code]
    norm = kb.norm_for(variety, batch.chamber.cooled)
    weighings = list(batch.weighings.order_by("-date", "-pk"))
    can_calibrate = len(batch.camera_allocations()) == 1
    action = request.POST.get("action")
    with timezone.override(batch.chamber.site.timezone):
        form = WeighingForm(
            request.POST if action == "weigh" else None,
            batch=batch,
        ) if batch.sample_initial_kg and can_calibrate else None
        if form is not None and form.is_valid():
            try:
                form.save()
            except IntegrityError:
                form.add_error("date", "Для этого времени взвешивание уже записано.")
            else:
                messages.success(request, "Взвешивание записано.")
                return redirect(reverse("storage:batch_detail", kwargs={"pk": batch.pk}) + "#weighings")
        result = {}
        if action == "analyze":
            try:
                with transaction.atomic():
                    locked = get_object_or_404(_batches(kb).select_for_update(of=("self",)), pk=pk)
                    allocations = locked.camera_allocations()
                    if len(allocations) > 1:
                        payload = analyse_placements(locked, allocations, kb, _analyse)
                    else:
                        result = _analyse(locked, weighings, kb)
                        payload = snapshot_data(locked, variety, norm, result, weighings) if "result" in result else None
                    if payload is not None:
                        snapshot, _ = BatchAnalysisSnapshot.objects.update_or_create(batch=locked, defaults={"payload": payload})
            except (KnowledgeBaseError, ValueError) as exc:
                result = {"analysis_error": str(exc)}
        allocations = _allocation_rows(batch, snapshot)
        return render(request, "storage/batch_detail.html", {
            "batch": batch, "variety": variety, "norm": norm, "weighings": weighings,
            "form": form, "snapshot": snapshot, **result, **_timeline_context(batch, snapshot),
            "batch_main_sensor": batch.chamber.sensors.filter(is_main=True).first(),
            "batch_graph_url": _chamber_graph_url(batch),
            "allocations": allocations, "multi_chamber": len(allocations) > 1,
        })


@technologist_required
@require_GET
def batch_pdf(request, pk):
    snapshot = get_object_or_404(
        BatchAnalysisSnapshot.objects.filter(batch__in=_batches()),
        batch_id=pk,
    )
    try:
        pdf = build_pdf(snapshot)
    except ReportUnavailableError as exc:
        messages.error(request, str(exc))
        return redirect("storage:batch_detail", pk=pk)
    return FileResponse(pdf, as_attachment=True, filename=f"apple-batch-{pk}.pdf", content_type="application/pdf")
