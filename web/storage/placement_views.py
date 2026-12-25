"""Форма изменения размещения партии без изменения её исходной массы."""

from django.contrib import messages
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods

from web.access import technologist_required

from .apple_kb import apple_varieties
from .models import Batch, BatchAnalysisSnapshot, BatchPlacement
from .placement_forms import BatchPlacementsForm


@technologist_required
@require_http_methods(["GET", "POST"])
@transaction.atomic
def edit_placements(request, pk):
    batches = Batch.objects.select_related("chamber__site").filter(
        chamber__site__is_archived=False, variety_code__in=apple_varieties(),
    )
    if request.method == "POST":
        batches = batches.select_for_update(of=("self",))
    batch = get_object_or_404(batches, pk=pk)
    form = BatchPlacementsForm(request.POST if request.method == "POST" else None, batch=batch)
    if form.is_valid():
        if form.allocations != form.current:
            batch.placements.all().delete()
            if len(form.allocations) > 1:
                BatchPlacement.objects.bulk_create([
                    BatchPlacement(batch=batch, chamber_id=chamber_id, mass_kg=mass_kg)
                    for chamber_id, mass_kg in form.allocations.items()
                ])
            BatchAnalysisSnapshot.objects.filter(batch=batch).delete()
            messages.success(request, "Размещение сохранено. Обновите расчёт по показаниям выбранных камер.")
        return redirect("storage:batch_detail", pk=pk)
    return render(request, "storage/placement_form.html", {"batch": batch, "form": form})
