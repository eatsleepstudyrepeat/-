"""Адреса рабочих страниц технолога."""

from django.urls import path

from . import placement_views, views

app_name = "storage"

urlpatterns = [
    path("", views.chamber_list, name="chamber_list"),
    path("help/", views.help_page, name="help"),
    path("chambers/<int:pk>/", views.chamber_detail, name="chamber_detail"),
    path("chambers/<int:pk>/import/", views.measurement_import, name="measurement_import"),
    path("chambers/<int:pk>/measurements.csv", views.measurement_export, name="measurement_export"),
    path("chambers/<int:pk>/batches/add/", views.batch_create, name="batch_create"),
    path("batches/", views.batch_list, name="batch_list"),
    path("batches/<int:pk>/", views.batch_detail, name="batch_detail"),
    path("batches/<int:pk>/cameras/", placement_views.edit_placements, name="batch_placements"),
    path("batches/<int:pk>/report.pdf", views.batch_pdf, name="batch_pdf"),
]
