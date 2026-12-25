"""Справочники и показания плодохранилища."""

from django.apps import AppConfig


class StorageConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "web.storage"
    verbose_name = "Плодохранилище"
