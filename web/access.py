"""Доступ к страницам технолога и администрированию."""

from functools import wraps

from django.contrib.admin import AdminSite
from django.contrib.admin.apps import AdminConfig
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied

TECHNOLOGIST = "Технолог хранения"


def is_administrator(user):
    return user.is_active and user.is_superuser and user.is_staff


def is_technologist(user):
    if not user.is_authenticated or not user.is_active:
        return False
    return is_administrator(user) or user.groups.filter(name=TECHNOLOGIST).exists()


def technologist_required(view):
    @login_required
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        if not is_technologist(request.user):
            raise PermissionDenied
        return view(request, *args, **kwargs)

    return wrapped


def role_context(request):
    if not hasattr(request, "user"):
        return {}
    return {"is_administrator": is_administrator(request.user)}


class StorageAdminSite(AdminSite):
    site_header = "Управление плодохранилищем"
    site_title = "Плодохранилище"
    index_title = "Справочники и учёт"

    def has_permission(self, request):
        return is_administrator(request.user)


class StorageAdminConfig(AdminConfig):
    default_site = "web.access.StorageAdminSite"
