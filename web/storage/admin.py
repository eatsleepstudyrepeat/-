"""Страницы справочников и просмотра измерений в админке."""

from django import forms
from django.contrib import admin

from .apple_kb import apple_variety_choices
from .models import Batch, Chamber, Measurement, Sensor, Site, Weighing


@admin.register(Site)
class SiteAdmin(admin.ModelAdmin):
    list_display = ("name", "timezone", "is_demo", "is_archived")
    list_filter = ("is_archived", "is_demo")
    search_fields = ("name",)
    readonly_fields = ("is_demo",)
    exclude = ("latitude", "longitude")


class SensorInline(admin.TabularInline):
    model = Sensor
    extra = 1
    max_num = 1
    can_delete = False

    def get_formset(self, request, obj=None, **kwargs):
        kwargs["validate_max"] = True
        return super().get_formset(request, obj, **kwargs)


@admin.register(Chamber)
class ChamberAdmin(admin.ModelAdmin):
    list_display = ("name", "site", "capacity_t", "controlled_atmosphere")
    list_filter = ("site", "controlled_atmosphere")
    search_fields = ("name", "site__name")
    list_select_related = ("site",)

    def get_inlines(self, request, obj=None):
        return (SensorInline,) if obj is None else ()


@admin.register(Sensor)
class SensorAdmin(admin.ModelAdmin):
    list_display = ("name", "chamber", "position", "is_main")
    list_filter = ("chamber", "is_main")
    search_fields = ("name", "chamber__name", "position")
    list_select_related = ("chamber__site",)


class BatchAdminForm(forms.ModelForm):
    variety_code = forms.ChoiceField(label="Сорт яблок")

    class Meta:
        model = Batch
        fields = "__all__"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        field = self.fields["variety_code"]
        field.choices = apple_variety_choices()
        if self.instance.pk and self.instance.variety_code not in dict(field.choices):
            field.help_text = (
                f"В старой карточке указан код «{self.instance.variety_code}». "
                "Если это партия яблок, выберите правильный сорт перед сохранением."
            )


@admin.register(Batch)
class BatchAdmin(admin.ModelAdmin):
    form = BatchAdminForm
    list_display = ("name", "variety_code", "chamber", "loaded_at", "mass_kg", "closed_at")
    list_filter = ("chamber", "loaded_at")
    search_fields = ("name", "chamber__name", "variety_code")
    list_select_related = ("chamber__site",)


@admin.register(Weighing)
class WeighingAdmin(admin.ModelAdmin):
    list_display = ("batch", "date", "sample_kg")
    list_select_related = ("batch",)


class ReadingsAdmin(admin.ModelAdmin):
    """Просмотр показаний, записанных через сбор данных."""

    show_full_result_count = False
    ordering = ("-ts",)

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(Measurement)
class MeasurementAdmin(ReadingsAdmin):
    list_display = ("ts", "sensor", "t_air", "t_fruit", "rh", "dew_point", "quality")
    list_filter = ("sensor",)
    list_select_related = ("sensor__chamber__site",)


