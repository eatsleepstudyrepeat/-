"""Справочники, партии и показания отдельных датчиков."""

from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from django.core.exceptions import ObjectDoesNotExist, ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.utils import timezone

from .apple_kb import apple_varieties


def validate_timezone(value):
    """Проверяет название часового пояса объекта."""
    try:
        ZoneInfo(value)
    except (ValueError, ZoneInfoNotFoundError):
        raise ValidationError("Укажите часовой пояс в формате Europe/Moscow.") from None


def validate_loaded_at(value):
    """Проверяет дату и время закладки."""
    if timezone.is_naive(value):
        value = timezone.make_aware(value)
    if value > timezone.now():
        raise ValidationError("Дата закладки не может быть позже текущей даты.")


def validate_variety(value):
    """Проверяет, что код обозначает сорт яблок из базы знаний."""
    if value not in apple_varieties():
        raise ValidationError("Выберите сорт яблок из справочника.")


class Site(models.Model):
    name = models.CharField("Название", max_length=120, unique=True)
    latitude = models.FloatField("Широта", null=True, blank=True,
                                 validators=[MinValueValidator(-90), MaxValueValidator(90)])
    longitude = models.FloatField("Долгота", null=True, blank=True,
                                  validators=[MinValueValidator(-180), MaxValueValidator(180)])
    timezone = models.CharField("Часовой пояс", max_length=64, default="Europe/Moscow",
                                validators=[validate_timezone])
    is_demo = models.BooleanField("Демонстрационный объект", default=False)
    is_archived = models.BooleanField("Архивный объект", default=False)

    class Meta:
        ordering = ("name",)
        verbose_name = "объект хранения"
        verbose_name_plural = "объекты хранения"

    def __str__(self):
        return self.name


class Chamber(models.Model):
    site = models.ForeignKey(Site, on_delete=models.PROTECT, related_name="chambers",
                             verbose_name="Объект хранения")
    name = models.CharField("Название", max_length=120)
    capacity_t = models.DecimalField("Вместимость, т", max_digits=9, decimal_places=3, null=True, blank=True,
                                     validators=[MinValueValidator(Decimal("0.001"))])
    cooled = models.BooleanField("С охлаждением", default=True)
    controlled_atmosphere = models.BooleanField("Регулируемая газовая среда", default=False)

    class Meta:
        ordering = ("name",)
        verbose_name = "камера"
        verbose_name_plural = "камеры"
        constraints = [
            models.UniqueConstraint(fields=("site", "name"), name="storage_unique_chamber_name"),
        ]

    def __str__(self):
        return f"{self.site} / {self.name}"


class Sensor(models.Model):
    chamber = models.ForeignKey(Chamber, on_delete=models.CASCADE, related_name="sensors",
                                verbose_name="Камера")
    name = models.CharField("Обозначение датчика", max_length=120)
    position = models.CharField("Место установки", max_length=120, blank=True)
    is_main = models.BooleanField("Основной датчик", default=False)

    class Meta:
        ordering = ("name",)
        verbose_name = "датчик"
        verbose_name_plural = "датчики"
        constraints = [
            models.UniqueConstraint(fields=("chamber", "name"), name="storage_unique_sensor_name"),
            models.UniqueConstraint(
                fields=("chamber",), condition=models.Q(is_main=True), name="storage_unique_main_sensor",
                violation_error_message="В камере уже есть основной датчик.",
            ),
        ]

    def __str__(self):
        return f"{self.chamber} / {self.name}"


class Batch(models.Model):
    chamber = models.ForeignKey(Chamber, on_delete=models.PROTECT, related_name="batches",
                                verbose_name="Камера")
    variety_code = models.CharField("Сорт", max_length=80, validators=[validate_variety])
    name = models.CharField("Название", max_length=140)
    loaded_at = models.DateTimeField("Дата и время закладки", validators=[validate_loaded_at])
    mass_kg = models.DecimalField("Масса при закладке, кг", max_digits=14, decimal_places=3,
                                  validators=[MinValueValidator(Decimal("0.001"))])
    price_per_kg = models.DecimalField("Цена за кг, руб.", max_digits=12, decimal_places=2, default=0,
                                       validators=[MinValueValidator(Decimal("0"))])
    sample_initial_kg = models.DecimalField(
        "Начальная масса контрольного образца, кг", max_digits=12, decimal_places=3, null=True, blank=True,
        validators=[MinValueValidator(Decimal("0.001"))],
    )
    closed_at = models.DateTimeField("Дата и время завершения хранения", null=True, blank=True)

    class Meta:
        ordering = ("-loaded_at",)
        verbose_name = "партия"
        verbose_name_plural = "партии"
        constraints = [
            models.CheckConstraint(condition=models.Q(mass_kg__gt=0), name="storage_positive_batch_mass"),
            models.CheckConstraint(condition=models.Q(price_per_kg__gte=0), name="storage_nonnegative_price"),
            models.CheckConstraint(
                condition=models.Q(sample_initial_kg__isnull=True) | models.Q(sample_initial_kg__gt=0),
                name="storage_positive_initial_sample",
            ),
            models.CheckConstraint(
                condition=models.Q(closed_at__isnull=True) | models.Q(closed_at__gte=models.F("loaded_at")),
                name="storage_batch_date_order",
                violation_error_message="Дата завершения хранения не может быть раньше даты закладки.",
            ),
        ]

    def __str__(self):
        return self.name

    def camera_allocations(self):
        """Возвращает распределение массы, включая старые партии в одной камере."""
        placements = list(self.placements.all()) if self.pk else []
        if placements:
            return sorted(placements, key=lambda row: row.chamber_id != self.chamber_id)
        return [BatchPlacement(batch=self, chamber=self.chamber, mass_kg=self.mass_kg)]

    def clean(self):
        super().clean()
        if not self.pk:
            return
        allocations = dict(self.placements.values_list("chamber_id", "mass_kg"))
        if allocations and (self.chamber_id not in allocations or self.mass_kg != sum(allocations.values())):
            raise ValidationError(
                "Камера закладки и масса партии должны соответствовать распределению по камерам."
            )


class BatchPlacement(models.Model):
    """Масса части партии, размещённой в одной камере."""

    batch = models.ForeignKey(Batch, on_delete=models.CASCADE, related_name="placements", verbose_name="Партия")
    chamber = models.ForeignKey(Chamber, on_delete=models.PROTECT, related_name="batch_placements",
                                verbose_name="Камера")
    mass_kg = models.DecimalField("Масса в камере, кг", max_digits=14, decimal_places=3,
                                  validators=[MinValueValidator(Decimal("0.001"))])

    class Meta:
        ordering = ("chamber__name", "chamber_id")
        verbose_name = "размещение партии"
        verbose_name_plural = "размещения партий"
        constraints = [
            models.UniqueConstraint(fields=("batch", "chamber"), name="storage_unique_batch_placement"),
            models.CheckConstraint(condition=models.Q(mass_kg__gt=0), name="storage_positive_placement_mass"),
        ]

    def clean(self):
        super().clean()
        if not self.batch_id or not self.chamber_id:
            return
        try:
            chamber = self.chamber
            batch_chamber = self.batch.chamber
        except ObjectDoesNotExist:
            return
        if chamber.site_id != batch_chamber.site_id or chamber.site.is_archived:
            raise ValidationError({"chamber": "Выберите камеру на том же действующем объекте хранения."})

    def __str__(self):
        return f"{self.batch} / {self.chamber.name}"


class Weighing(models.Model):
    batch = models.ForeignKey(Batch, on_delete=models.CASCADE, related_name="weighings", verbose_name="Партия")
    date = models.DateTimeField("Дата и время взвешивания")
    sample_kg = models.DecimalField("Масса контрольного образца, кг", max_digits=12, decimal_places=3,
                                    validators=[MinValueValidator(Decimal("0.001"))])

    class Meta:
        ordering = ("date",)
        verbose_name = "контрольное взвешивание"
        verbose_name_plural = "контрольные взвешивания"
        constraints = [
            models.CheckConstraint(condition=models.Q(sample_kg__gt=0), name="storage_positive_weighing"),
            models.UniqueConstraint(fields=("batch", "date"), name="storage_unique_weighing_time"),
        ]

    def clean(self):
        super().clean()
        if not self.batch_id:
            return
        if self.batch.sample_initial_kg is None:
            raise ValidationError("Сначала укажите начальную массу контрольного образца в карточке партии.")
        if isinstance(self.date, datetime):
            date = timezone.make_aware(self.date) if timezone.is_naive(self.date) else self.date
            if date < self.batch.loaded_at:
                raise ValidationError({"date": "Взвешивание не может быть раньше закладки партии."})
            if self.batch.closed_at and date > self.batch.closed_at:
                raise ValidationError({"date": "Взвешивание не может быть позже завершения хранения."})

    def __str__(self):
        return f"{self.batch} / {self.sample_kg} кг"


class Measurement(models.Model):
    """Сырое показание датчика и битовая маска достоверности ядра."""

    sensor = models.ForeignKey(Sensor, on_delete=models.CASCADE, related_name="measurements",
                               verbose_name="Датчик")
    ts = models.DateTimeField("Время измерения")
    t_air = models.FloatField("Температура воздуха, °C", null=True, blank=True)
    t_fruit = models.FloatField("Температура поверхности плодов, °C", null=True, blank=True)
    rh = models.FloatField("Относительная влажность, %", null=True, blank=True)
    dew_point = models.FloatField("Точка росы, °C", null=True, blank=True)
    quality = models.PositiveSmallIntegerField("Флаги достоверности", default=0)

    class Meta:
        verbose_name = "измерение"
        verbose_name_plural = "измерения"
        constraints = [
            models.UniqueConstraint(fields=("sensor", "ts"), name="storage_unique_measurement_time"),
        ]

    def __str__(self):
        return f"{self.sensor} / {self.ts}"


class WeatherReading(models.Model):
    site = models.ForeignKey(Site, on_delete=models.CASCADE, related_name="weather_readings",
                             verbose_name="Объект хранения")
    ts = models.DateTimeField("Время измерения")
    t_air = models.FloatField("Наружная температура, °C", null=True, blank=True)
    rh = models.FloatField("Наружная влажность, %", null=True, blank=True)
    dew_point = models.FloatField("Точка росы, °C", null=True, blank=True)
    is_forecast = models.BooleanField("Прогноз", default=False)

    class Meta:
        verbose_name = "показание погоды"
        verbose_name_plural = "показания погоды"
        constraints = [
            models.UniqueConstraint(fields=("site", "ts"), name="storage_unique_weather_time"),
        ]

    def __str__(self):
        return f"{self.site} / {self.ts}"


class BatchAnalysisSnapshot(models.Model):
    """Последний расчёт по партии на момент запроса технолога."""

    batch = models.OneToOneField(
        Batch, on_delete=models.CASCADE, related_name="analysis_snapshot", verbose_name="Партия",
    )
    calculated_at = models.DateTimeField("Время расчёта", auto_now=True)
    payload = models.JSONField("Результат расчёта")

    class Meta:
        verbose_name = "сохранённый расчёт"
        verbose_name_plural = "сохранённые расчёты"
