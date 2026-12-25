"""Формы загрузки журнала, партии и контрольного взвешивания."""

from django import forms
from django.core.exceptions import ValidationError
from django.core.validators import FileExtensionValidator
from django.utils import timezone

from .apple_kb import apple_variety_choices
from .models import Batch, Weighing

DATETIME_INPUT_FORMAT = "%Y-%m-%dT%H:%M"


def local_datetime_widget():
    return forms.DateTimeInput(format=DATETIME_INPUT_FORMAT, attrs={"type": "datetime-local", "step": 60})


class ImportMeasurementsForm(forms.Form):
    sensor = forms.ModelChoiceField(label="Датчик", queryset=None)
    file = forms.FileField(
        label="Файл измерений",
        validators=[FileExtensionValidator(["csv", "txt"], message="Выберите файл CSV или TXT.")],
        help_text="Файл в UTF-8. Загрузите показания одного датчика.",
        widget=forms.ClearableFileInput(attrs={"accept": ".csv,.txt"}),
    )

    def __init__(self, *args, chamber, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["sensor"].queryset = chamber.sensors.order_by("-is_main", "name", "pk")

    def clean_file(self):
        upload = self.cleaned_data["file"]
        if upload.size > 64 * 1024 * 1024:
            raise ValidationError("Размер файла должен быть не больше 64 МБ.")
        return upload


class BatchForm(forms.ModelForm):
    variety_code = forms.ChoiceField(label="Сорт яблок")

    class Meta:
        model = Batch
        fields = ("name", "variety_code", "loaded_at", "mass_kg", "price_per_kg", "sample_initial_kg", "closed_at")
        widgets = {"loaded_at": local_datetime_widget(), "closed_at": local_datetime_widget()}

    def __init__(self, *args, chamber, **kwargs):
        super().__init__(*args, **kwargs)
        self.instance.chamber = chamber
        self.fields["variety_code"].choices = apple_variety_choices()
        self.fields["loaded_at"].initial = timezone.now


class WeighingForm(forms.ModelForm):
    class Meta:
        model = Weighing
        fields = ("date", "sample_kg")
        widgets = {"date": local_datetime_widget()}

    def __init__(self, *args, batch, **kwargs):
        super().__init__(*args, **kwargs)
        self.instance.batch = batch
        self.fields["date"].initial = min(timezone.now(), batch.closed_at) if batch.closed_at else timezone.now

    def clean_date(self):
        moment = self.cleaned_data["date"]
        batch = self.instance.batch
        if batch.weighings.filter(date=moment).exists():
            raise ValidationError("Для этого времени взвешивание уже записано.")
        return moment
