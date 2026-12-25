"""Проверка распределения массы партии между камерами одного объекта."""

from decimal import Decimal

from django import forms
from django.utils.formats import number_format


class BatchPlacementsForm(forms.Form):
    def __init__(self, *args, batch, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch = batch
        self.current = {row.chamber_id: row.mass_kg for row in batch.camera_allocations()}
        rooms = list(batch.chamber.site.chambers.order_by("name", "pk"))
        rooms.sort(key=lambda chamber: chamber.pk != batch.chamber_id)
        self.chambers = {f"mass_{chamber.pk}": chamber for chamber in rooms}
        for field_name, chamber in self.chambers.items():
            primary = chamber.pk == batch.chamber_id
            self.fields[field_name] = forms.DecimalField(
                label=chamber.name,
                help_text="Камера закладки" if primary else "",
                required=primary,
                min_value=Decimal("0.001"),
                max_digits=14,
                decimal_places=3,
                initial=self.current.get(chamber.pk),
            )

    def clean(self):
        cleaned = super().clean()
        if any(name.startswith("mass_") and name not in self.fields for name in self.data):
            raise forms.ValidationError("Для размещения доступны камеры текущего объекта.")
        if hasattr(self.data, "getlist") and any(len(self.data.getlist(name)) > 1 for name in self.fields):
            raise forms.ValidationError("Укажите по одной массе для каждой камеры.")
        if self.errors:
            return cleaned
        self.allocations = {
            chamber.pk: cleaned[field_name]
            for field_name, chamber in self.chambers.items()
            if cleaned[field_name] is not None
        }
        total = sum(self.allocations.values(), Decimal("0"))
        if total != self.batch.mass_kg:
            raise forms.ValidationError(
                "Сумма по камерам %(total)s кг. Укажите распределение всей массы партии %(expected)s кг.",
                params={
                    "total": number_format(total, decimal_pos=3, force_grouping=True),
                    "expected": number_format(self.batch.mass_kg, decimal_pos=3, force_grouping=True),
                },
            )
        return cleaned
