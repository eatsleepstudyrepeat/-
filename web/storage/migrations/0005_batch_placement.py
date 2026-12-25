from decimal import Decimal

import django.core.validators
import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("storage", "0004_site_is_archived")]

    operations = [
        migrations.CreateModel(
            name="BatchPlacement",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                (
                    "mass_kg",
                    models.DecimalField(
                        decimal_places=3, max_digits=14, verbose_name="Масса в камере, кг",
                        validators=[django.core.validators.MinValueValidator(Decimal("0.001"))],
                    ),
                ),
                (
                    "batch",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE, related_name="placements",
                        to="storage.batch", verbose_name="Партия",
                    ),
                ),
                (
                    "chamber",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.PROTECT, related_name="batch_placements",
                        to="storage.chamber", verbose_name="Камера",
                    ),
                ),
            ],
            options={
                "ordering": ("chamber__name", "chamber_id"),
                "verbose_name": "размещение партии",
                "verbose_name_plural": "размещения партий",
                "constraints": [
                    models.UniqueConstraint(fields=("batch", "chamber"), name="storage_unique_batch_placement"),
                    models.CheckConstraint(condition=models.Q(mass_kg__gt=0), name="storage_positive_placement_mass"),
                ],
            },
        ),
    ]
