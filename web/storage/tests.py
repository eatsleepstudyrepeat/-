"""Проверки импорта и ограничений веб-слоя на PostgreSQL."""

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.db.models.deletion import ProtectedError
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from coldstore.quality import Flag
from web.access import TECHNOLOGIST

from .import_data import import_measurements, measurement_frame
from .models import Batch, Chamber, Measurement, Sensor, Site, Weighing


class AccessTests(TestCase):
    def test_roles_gate_direct_links(self):
        user_model = get_user_model()
        ordinary = user_model.objects.create_user(username="ordinary")
        technologist = user_model.objects.create_user(username="technologist", is_staff=True)
        technologist.groups.add(Group.objects.get(name=TECHNOLOGIST))
        administrator = user_model.objects.create_superuser(username="administrator")
        chambers = reverse("storage:chamber_list")
        admin = reverse("admin:index")

        self.assertRedirects(self.client.get(chambers), reverse("login") + "?next=/")
        self.client.force_login(ordinary)
        self.assertEqual(self.client.get(chambers).status_code, 403)
        self.client.force_login(technologist)
        self.assertContains(self.client.get(chambers), "Камеры хранения")
        self.assertEqual(self.client.get(admin).status_code, 302)
        self.assertEqual(self.client.get(reverse("admin:storage_site_changelist")).status_code, 302)
        self.client.force_login(administrator)
        self.assertEqual(self.client.get(chambers).status_code, 200)
        self.assertEqual(self.client.get(admin).status_code, 200)


class StorageTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.site = Site.objects.create(name="Плодохранилище")
        cls.chamber = Chamber.objects.create(site=cls.site, name="Камера 1")
        cls.primary = Sensor.objects.create(chamber=cls.chamber, name="Воздух", is_main=True)
        cls.secondary = Sensor.objects.create(chamber=cls.chamber, name="Контейнер")
        cls.batch = Batch.objects.create(
            chamber=cls.chamber, variety_code="lobo", name="Лобо",
            loaded_at=timezone.now() - timedelta(days=2), mass_kg=40_000, sample_initial_kg=20,
        )

    def test_import_reports_rejections_and_keeps_time_separate_by_sensor(self):
        content = (
            b"ts;t_air;t_fruit;rh\n"
            b"2025-10-01T03:00:00;1.2;;101\n"
            b"2025-10-01T03:00:00;88.0;;91\n"
            b"bad;1.5;;92\n"
            b"2025-10-01T03:01:00;1.3;;93\n"
        )
        report = import_measurements(self.primary, content)
        self.assertEqual((report["accepted"], report["rejected"], report["duplicates"]), (2, 2, 1))
        self.assertEqual((report["inserted"], report["already_stored"]), (2, 0))
        repeated = import_measurements(self.primary, content)
        self.assertEqual((repeated["inserted"], repeated["already_stored"]), (0, 2))
        self.assertEqual(import_measurements(self.secondary, content)["inserted"], 2)

        reading = self.primary.measurements.earliest("ts")
        self.assertEqual(reading.ts, datetime(2025, 10, 1, tzinfo=UTC))
        self.assertEqual((reading.t_air, reading.rh, reading.t_fruit), (1.2, 101.0, None))
        self.assertTrue(reading.quality & Flag.RH_OVER)
        self.assertEqual(Measurement.objects.count(), 4)
        same_chamber_other_sensor = self.secondary.measurements.get(ts=reading.ts)
        self.assertEqual(same_chamber_other_sensor.rh, 101.0)
        self.assertEqual(len(measurement_frame(self.primary, reading.ts, reading.ts)), 1)

    def test_import_recalculates_quality_across_file_boundaries(self):
        initial = (
            b"ts;t_air;rh\n"
            b"2025-10-01T00:00:00Z;1;92\n"
            b"2025-10-01T01:00:00Z;1;92\n"
            b"2025-10-01T02:00:00Z;1;92\n"
        )
        later = b"ts;t_air;rh\n2025-10-01T03:30:00Z;1;92\n"
        import_measurements(self.primary, initial)
        self.assertFalse(self.primary.measurements.earliest("ts").quality & Flag.STUCK_T_AIR)
        import_measurements(self.primary, later)
        self.assertTrue(all(mask & Flag.STUCK_T_AIR for mask in measurement_frame(self.primary)["quality"]))

    def test_import_rolls_back_if_quality_update_fails(self):
        initial = (
            b"ts;t_air;rh\n"
            b"2025-10-01T00:00:00Z;1;92\n"
            b"2025-10-01T01:00:00Z;1;92\n"
            b"2025-10-01T02:00:00Z;1;92\n"
        )
        later = b"ts;t_air;rh\n2025-10-01T03:30:00Z;1;92\n"
        import_measurements(self.primary, initial)
        with patch.object(Measurement.objects, "bulk_update", side_effect=RuntimeError("Ошибка записи")):
            with self.assertRaisesMessage(RuntimeError, "Ошибка записи"):
                import_measurements(self.primary, later)
        self.assertEqual(self.primary.measurements.count(), 3)
        self.assertFalse(self.primary.measurements.earliest("ts").quality & Flag.STUCK_T_AIR)

    def test_invalid_batch_and_weighing_have_readable_validation_errors(self):
        self.batch.loaded_at = timezone.now() + timedelta(days=1)
        self.batch.mass_kg = 0
        self.batch.price_per_kg = -1
        with self.assertRaises(ValidationError) as caught:
            self.batch.full_clean()
        self.assertEqual(set(caught.exception.message_dict), {"loaded_at", "mass_kg", "price_per_kg"})

        weighing = Weighing(batch=self.batch, date=self.batch.loaded_at - timedelta(days=1), sample_kg=19)
        with self.assertRaisesMessage(ValidationError, "Взвешивание не может быть раньше закладки партии."):
            weighing.full_clean()

    def test_database_guards_existing_batches_and_unique_primary_sensor(self):
        with self.assertRaises(ProtectedError):
            self.chamber.delete()
        with self.assertRaises(IntegrityError), transaction.atomic():
            Sensor.objects.create(chamber=self.chamber, name="Второй основной", is_main=True)
        self.assertTrue(Batch.objects.filter(pk=self.batch.pk).exists())
