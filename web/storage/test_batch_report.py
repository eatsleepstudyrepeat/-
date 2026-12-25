"""Проверяет сохранение расчёта партии и доступ к PDF."""

from datetime import timedelta
from io import BytesIO
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from web.access import TECHNOLOGIST

from .models import Batch, BatchAnalysisSnapshot, Chamber, Measurement, Sensor, Site, Weighing


class BatchReportTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = get_user_model().objects.create_user(username="batch-report-test")
        current_group = Group.objects.get(name=TECHNOLOGIST)
        cls.user.groups.add(current_group)
        cls.site = Site.objects.create(name="Тестовое плодохранилище")
        cls.chamber = Chamber.objects.create(site=cls.site, name="Камера 1")
        cls.sensor = Sensor.objects.create(chamber=cls.chamber, name="Термометр", is_main=True)
        start = timezone.now() - timedelta(days=2)
        cls.batch = Batch.objects.create(
            chamber=cls.chamber, name="Тестовая Гала", variety_code="gala", loaded_at=start,
            mass_kg=40_000, price_per_kg=55, sample_initial_kg=20,
        )
        Measurement.objects.bulk_create([
            Measurement(sensor=cls.sensor, ts=start + timedelta(minutes=minute),
                        t_air=0.2 + 0.01 * (minute % 10), t_fruit=0.4, rh=91 + 0.1 * (minute % 5))
            for minute in range(121)
        ])

    def test_reuses_saved_analysis_for_pdf_and_requires_role(self):
        detail = reverse("storage:batch_detail", args=[self.batch.pk])
        download = reverse("storage:batch_pdf", args=[self.batch.pk])
        self.assertEqual(self.client.get(download).status_code, 302)
        self.client.force_login(get_user_model().objects.create_user(username="report-without-role"))
        self.assertEqual(self.client.get(download).status_code, 403)
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(download).status_code, 404)

        self.assertContains(self.client.post(detail, {"action": "analyze"}), "Последний сохранённый расчёт")
        saved = BatchAnalysisSnapshot.objects.get(batch=self.batch)
        self.assertEqual(saved.payload["variety"], "Гала")
        self.assertEqual(saved.payload["measurement_count"], 121)
        self.assertIsNotNone(saved.payload["loss"])
        self.assertEqual(saved.payload["weighings"], [])
        Weighing.objects.create(
            batch=self.batch, date=self.batch.loaded_at + timedelta(minutes=100), sample_kg=19.99,
        )
        self.assertContains(self.client.get(detail), "Скачать отчёт PDF")
        with patch("web.storage.views.build_pdf", return_value=BytesIO(b"%PDF-example")) as render_pdf:
            response = self.client.get(download)
            self.assertEqual(response["Content-Type"], "application/pdf")
            self.assertIn("attachment", response["Content-Disposition"])
            self.assertEqual(b"".join(response.streaming_content), b"%PDF-example")
            self.assertEqual(render_pdf.call_args.args[0].payload["weighings"], [])

        self.assertEqual(self.client.post(detail, {"action": "analyze"}).status_code, 200)
        saved.refresh_from_db()
        self.assertEqual(len(saved.payload["weighings"]), 1)
        self.assertEqual(BatchAnalysisSnapshot.objects.filter(batch=self.batch).count(), 1)

    def test_partial_coverage_renders_for_second_room(self):
        from .models import BatchPlacement

        other = Chamber.objects.create(site=self.site, name="Камера 2")
        sensor = Sensor.objects.create(chamber=other, name="Воздух", is_main=True)
        for room in (self.chamber, other):
            BatchPlacement.objects.create(batch=self.batch, chamber=room, mass_kg=20000)
        for i in [0, 1, 2, 119, 120]:
            Measurement.objects.create(sensor=sensor, ts=self.batch.loaded_at + timedelta(minutes=i),
                                       t_air=0.1 * (i % 5), rh=92)
        self.client.force_login(self.user)
        detail = reverse("storage:batch_detail", args=[self.batch.pk])
        response = self.client.post(detail, {"action": "analyze"})
        self.assertContains(response, "расчёт потерь массы невозможен")
        self.assertContains(self.client.get(detail), "расчёт потерь массы невозможен")
        self.assertIsNone(BatchAnalysisSnapshot.objects.get(batch=self.batch).payload["loss"])

    def test_no_humidity_cannot_confirm_compliance(self):
        Measurement.objects.filter(sensor=self.sensor).update(rh=None)
        self.client.force_login(self.user)
        page = self.client.post(reverse("storage:batch_detail", args=[self.batch.pk]), {"action": "analyze"})
        self.assertContains(page, "Недостаточно достоверных показаний влажности")
        self.assertIsNone(BatchAnalysisSnapshot.objects.get(batch=self.batch).payload["loss"])

    def test_dry_air_is_a_warning_on_chamber_list(self):
        Measurement.objects.filter(sensor=self.sensor).update(rh=70)
        self.client.force_login(self.user)
        page = self.client.post(reverse("storage:batch_detail", args=[self.batch.pk]), {"action": "analyze"})
        self.assertContains(page, "Влажность ниже допустимой")
        self.assertContains(self.client.get(reverse("storage:chamber_list")), "Влажность ниже допустимой")

    def test_export_and_logout(self):
        self.client.force_login(self.user)
        path = reverse("storage:measurement_export", args=[self.chamber.pk])
        response = self.client.get(path, {"sensor": self.sensor.pk})
        rows = b"".join(response.streaming_content).decode("utf-8-sig").splitlines()
        self.assertEqual(len(rows), 122)
        self.assertIn("quality", rows[0])
        self.client.post(reverse("logout"))
        self.assertEqual(self.client.get(path).status_code, 302)
