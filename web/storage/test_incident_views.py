"""Переход от сохранённого события к измерениям и импорт из карточки партии."""

from datetime import UTC, datetime, timedelta

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from web.access import TECHNOLOGIST

from .models import Batch, BatchAnalysisSnapshot, Chamber, Measurement, Sensor, Site


class IncidentViewTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.operator = get_user_model().objects.create_user(username="incident-operator")
        cls.operator.groups.add(Group.objects.get(name=TECHNOLOGIST))
        site = Site.objects.create(name="Камеры с событиями")
        cls.chamber = Chamber.objects.create(site=site, name="Камера с Галою")
        cls.sensor = Sensor.objects.create(chamber=cls.chamber, name="Основной", is_main=True)
        cls.secondary = Sensor.objects.create(chamber=cls.chamber, name="Дополнительный")
        cls.start = datetime(2025, 1, 4, tzinfo=UTC)
        cls.finish = cls.start + timedelta(hours=2)
        cls.batch = Batch.objects.create(chamber=cls.chamber, name="Гала", variety_code="gala",
                                         loaded_at=cls.start, closed_at=cls.finish, mass_kg=40000)
        Measurement.objects.bulk_create([
            Measurement(sensor=cls.sensor, ts=cls.start + timedelta(minutes=minute), t_air=1, rh=92)
            for minute in range(0, 121, 10)
        ])
        BatchAnalysisSnapshot.objects.create(batch=cls.batch, payload={
            "sensor_id": cls.sensor.pk,
            "timeline": [{"kind": "cooling_failure", "title": "Признаки отказа охлаждения",
                          "start": (cls.start + timedelta(minutes=30)).isoformat(),
                          "end": (cls.start + timedelta(minutes=90)).isoformat(), "level": "critical",
                          "text": "Признаки сбоя", "action": "Сверьте журнал установки",
                          "rule": "A40", "confidence": 92}],
        })

    def setUp(self):
        self.client.force_login(self.operator)

    def test_saved_event_links_to_chart_with_its_interval(self):
        detail = reverse("storage:batch_detail", args=[self.batch.pk])
        chamber = reverse("storage:chamber_detail", args=[self.chamber.pk])
        chart = f"{chamber}?batch={self.batch.pk}&episode=1#charts"
        for url in (detail, chamber):
            response = self.client.get(url)
            self.assertContains(response, "Сверьте журнал установки")
            self.assertEqual(response.context["incident_warnings"][0]["graph_url"], chart)
        response = self.client.get(chamber, {"batch": self.batch.pk, "episode": 1})
        self.assertContains(response, "Цветом выделен интервал события")
        self.assertIsNotNone(response.context["temperature_chart"]["highlight"])
        self.assertEqual(response.context["start"], self.start)
        self.assertEqual(response.context["end"], self.finish)
        self.assertEqual(self.client.get(chamber, {"batch": self.batch.pk, "episode": 2}).status_code, 404)

    def test_upload_from_batch_uses_its_primary_sensor(self):
        url = reverse("storage:measurement_import", args=[self.chamber.pk])
        contents = b"ts;t_air;rh\n2025-01-04T00:01:00Z;0.9;92\n"
        for sensor, valid in ((self.secondary, False), (self.sensor, True)):
            response = self.client.post(url, {
                "batch": self.batch.pk, "sensor": sensor.pk,
                "file": SimpleUploadedFile("readings.csv", contents),
            })
            self.assertEqual(response.context["report"] is not None, valid)
        self.assertContains(response, "Вернуться к партии")
        self.assertFalse(self.secondary.measurements.exists())
        self.assertEqual(self.sensor.measurements.count(), 14)

    def test_archived_site_disappears_from_lists_and_direct_links(self):
        Site.objects.filter(pk=self.chamber.site_id).update(is_archived=True)
        self.assertNotContains(self.client.get(reverse("storage:chamber_list")), self.chamber.name)
        self.assertNotContains(self.client.get(reverse("storage:batch_list")), self.batch.name)
        for route, pk in (("chamber_detail", self.chamber.pk), ("measurement_import", self.chamber.pk),
                          ("batch_detail", self.batch.pk), ("batch_pdf", self.batch.pk)):
            url = reverse(f"storage:{route}", args=[pk])
            self.assertEqual(self.client.get(url).status_code, 404)
