"""Проверки суммарной оценки убыли при размещении партии по камерам."""

from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

from django.test import SimpleTestCase

from coldstore.kb import KnowledgeBase

from .placement_analysis import analyse_placements


class PlacementAnalysisTests(SimpleTestCase):
    def setUp(self):
        site = SimpleNamespace(name="Тестовый объект", timezone="Europe/Moscow", is_demo=True)
        first = SimpleNamespace(pk=1, name="Камера 1", site_id=1, site=site, cooled=True)
        second = SimpleNamespace(pk=2, name="Камера 2", site_id=1, site=site, cooled=True)
        self.batch = SimpleNamespace(
            name="Гала", variety_code="gala", chamber=first, chamber_id=first.pk,
            mass_kg=Decimal("40000.000"),
            loaded_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
            closed_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
        self.placements = [
            SimpleNamespace(chamber=first, mass_kg=Decimal("12000.000")),
            SimpleNamespace(chamber=second, mass_kg=Decimal("28000.000")),
        ]
        self.kb = KnowledgeBase.load()

    def room_report(self, room_batch, variety, norm, context, weighings):
        return {
            "chamber": room_batch.chamber.name,
            "mass_kg": float(room_batch.mass_kg),
            "loss": context["result"],
            "measurement_count": 140,
            "events_count": 1,
            "classifier_warning": "",
        }

    def test_sums_room_mass_losses_once_and_uses_whole_batch_percentage(self):
        analyse_one = Mock(side_effect=[
            {"result": {"loss_kg": 36.0, "loss_money": 1800.0, "coverage": 0.6}},
            {"result": {"loss_kg": 14.0, "loss_money": 700.0, "coverage": 0.95}},
        ])
        with patch("web.storage.placement_analysis.snapshot_data", side_effect=self.room_report):
            payload = analyse_placements(self.batch, self.placements, self.kb, analyse_one)
        self.assertEqual(payload["loss"]["loss_kg"], 50.0)
        self.assertEqual(payload["loss"]["loss_pct"], 0.125)
        self.assertEqual(payload["loss"]["loss_money"], 2500.0)
        self.assertEqual(payload["loss"]["coverage"], 0.6)
        self.assertEqual([room["chamber_id"] for room in payload["chambers"]], [1, 2])
        for request, placement in zip(analyse_one.call_args_list, self.placements):
            self.assertEqual(request.args, (self.batch, (), self.kb))
            self.assertEqual(request.kwargs, {
                "chamber": placement.chamber, "mass_kg": placement.mass_kg, "end_at": self.batch.closed_at,
            })

    def test_preserves_partial_room_results_without_reporting_total(self):
        analyse_one = Mock(side_effect=[
            {"result": {"loss_kg": 36.0}},
            {"analysis_error": "Нет показаний основного датчика."},
        ])
        with patch("web.storage.placement_analysis.snapshot_data", side_effect=self.room_report):
            payload = analyse_placements(self.batch, self.placements, self.kb, analyse_one)
        self.assertIsNone(payload["loss"])
        self.assertIn("Камера 2", payload["loss_error"])
        self.assertEqual(payload["chambers"][0]["loss"]["loss_kg"], 36.0)
        self.assertEqual(payload["chambers"][1]["loss_error"], "Нет показаний основного датчика.")

    def test_each_combination_of_rooms(self):
        for first, second in [(False, False), (False, True), (True, False), (True, True)]:
            with self.subTest(first=first, second=second):
                replies = [
                    {"result": {"loss_kg": kg, "loss_money": kg * 50, "coverage": 0.95}}
                    if ready else {"analysis_error": "Нет показаний"}
                    for ready, kg in [(first, 36), (second, 14)]
                ]
                with patch("web.storage.placement_analysis.snapshot_data", side_effect=self.room_report):
                    data = analyse_placements(self.batch, self.placements, self.kb, Mock(side_effect=replies))
                self.assertEqual([bool(x["loss"]) for x in data["chambers"]], [first, second])
                if first and second:
                    self.assertEqual(data["loss"]["loss_kg"], 50)
                else:
                    self.assertIsNone(data["loss"])
                    for i, ready in enumerate([first, second], 1):
                        self.assertEqual(f"Камера {i}" in data["loss_error"], not ready)

    def test_rejects_mass_deficit_before_calculating(self):
        self.placements[1].mass_kg -= Decimal("0.001")
        with self.assertRaisesMessage(ValueError, "Сумма масс по камерам"):
            analyse_placements(self.batch, self.placements, self.kb, Mock())

    def test_rejects_mass_mismatch_before_calculating(self):
        self.placements[1].mass_kg += Decimal("0.001")
        analyse_one = Mock()
        with self.assertRaisesMessage(ValueError, "Сумма масс по камерам"):
            analyse_placements(self.batch, self.placements, self.kb, analyse_one)
        analyse_one.assert_not_called()
