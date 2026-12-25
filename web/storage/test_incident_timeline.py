"""Проверяет сохранение интервалов и чтение прежних отчётов."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

from django.test import SimpleTestCase

from coldstore.advice.regime import Violation
from coldstore.events import Event
from coldstore.kb import Output

from .event_advice import EventAlert
from .chamber_events import browse_events
from .demo_labels import compare_scenario
from .incident_timeline import build_timeline, read_timeline, visible_chain


class IncidentTimelineTests(SimpleTestCase):
    def test_unclassified_humidity_event_reports_valid_measurement_without_claiming_cause(self):
        start = pd.Timestamp("2026-06-22T08:00:00Z")
        end = start + pd.Timedelta(hours=2)
        frame = pd.DataFrame({
            "ts": [start, start + pd.Timedelta(hours=1), end],
            "rh": [93.0, 81.5, -12.0],
            "quality": [0, 0, 2],
        })
        event = Event("other", start, end, .96, trigger="rh_low")
        finding = SimpleNamespace(findings=[], condensation=[])
        result = SimpleNamespace(events=[event], conclusion=finding)
        (row,) = build_timeline(result, [], frame)
        self.assertEqual(row["title"], "Понижение влажности воздуха")
        self.assertEqual(row["kind"], "unclassified")
        self.assertEqual(row["level"], "review")
        self.assertEqual(row["observation_detail"], "Минимум за интервал — 81,5 %.")
        self.assertEqual(row["text"], "Причина не установлена.")
        self.assertIsNone(row["confidence"])

        frame["rh"] = [81.5, 93.0, -12.0]
        (row,) = build_timeline(result, [], frame)
        self.assertEqual(row["title"], "Отклонение влажности воздуха")

    def test_saved_ambiguous_failures_keep_prediction_out_of_specific_alarm_filter(self):
        start = "2026-06-22T08:00:00+00:00"
        end = "2026-06-22T14:00:00+00:00"
        payload = {"timeline": [
            dict(kind="power_outage", level="warning", rule="A42", title="Сбой", start=start, end=end),
            dict(kind="ventilation", level="info", text="низкая уверенность модели",
                 title="Проветривание", start=start, end=end),
        ]}
        timeline = read_timeline(payload)
        self.assertEqual(timeline[0]["model_kind"], "power_outage")
        self.assertEqual(timeline[0]["kind"], "possible_failure")
        self.assertEqual(timeline[1]["level"], "review")
        self.assertEqual(payload["timeline"][0]["kind"], "power_outage")
        page = browse_events(timeline, {}, batch=None, sensor=None, days=7)
        self.assertEqual((page["attention"], page["review"], page["routine"]), (1, 1, 0))
        self.assertEqual(page["items"], [timeline[0]])
        page = browse_events(timeline, {"event_level": "review"}, batch=None, sensor=None, days=7)
        self.assertEqual(page["items"], [timeline[1]])

    def test_scenario_comparison_preserves_predictions_and_excludes_touching_edges(self):
        start = "2026-06-22T08:00:00+00:00"
        end = "2026-06-22T14:00:00+00:00"
        row = dict(kind="defrost", level="info", start=start, end=end)
        compare_scenario([row], None)
        self.assertNotIn("reference", row)
        label = dict(kind="defrost", start=end, end="2026-06-22T15:00:00+00:00")
        compare_scenario([row], [label])
        self.assertEqual(row["level"], "review")
        self.assertIn("в это время нет", row["reference"])
        outage = dict(kind="possible_failure", level="warning", start=start, end=end)
        compare_scenario([outage], [dict(kind="power_outage", start=start, end=end)])
        self.assertIn("Интервал в учебном сценарии", outage["reference"])
        self.assertEqual((outage["kind"], outage["level"]), ("possible_failure", "warning"))
        wet = dict(kind="condensation", level="warning", start=start, end=end)
        compare_scenario([wet], [])
        self.assertNotIn("reference", wet)

    def test_keeps_classified_alerts_and_measured_wet_intervals(self):
        start = datetime(2025, 10, 11, 12, 29, tzinfo=timezone.utc)
        end = start + timedelta(hours=2)
        failure = Event("cooling_failure", start, end, 0.86)
        door = Event("door", start, end, 0.98)
        wet = Violation("condensation", end, end + timedelta(hours=1), 1, 0.5, 0.3)
        finding = Output("finding", "condensation", "Конденсация", "warning", "C23")
        conclusion = SimpleNamespace(findings=[finding], condensation=[wet])
        result = SimpleNamespace(events=[failure, door], conclusion=conclusion)
        alert = EventAlert(failure, Output("alarm", "cooling_failure", "Сбой", "critical", "A40"),
                           "Проверьте установку.")

        saved = json.loads(json.dumps({"timeline": build_timeline(result, [alert])}))
        condensation, cooling = read_timeline(saved)
        self.assertEqual(condensation["title"], "Риск конденсации")
        self.assertEqual((condensation["start"], condensation["end"]), (wet.start, wet.end))
        self.assertEqual(condensation["rule"], "C23")
        self.assertIsNone(condensation["confidence"])
        self.assertEqual((cooling["start"], cooling["end"]), (start, end))
        self.assertEqual(cooling["rule"], "A40")
        self.assertEqual(cooling["action"], alert.action)
        self.assertEqual(cooling["confidence"], 86)

    def test_legacy_alert_preserves_known_time_without_inventing_end(self):
        payload = {
            "timezone": "Europe/Moscow",
            "alerts": [{"time": "11.10.2025 15:29", "rule": "A42", "text": "Сбой",
                        "action": "Сверьте показания с журналом."}],
        }

        (item,) = read_timeline(payload)
        self.assertEqual(item["start"], datetime(2025, 10, 11, 12, 29, tzinfo=timezone.utc))
        self.assertIsNone(item["end"])
        self.assertEqual(item["kind"], "possible_failure")
        self.assertEqual(item["level"], "warning")

    def test_keeps_condensation_finding_without_retired_classifier_label(self):
        finding = "1. Правило C23 «Конденсация влаги на плодах»."
        inferred_cause = "2. Правило C23b «Причина конденсации»: событие «открытие двери»."

        self.assertEqual(visible_chain([finding, inferred_cause]), [finding])
