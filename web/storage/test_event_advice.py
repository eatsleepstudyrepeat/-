"""Проверка действий технолога по классификации событий."""

import pandas as pd
from django.test import SimpleTestCase

from coldstore.events import Event
from coldstore.kb import KnowledgeBase

from .event_advice import event_alerts


def episode(kind, review=""):
    start = pd.Timestamp("2025-11-10T08:00:00Z")
    return Event(kind, start, start + pd.Timedelta(hours=4), 0.92, review=review)


class EventAdviceTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.kb = KnowledgeBase.load()

    def test_routine_events_have_no_alarm(self):
        events = [episode("defrost"), episode("door"), episode("ventilation"), episode("other")]
        self.assertEqual(event_alerts(self.kb, events), [])

    def test_failure_and_outage_have_distinct_rules_and_actions(self):
        failure, outage = event_alerts(self.kb, [episode("cooling_failure"), episode("power_outage")])
        self.assertEqual((failure.alarm.rule_id, failure.alarm.level), ("A40", "critical"))
        self.assertIn("контрольный образец", failure.action)
        self.assertEqual((outage.alarm.rule_id, outage.alarm.level), ("A41", "critical"))
        self.assertIn("питания и связи", outage.action)

    def test_ambiguous_failure_calls_for_confirmation(self):
        reason = "после смены уставки"
        alerts = event_alerts(self.kb, [episode("cooling_failure", reason), episode("power_outage", reason)])
        self.assertEqual(len(alerts), 2)
        for alert in alerts:
            self.assertEqual((alert.alarm.rule_id, alert.alarm.level), ("A42", "warning"))
            self.assertIn(reason, alert.alarm.text)
            self.assertIn("Сверьте показания", alert.action)
