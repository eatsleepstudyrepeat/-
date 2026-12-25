"""Проверки выбора сорта для яблочной версии веб-приложения."""

from django.core.exceptions import ValidationError
from django.test import SimpleTestCase

from coldstore.kb import KnowledgeBase

from .admin import BatchAdminForm
from .forms import BatchForm
from .models import Batch, Chamber, validate_variety


class AppleScopeTests(SimpleTestCase):
    def test_both_batch_forms_offer_only_apple_varieties(self):
        kb = KnowledgeBase.load()
        expected_codes = {code for code, variety in kb.varieties.items() if variety.crop == "apple"}
        self.assertIn("lobo", expected_codes)
        self.assertNotIn("carrot", expected_codes)
        for form in (BatchForm(chamber=Chamber()), BatchAdminForm()):
            with self.subTest(form=type(form).__name__):
                choices = dict(form.fields["variety_code"].choices)
                self.assertEqual(choices.keys() - {""}, expected_codes)

    def test_other_crop_code_is_rejected(self):
        validate_variety("lobo")
        with self.assertRaisesMessage(ValidationError, "Выберите сорт яблок из справочника."):
            validate_variety("carrot")

    def test_admin_correction_keeps_legacy_code_until_save(self):
        legacy = Batch(pk=1, variety_code="carrot")
        form = BatchAdminForm(instance=legacy)

        field = form.fields["variety_code"]
        self.assertIn("carrot", field.help_text)
        self.assertNotIn("carrot", dict(field.choices))
        self.assertEqual(field.clean("lobo"), "lobo")
        self.assertEqual(legacy.variety_code, "carrot")
