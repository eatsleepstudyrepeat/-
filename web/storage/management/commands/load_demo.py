"""Загрузка синтетического набора из scripts/make_demo_dataset.py."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError
from django.db import IntegrityError, transaction
from django.utils import timezone

from coldstore import drivers
from coldstore.kb import KnowledgeBaseError

from ...apple_kb import apple_varieties
from ...import_data import save_measurements
from ...models import Batch, Chamber, Sensor, Site, Weighing


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[4] / "demo"
INPUT_FILES = ("batch.json", "chamber_1.csv")


def read_date(value):
    date = datetime.fromisoformat(value)
    if timezone.is_naive(date):
        raise ValueError("В batch.json время должно содержать часовой пояс.")
    return date


def read_series(content, tz):
    return drivers.create("csv_file", {"content": content, "tz": tz}).fetch().frame


def demo_label(name, inputs):
    digest = hashlib.sha256(b"".join(hashlib.sha256(data).digest() for data in inputs)).hexdigest()[:12]
    return f"{name[:105]} [{digest}]"


def existing_demo_label(directory, name, inputs):
    """Переиспользует метку демо из предыдущей версии, если оно уже в базе."""
    try:
        legacy_content = (directory / "weather.csv").read_bytes()
    except OSError:
        return None
    label = demo_label(name, [*inputs, legacy_content])
    return label if Site.objects.filter(name=label, is_demo=True).exists() else None


@transaction.atomic
def store_demo(label, metadata, chamber_frame):
    site_info = metadata["site"]
    site, site_created = Site.objects.get_or_create(
        name=label,
        defaults={
            "timezone": site_info["timezone"],
            "is_demo": True,
        },
    )
    if site_created:
        site.full_clean()
    site = Site.objects.select_for_update().get(pk=site.pk)
    if not site.is_demo:
        raise CommandError(f'Имя «{site.name}» уже занято рабочим объектом.')

    chamber, _ = Chamber.objects.get_or_create(site=site, name="Камера 1")
    sensor, _ = Sensor.objects.get_or_create(
        chamber=chamber, name="Демо-регистратор", defaults={"is_main": True}
    )

    loaded_at = read_date(metadata["start"])
    weighings = [(read_date(item["date"]), item) for item in metadata["weighings"]]
    initial_masses = {item["sample_initial_kg"] for _, item in weighings}
    if len(initial_masses) > 1:
        raise CommandError("В demo/batch.json ожидаются взвешивания одного контрольного образца.")
    last_measurement = chamber_frame["ts"].iloc[-1].to_pydatetime()
    closed_at = max([last_measurement, *(date for date, _ in weighings)])
    if any(date < loaded_at for date, _ in weighings):
        raise CommandError("Демо-взвешивание не может быть раньше даты закладки.")

    batch, batch_created = Batch.objects.get_or_create(
        chamber=chamber,
        name=metadata["name"],
        loaded_at=loaded_at,
        defaults={
            "variety_code": metadata["variety"],
            "mass_kg": metadata["mass_kg"],
            "price_per_kg": metadata["price_per_kg"],
            "sample_initial_kg": next(iter(initial_masses), None),
            "closed_at": closed_at,
        },
    )
    if batch_created:
        batch.full_clean()
    Weighing.objects.bulk_create(
        [Weighing(batch=batch, date=date, sample_kg=item["sample_kg"]) for date, item in weighings],
        ignore_conflicts=True,
    )
    return save_measurements(sensor, chamber_frame)


class Command(BaseCommand):
    help = "Загружает синтетические показания камеры и партию яблок со взвешиваниями."

    def add_arguments(self, parser):
        parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY, help="Папка с демо-набором.")

    def handle(self, *args, **options):
        directory = Path(options["directory"])
        try:
            inputs = {filename: (directory / filename).read_bytes() for filename in INPUT_FILES}
        except OSError as exc:
            raise CommandError(
                f"Не удалось прочитать набор в {directory}. Сначала выполните scripts/make_demo_dataset.py. {exc}"
            ) from exc

        try:
            metadata = json.loads(inputs["batch.json"])
            if metadata["variety"] not in apple_varieties():
                raise CommandError("Демонстрационный набор должен содержать партию яблок с известным сортом.")
            site_info = metadata["site"]
            tz = site_info["timezone"]
            # Наборы с разными показаниями или метаданными получают разные метки.
            name = site_info["name"]
            label = existing_demo_label(directory, name, inputs.values()) or demo_label(name, inputs.values())
            chamber_frame = read_series(inputs["chamber_1.csv"], tz)
            report = store_demo(label, metadata, chamber_frame)
        except (drivers.DriverError, IntegrityError, KeyError, TypeError, ValidationError, ValueError,
                KnowledgeBaseError) as exc:
            raise CommandError(f"Ошибка загрузки демо-набора: {exc}") from exc

        self.stdout.write(self.style.SUCCESS(f"Демо-объект «{label}» готов."))
        self.stdout.write(
            f"Добавлено показаний: {report['inserted']}; уже в базе: {report['already_stored']}. "
            f"Взвешиваний в наборе: {len(metadata['weighings'])}."
        )
