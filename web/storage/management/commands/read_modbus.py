"""Однократное чтение регистров Modbus и запись показаний на датчик камеры."""

import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from coldstore import drivers
from coldstore.simulator.modbus_server import DRIVER_CONFIG

from ...import_data import save_measurements
from ...models import Sensor


class Command(BaseCommand):
    help = "Читает одно измерение с контроллера Modbus и сохраняет его в PostgreSQL."

    def add_arguments(self, parser):
        parser.add_argument("sensor_id", type=int, help="Номер датчика из админки Django.")
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--config", type=Path, help="JSON с настройками Modbus TCP или RTU и картой регистров.")
        source.add_argument("--simulator", action="store_true", help="Использовать карту регистров имитатора.")
        parser.add_argument("--host", default="127.0.0.1", help="Адрес имитатора.")
        parser.add_argument("--port", type=int, default=5020, help="Порт имитатора.")

    def handle(self, *args, **options):
        try:
            sensor = Sensor.objects.get(pk=options["sensor_id"])
        except Sensor.DoesNotExist as exc:
            raise CommandError("Датчик с таким номером не найден.") from exc

        if options["simulator"]:
            config = {**DRIVER_CONFIG, "host": options["host"], "port": options["port"]}
        else:
            try:
                config = json.loads(options["config"].read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise CommandError(f"Не удалось прочитать настройки Modbus: {exc}") from exc
            if not isinstance(config, dict):
                raise CommandError("Настройки Modbus в JSON должны быть объектом.")

        try:
            result = drivers.create("modbus", config).fetch()
        except drivers.DriverError as exc:
            raise CommandError(str(exc)) from exc
        counts = save_measurements(sensor, result.frame)
        self.stdout.write(f"Записано: {counts['inserted']}. Уже в базе: {counts['already_stored']}.")
