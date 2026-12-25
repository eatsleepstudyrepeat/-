"""Проверка распознавания событий на реальной камере (датасет Mendeley 10.17632/h4sghvyjyt.2).

Классификатор обучен только на данных имитатора. Здесь он применяется к
измерениям реальной 50-тонной камеры с яблоками и сравнивается с журналами
событий, которые вели авторы датасета (файлы ``tN._Events.txt``):

  t2  открытие двери 17.10.2024; отказ холодильной установки 13–19.02.2025;
  t3  оттайки по расписанию контроллера (от одной до трёх в сутки);
  t5  два отключения охлаждения: 31.03–01.04.2025 и 07–08.04.2025.

Журналы событий неполны (например, время оттаек в них не записано), поэтому
результат — не таблица точности и полноты, а перечень: что из известных
событий найдено и к какому классу отнесено. Отчёт пишется в
``docs/validation_mendeley.json``.

Запуск из корня проекта:  python scripts/validate_mendeley.py [--data datasets/mendeley_h4sghvyjyt/TTH_ColdRoom]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coldstore import drivers, quality  # noqa: E402
from coldstore.events import TITLES, default_classifier, detect, recognize  # noqa: E402
from coldstore.readings import seconds  # noqa: E402

UTC = "UTC"


def ts(unix: float) -> pd.Timestamp:
    return pd.Timestamp(unix, unit="s", tz=UTC)


#: Известные события из журналов авторов: (тест, датчики, класс, начало, конец, пояснение).
KNOWN = [
    ("t2", ("LoraS",), "door", ts(1729167840) - pd.Timedelta(minutes=30), ts(1729167840) + pd.Timedelta(hours=2),
     "открытие двери 17.10.2024 (в журнале 14:24 местного времени)"),
    ("t2", ("LoraC", "LoraD", "LoraK"), "cooling_failure", ts(1739484000), ts(1739966400),
     "отказ холодильной установки 13.02–19.02.2025"),
    ("t5", ("LoraS", "LoraR"), "cooling_failure", ts(1743438600), ts(1743490800),
     "охлаждение и вентиляция отключены 31.03–01.04.2025"),
    ("t5", ("LoraS", "LoraR"), "cooling_failure", ts(1744052400), ts(1744114500),
     "всё отключено 07.04–08.04.2025"),
]
#: Оттайки по расписанию: (тест, датчик, начало периода, конец периода, оттаек в сутки по журналу).
DEFROST = [
    ("t3", "LoraS", ts(1741683600), ts(1741712400), 1),
    ("t3", "LoraS", ts(1741712400), ts(1741809600), 2),
    ("t3", "LoraS", ts(1741809600), ts(1741863600), 3),
    ("t5", "LoraS", ts(1742401800), ts(1743438600), 1),
]


def load(root: Path, test: str, sensor: str) -> pd.DataFrame:
    """Читает файл датчика драйвером файлов регистраторов (время берётся из столбца Unix-времени)."""
    result = drivers.create("csv_file", {"path": str(root / test / f"{test}.{sensor}.txt")}).fetch()
    frame, _ = quality.assess(result.frame)
    return frame


def describe(frame: pd.DataFrame) -> dict:
    t = seconds(frame)
    return {"rows": int(len(frame)), "from": frame["ts"].iloc[0].isoformat(), "to": frame["ts"].iloc[-1].isoformat(),
            "step_s": round(float(np.median(np.diff(t))), 0),
            "has_fruit_sensor": bool(frame["t_fruit"].notna().mean() > 0.5),
            "rh_over_100": int((frame["rh"] > 100).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(ROOT / "datasets" / "mendeley_h4sghvyjyt" / "TTH_ColdRoom"))
    parser.add_argument("--report", default=str(ROOT / "docs" / "validation_mendeley.json"))
    args = parser.parse_args()
    root = Path(args.data)
    if not root.is_dir():
        sys.exit(f"Нет папки датасета: {root}")
    classifier = default_classifier()
    print(f"Модель {classifier.version} ({classifier.kind}), обучена на данных имитатора.\n")

    cache: dict[tuple[str, str], tuple[pd.DataFrame, list]] = {}

    def events_of(test: str, sensor: str):
        if (test, sensor) not in cache:
            frame = load(root, test, sensor)
            cache[test, sensor] = (frame, recognize(frame, classifier=classifier, include_other=True,
                                                    tz="Europe/Berlin"))
        return cache[test, sensor]

    report = {"model": classifier.version, "known_events": [], "defrost": [], "series": {}}
    print("Известные события из журналов авторов")
    for test, sensors, kind, start, end, note in KNOWN:
        for sensor in sensors:
            path = root / test / f"{test}.{sensor}.txt"
            if not path.exists():
                continue
            frame, events = events_of(test, sensor)
            if frame["ts"].iloc[-1] < start or frame["ts"].iloc[0] > end:
                continue  # датчик не работал в это время
            touching = [e for e in events if e.start < end and e.end > start]
            hit = [e for e in touching if e.kind == kind]
            verdict = "распознано" if hit else ("найдено, но отнесено к другому классу" if touching else "не найдено")
            row = {"test": test, "sensor": sensor, "expected": kind, "note": note, "result": verdict,
                   "segments": [{"kind": e.kind, "start": e.start.isoformat(), "end": e.end.isoformat(),
                                 "confidence": e.confidence, "trigger": e.trigger} for e in touching]}
            report["known_events"].append(row)
            print(f"  {test}.{sensor}: {note} — {verdict.upper()}")
            for e in touching:
                print(f"      {e.start:%d.%m %H:%M} … {e.end:%d.%m %H:%M} UTC  {TITLES[e.kind]} "
                      f"(уверенность {e.confidence:.2f}, причина участка: {e.trigger})")

    print("\nОттайки по расписанию контроллера")
    for test, sensor, start, end, per_day in DEFROST:
        frame, events = events_of(test, sensor)
        found = [e for e in events if e.kind == "defrost" and start <= e.start < end]
        days = (end - start).total_seconds() / 86400.0
        row = {"test": test, "sensor": sensor, "from": start.isoformat(), "to": end.isoformat(),
               "expected": round(per_day * days, 1), "found": len(found),
               "starts": [e.start.isoformat() for e in found]}
        report["defrost"].append(row)
        print(f"  {test}.{sensor} {start:%d.%m %H:%M} … {end:%d.%m %H:%M}: по журналу около {row['expected']:g} "
              f"({per_day} в сутки), распознано {len(found)}")

    print("\nВсе участки по рядам")
    for (test, sensor), (frame, events) in sorted(cache.items()):
        counts = Counter(e.kind for e in events)
        info = describe(frame) | {"segments": len(detect(frame)), "events": dict(counts)}
        report["series"][f"{test}.{sensor}"] = info
        days = (frame["ts"].iloc[-1] - frame["ts"].iloc[0]).total_seconds() / 86400.0
        print(f"  {test}.{sensor}: {info['rows']} записей за {days:.0f} сут, шаг {info['step_s']:.0f} с; "
              + ", ".join(f"{TITLES[k]} — {v}" for k, v in counts.most_common()))

    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nОтчёт: {args.report}")


if __name__ == "__main__":
    main()
