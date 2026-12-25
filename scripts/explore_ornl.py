"""Проверка на данных холодильной установки с внесёнными неисправностями (ORNL).

Датасет: Supermarket Refrigeration System Fault Detection and Diagnosis,
Oak Ridge National Laboratory, DOI 10.6084/m9.figshare.13232627. Это торговое
холодильное оборудование (среднетемпературная и низкотемпературная витрины,
CO2), а не плодохранилище: каждый файл — одни сутки с шагом 1 с, температуры
в градусах Фаренгейта, влажности нет. Здесь он используется для одного:
посмотреть, как ведёт себя распознавание, обученное на имитаторе камеры, на
реальных неисправностях другого объекта. Температура воздуха на возврате в
испаритель витрины усредняется по минутам и переводится в °C.

Запуск из корня проекта:  python scripts/explore_ornl.py [--data datasets/ornl_13232627]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coldstore.events import TITLES, DetectorConfig, default_classifier, recognize  # noqa: E402
from coldstore.readings import normalize_frame  # noqa: E402

CASES = {"MT": "T-MTCase-Ret", "LT": "T-LTcase-Ret"}  # среднетемпературная и низкотемпературная витрины
FILES = {
    "BaselineTestA": "без неисправностей", "BaselineTestB": "без неисправностей",
    "BaselineTestC": "без неисправностей", "BaselineTestD": "без неисправностей",
    "BaselineTestE": "без неисправностей",
    "Fault1_DisplayCaseDoorOpen": "открыта дверь витрины",
    "Fault2_IceAccumulation": "обмерзание испарителя",
    "Fault3_EvapValveFailure": "отказ клапана испарителя",
    "Fault4_MTEvapFanFailure": "отказ вентилятора испарителя (MT)",
    "Fault5_CondAPBlock": "перекрыт поток воздуха через конденсатор",
    "Fault6_MTEvapAPBlock": "перекрыт поток воздуха через испаритель (MT)",
}


def load(path: Path, column: str) -> pd.DataFrame:
    """Минутные средние температуры воздуха на возврате, °C."""
    data = pd.read_csv(path, usecols=["Timestamp", column])
    values = pd.to_numeric(data[column], errors="coerce")
    values = values.where(values > -1000)  # служебные значения «нет данных»
    series = pd.Series(((values - 32.0) / 1.8).to_numpy(),
                       index=pd.to_datetime(data["Timestamp"], errors="coerce", utc=True))
    minute = series[series.index.notna()].resample("60s").mean().dropna()
    return normalize_frame(pd.DataFrame({"ts": minute.index, "t_air": minute.to_numpy()}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(ROOT / "datasets" / "ornl_13232627"))
    parser.add_argument("--report", default=str(ROOT / "docs" / "validation_ornl.json"))
    args = parser.parse_args()
    root = Path(args.data)
    if not root.is_dir():
        sys.exit(f"Нет папки датасета: {root}")
    classifier = default_classifier()
    config = DetectorConfig(init_hours=6.0)  # в файле всего сутки: начальные уровни — по первым часам
    report = {"model": classifier.version, "files": {}}
    for name, note in FILES.items():
        path = root / f"{name}.csv"
        if not path.exists():
            continue
        print(f"{name} — {note}")
        report["files"][name] = {"note": note}
        for case, column in CASES.items():
            frame = load(path, column)
            events = recognize(frame, classifier=classifier, cfg=config, include_other=True)
            rows = [{"kind": e.kind, "start": f"{e.start:%H:%M}", "end": f"{e.end:%H:%M}",
                     "hours": round((e.end - e.start).total_seconds() / 3600.0, 2), "confidence": e.confidence}
                    for e in events]
            report["files"][name][case] = {"median_c": round(float(frame["t_air"].median()), 1),
                                           "max_c": round(float(frame["t_air"].max()), 1), "events": rows}
            listing = "; ".join(f"{r['start']}–{r['end']} {TITLES[r['kind']]} ({r['confidence']:.2f})" for r in rows)
            print(f"   {case}: медиана {frame['t_air'].median():6.1f} °C, максимум {frame['t_air'].max():6.1f} °C; "
                  f"{listing or 'участков нет'}")
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nОтчёт: {args.report}")


if __name__ == "__main__":
    main()
