"""Датасет Mendeley 10.17632/h4sghvyjyt.2: реальная камера хранения яблок, сезон 2024/25.

Модуль читает ряды датчиков и размечает в них события. Полной разметки у
авторов нет, поэтому метки собираются из двух независимых от классификатора
источников:

* **журналы авторов** (``tN._Events.txt``) — отказы и отключения охлаждения,
  открытия дверей, загрузка контейнеров, смена уставок; запись журнала
  относится к классу по ключевым словам;
* **правило для оттаек** на датчике подачи воздуха (``LoraS``, стоит у
  воздухоохладителя): при оттайке воздух у испарителя нагревается на 5–10 °C
  на 10–40 мин, в остальное время таких всплесков нет. Число найденных
  оттаек сверяется с расписанием из журналов.

Наш классификатор в разметке не участвует — иначе модель училась бы на
собственных ответах.

Разметка неполная (``partial = True``): в обучение и проверку идут только
участки, пересекающиеся с метками. Исключение — отказы охлаждения: авторы
записывали каждое отключение, поэтому ложные «отказы» можно считать.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..drivers.csv_file import parse_csv
from ..readings import seconds
from ..simulator.chamber import EventLabel

SUPPLY, RETURN = "LoraS", "LoraR"  # датчики подачи и возврата воздуха; остальные Lora — в контейнерах

#: Окна меток вокруг записи журнала: класс, сдвиг начала, длительность, на каких датчиках виден.
WINDOWS = {
    "door": (pd.Timedelta(minutes=-30), pd.Timedelta(hours=2.5), "air"),
    "loading": (pd.Timedelta(minutes=-30), pd.Timedelta(hours=4.5), "air"),
    "setpoint": (pd.Timedelta(0), pd.Timedelta(hours=3), "air"),
}
#: Ключевые слова журнала (без учёта регистра). Порядок важен: проверяются сверху вниз.
KEYWORDS = (
    ("failure_end", r"restart cooling|all switched on"),
    ("failure_start", r"power failure|switched off|all off"),
    # «Remove door side stacks» — вывоз штабелей у двери. Время её открытия не указано.
    ("door", r"\bdoor openings?\b"),
    ("loading", r"adding bins|re-arrange bins|start loading|remove door[- ]side stacks"),
    ("setpoint", r"set ?point"),
)


@dataclass
class Label:
    """Метка события с указанием источника."""

    kind: str  # класс классификатора: defrost, door, cooling_failure, other
    start: pd.Timestamp
    end: pd.Timestamp
    source: str  # journal | rule
    note: str = ""
    precise: bool = True  # False — время в журнале приблизительное


@dataclass
class LabeledSeries:
    """Ряд одного датчика с метками — подаётся в ``events.build_training_data``."""

    test: str
    sensor: str
    frame: pd.DataFrame
    labels: list[EventLabel]
    details: list[Label] = field(default_factory=list)
    partial: bool = True
    complete_other: bool = False  # неразмеченные участки считать «прочим» (см. load_test)
    weight: float = 1.0
    weather: pd.DataFrame | None = None

    @property
    def name(self) -> str:
        return f"{self.test}.{self.sensor}"

    @property
    def placement(self) -> str:
        return "supply" if self.sensor == SUPPLY else "return" if self.sensor == RETURN else "container"


def _ts(unix: float) -> pd.Timestamp:
    return pd.Timestamp(float(unix), unit="s", tz="UTC")


def read_journal(path: Path) -> pd.DataFrame:
    """Журнал событий авторов: время (UTC, из столбца Unix-времени), текст, вид записи."""
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    table.columns = [c.strip() for c in table.columns]
    rows = []
    for _, row in table.iterrows():
        unix, text = row.get("UnixDate", "").strip(), str(row.get("Event", "")).strip()
        if not unix:
            continue
        kind = next((k for k, pattern in KEYWORDS if re.search(pattern, text, re.I)), "")
        rows.append({"ts": _ts(unix), "text": text, "kind": kind})
    return (pd.DataFrame(rows, columns=["ts", "text", "kind"])
            .sort_values("ts", kind="stable", ignore_index=True))


def journal_labels(journal: pd.DataFrame) -> list[Label]:
    """Метки из записей журнала."""
    labels: list[Label] = []
    pending = None
    for row in journal.itertuples():
        if row.kind == "failure_start" and pending is None:
            pending = row
        elif row.kind == "failure_end" and pending is not None and row.ts > pending.ts:
            labels.append(Label("cooling_failure", pending.ts, row.ts, "journal", pending.text))
            pending = None
        elif row.kind in WINDOWS:
            shift, length, _ = WINDOWS[row.kind]
            kind = "door" if row.kind == "door" else "other"
            labels.append(Label(kind, row.ts + shift, row.ts + shift + length, "journal",
                                f"{row.kind}: {row.text}", precise=row.kind == "setpoint"))
    return labels


def defrost_labels(frame: pd.DataFrame, threshold: float = 3.0, min_minutes: float = 5.0,
                   max_minutes: float = 90.0, merge_minutes: float = 20.0) -> list[Label]:
    """Оттайки на датчике подачи: всплеск выше медианы за 6 ч больше ``threshold`` K.

    Всплески, разделённые меньше ``merge_minutes``, объединяются; оставляются
    длительностью от ``min_minutes`` до ``max_minutes``. Метка захватывает
    15 мин после всплеска — стекание талой воды и возобновление охлаждения.
    """
    temp = frame["t_air"].to_numpy(dtype=float)
    t = seconds(frame)
    if len(t) < 10:
        return []
    series = pd.Series(temp, index=frame["ts"])
    excess = (series - series.rolling("6h", center=True, min_periods=5).median()).to_numpy()
    step = float(np.median(np.diff(t)))
    hot = excess > threshold
    gap = np.r_[False, np.diff(t) > 900.0]
    change = np.r_[True, (hot[1:] != hot[:-1]) | gap[1:]]
    first = np.flatnonzero(change)
    last = np.r_[first[1:] - 1, len(hot) - 1]
    runs: list[list[int]] = []
    for a, b in zip(first, last):
        if not hot[a]:
            continue
        if runs and t[a] - t[runs[-1][1]] < merge_minutes * 60.0 and not gap[runs[-1][1] + 1:a + 1].any():
            runs[-1][1] = b
        else:
            runs.append([a, b])
    labels = []
    for a, b in runs:
        minutes = (t[b] - t[a] + step) / 60.0
        if not min_minutes <= minutes <= max_minutes:
            continue
        start = a
        while start > 0 and t[a] - t[start - 1] <= 900.0 and excess[start - 1] > 1.0:
            start -= 1  # начало нагрева
        labels.append(Label("defrost", _ts(t[start]), _ts(t[b] + 900.0), "rule",
                            f"всплеск {np.nanmax(excess[a:b + 1]):.1f} K, {minutes:.0f} мин"))
    return labels


def read_sensor(path: Path) -> pd.DataFrame:
    frame, _ = parse_csv(path.read_bytes())
    return frame


def sensors_of(test_dir: Path) -> list[str]:
    """Датчики теста: файлы ``tN.LoraX.txt`` (проводные и газовые ряды не берутся)."""
    names = sorted(p.name.split(".")[1] for p in test_dir.glob(f"{test_dir.name}.Lora*.txt"))
    return names


def load_test(root: Path, test: str, sensors: list[str] | None = None, min_rows: int = 2000,
              assume_complete_containers: bool = False) -> list[LabeledSeries]:
    """Ряды теста с метками.

    ``assume_complete_containers`` — считать, что в рядах датчиков внутри
    контейнеров нет неразмеченных событий: оттайка и открытие двери на них не
    видны, а отключения охлаждения записаны в журнале. Тогда прочие участки
    этих рядов размечаются классом «прочее». Это допущение; по умолчанию выключено.
    """
    test_dir = Path(root) / test
    journal_path = next((p for p in test_dir.glob("*._*vents.txt")), None)
    journal = read_journal(journal_path) if journal_path else pd.DataFrame(columns=["ts", "text", "kind"])
    from_journal = journal_labels(journal)
    result = []
    for sensor in sensors or sensors_of(test_dir):
        path = test_dir / f"{test}.{sensor}.txt"
        if not path.exists():
            continue
        frame = read_sensor(path)
        if len(frame) < min_rows:
            continue
        first, last = frame["ts"].iloc[0], frame["ts"].iloc[-1]
        in_air = sensor in (SUPPLY, RETURN)
        details = [lab for lab in from_journal if lab.end > first and lab.start < last
                   and (lab.kind == "cooling_failure" or in_air)]
        if sensor == SUPPLY:
            details += defrost_labels(frame)
        details.sort(key=lambda lab: (lab.kind != "defrost", lab.start))  # оттайки первыми: при равном
        #   пересечении участок относится к оттайке, а не к окну смены уставки
        result.append(LabeledSeries(test, sensor, frame, [EventLabel(d.kind, d.start, d.end) for d in details],
                                    details, complete_other=assume_complete_containers and not in_air))
    return result


def load_all(root: Path, tests=("t2", "t3", "t4", "t5"), **kw) -> list[LabeledSeries]:
    out = []
    for test in tests:
        out.extend(load_test(root, test, **kw))
    return out


def schedule_check(root: Path) -> list[dict]:
    """Сверка найденных правилом оттаек с расписанием из журналов (столбец N — оттаек в сутки)."""
    rows = []
    for test in ("t3", "t4", "t5"):
        test_dir = Path(root) / test
        journal_path = next((p for p in test_dir.glob("*._*vents.txt")), None)
        supply = test_dir / f"{test}.{SUPPLY}.txt"
        if journal_path is None or not supply.exists():
            continue
        table = pd.read_csv(journal_path, sep="\t", dtype=str, keep_default_na=False)
        table.columns = [c.strip() for c in table.columns]
        frame = read_sensor(supply)
        found = defrost_labels(frame)
        # Дата и частота берутся из одной строки, даже если в журнале есть пустая дата.
        schedule = sorted(
            ((_ts(u), pd.to_numeric(n, errors="coerce"))
             for u, n in zip(table["UnixDate"].str.strip(), table["N"]) if u),
            key=lambda pair: pair[0],
        )
        stop = frame["ts"].iloc[-1]
        for k, (start, n) in enumerate(schedule):
            start = max(start, frame["ts"].iloc[0])
            end = min(schedule[k + 1][0] if k + 1 < len(schedule) else stop, stop)
            if end <= start or n != n:
                continue
            days = (end - start).total_seconds() / 86400.0
            count = sum(start <= lab.start < end for lab in found)
            rows.append({"test": test, "from": start.isoformat(), "to": end.isoformat(), "days": round(days, 2),
                         "per_day": float(n), "expected": round(float(n) * days, 1), "found": count})
    return rows
