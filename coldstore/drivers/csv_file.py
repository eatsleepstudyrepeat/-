"""Драйвер файлов регистраторов (CSV/TXT).

Поддерживаются разделители «запятая», «точка с запятой» и табуляция,
кодировка UTF-8, время в формате ISO 8601 или Unix-времени (ТЗ, п. 4.5.2).
Разделитель, формат времени и назначение столбцов определяются
автоматически; по результатам формируется отчёт о загрузке с числом
принятых и отклонённых записей и причинами отклонения (п. 4.1.1.1).
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..readings import CHANNELS, TS, median_step, normalize_frame
from .base import Driver, DriverError, FetchResult, Param, register

DELIMITERS = ("\t", ";", ",")  # порядок задаёт приоритет при равенстве
DELIMITER_TITLES = {"\t": "табуляция", ";": "точка с запятой", ",": "запятая"}
COMMENT_PREFIXES = ("%", "#")

#: Синонимы заголовков столбцов (после нормализации имени).
SYNONYMS = {
    "unix": ("seconds1970", "unix", "unixtime", "unixdate", "timestamp", "epoch", "unixtimestamp"),
    TS: ("ts", "time", "datetime", "date", "dt", "время", "дата", "датавремя", "датаивремя"),
    "t_air": ("tair", "t", "temp", "temperature", "airtemp", "airtemperature", "tвозд",
              "температура", "температуравоздуха", "tвоздуха"),
    "t_fruit": ("tfruit", "tsurf", "tsurface", "tproduct", "fruittemp", "surfacetemp", "tпрод",
                "температураплода", "температураплодов", "температурапродукта", "tплода"),
    "rh": ("rh", "hair", "h", "hum", "humidity", "relativehumidity", "relhum", "влажность",
           "относительнаявлажность", "влажностьвоздуха"),
    "dew_point": ("dewpoint", "td", "tdew", "точкаросы"),
}
_OFFSET_RE = re.compile(r"[Tt\s]\d{2}(?::?\d{2}){0,2}(?:[.,]\d+)?\s*(?:[Zz]|[+-]\d{2}(?::?\d{2})?)\s*$")
_LOCAL_FORMATS = ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M")


def _norm_name(name: str) -> str:
    """Имя столбца без регистра, пробелов, знаков и единиц измерения."""
    name = re.sub(r"[\(\[,].*$", "", name.strip().lower())
    return re.sub(r"[\s_\-.°%]+", "", name)


def _is_number(text: str) -> bool:
    try:
        float(text.replace(",", "."))
        return True
    except ValueError:
        return False


@dataclass
class ImportReport:
    """Отчёт о загрузке файла."""

    total: int = 0  # строк данных в файле (без заголовка и комментариев)
    accepted: int = 0
    rejected: int = 0
    duplicates: int = 0  # повторы метки времени внутри файла
    bad_values: int = 0  # нечисловые значения, заменённые пропуском
    first_ts: str | None = None
    last_ts: str | None = None
    step_s: float | None = None
    delimiter: str = ""
    time_format: str = ""
    columns: dict[str, str] = field(default_factory=dict)  # канал -> столбец файла
    reasons: dict[str, int] = field(default_factory=dict)  # причина отклонения -> число строк
    errors: list[dict[str, Any]] = field(default_factory=list)  # первые отклонённые строки

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@register
class CsvFileDriver(Driver):
    kind = "csv_file"
    title = "Файл регистратора (CSV/TXT)"
    scope = "chamber"
    mode = "file"
    params = (
        Param("path", "Путь к файлу", help="Либо передайте содержимое в параметре content."),
        Param("delimiter", "Разделитель", "choice", default="auto",
              choices=("auto", ",", ";", "\t", "tab")),
        Param("tz", "Часовой пояс времени без смещения", default="UTC",
              help="Например, Europe/Moscow. Для Unix-времени не используется."),
        Param("max_errors", "Сколько отклонённых строк показывать в отчёте", "int", default=50, minimum=0),
    )

    def fetch(self) -> FetchResult:
        raw = self.config.get("content")
        if raw is None:
            path = self.config.get("path")
            if not path:
                raise DriverError("Не указан файл для загрузки.")
            try:
                with open(path, "rb") as fh:
                    raw = fh.read()
            except OSError as exc:
                raise DriverError(f"Не удалось прочитать файл: {exc.strerror or exc}.") from None
        elif isinstance(raw, io.IOBase) or hasattr(raw, "read"):
            raw = raw.read()
        frame, report = parse_csv(
            raw,
            delimiter=self.config["delimiter"],
            tz=self.config["tz"],
            max_errors=self.config["max_errors"],
            columns=self.config.get("columns"),
        )
        return FetchResult(frame, report.to_dict())


def _detect_delimiter(lines: list[str]) -> str:
    """Выбирает разделитель, который встречается в строках одинаковое число раз."""
    sample = lines[:200]
    best, best_score = None, (0.0, 0)
    for delim in DELIMITERS:
        counts = Counter(line.count(delim) for line in sample)
        count, freq = counts.most_common(1)[0]
        if count == 0:
            continue
        score = (freq / len(sample), count)
        if score > best_score:
            best, best_score = delim, score
    if best is None:
        raise DriverError(
            "Не удалось определить разделитель столбцов: ожидается запятая, точка с запятой или табуляция."
        )
    return best


def _map_columns(header: list[str] | None, n_cols: int, explicit: dict | None) -> dict[str, int]:
    """Сопоставляет каналы единой модели со столбцами файла."""
    mapping: dict[str, int] = {}
    if explicit:
        for channel, ref in explicit.items():
            if isinstance(ref, int):
                mapping[channel] = ref
            elif header and ref in header:
                mapping[channel] = header.index(ref)
            else:
                raise DriverError(f"В файле нет столбца «{ref}», указанного для «{channel}».")
        return mapping
    if header is None:
        # Файл без заголовка: время, температура воздуха, [температура плода,] влажность.
        if n_cols == 3:
            return {TS: 0, "t_air": 1, "rh": 2}
        if n_cols == 4:
            return {TS: 0, "t_air": 1, "t_fruit": 2, "rh": 3}
        raise DriverError(
            "В файле нет строки заголовков, а число столбцов отлично от 3 и 4 — "
            "назначение столбцов определить нельзя."
        )
    names = [_norm_name(h) for h in header]
    for channel, synonyms in SYNONYMS.items():
        for i, name in enumerate(names):
            if name in synonyms and i not in mapping.values():
                mapping[channel] = i
                break
    return mapping


def _parse_time(values: pd.Series, tz: str) -> tuple[pd.Series, str]:
    """Разбирает столбец времени. Возвращает время в UTC и название формата."""
    sample = values.iloc[: min(len(values), 50)]
    if sample.map(_is_number).mean() > 0.8:
        number = pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce")
        in_ms = number.median() > 1e11
        ts = pd.to_datetime(number, unit="ms" if in_ms else "s", errors="coerce", utc=True)
        return ts, "Unix-время, мс" if in_ms else "Unix-время, с"
    with_offset = values.str.contains(_OFFSET_RE, na=False)
    local = values[~with_offset]
    ts = pd.to_datetime(local, format="ISO8601", errors="coerce")
    title = "ISO 8601"
    if ts.notna().mean() < 0.5:
        for fmt in _LOCAL_FORMATS:
            alt = pd.to_datetime(local, format=fmt, errors="coerce")
            if alt.notna().mean() > ts.notna().mean():
                ts, title = alt, "ДД.ММ.ГГГГ ЧЧ:ММ"
    if with_offset.any() and not ts.notna().any():
        ts = pd.to_datetime(values, format="ISO8601", errors="coerce", utc=True)
        return ts, "ISO 8601 со смещением"
    try:
        ts = ts.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    except Exception as exc:  # неизвестный часовой пояс
        raise DriverError(f"Неизвестный часовой пояс «{tz}»: {exc}.") from None
    if with_offset.any():
        absolute = pd.to_datetime(values[with_offset], format="ISO8601", errors="coerce", utc=True)
        return pd.concat([ts, absolute]).reindex(values.index), f"ISO 8601 со смещением и {title}, пояс {tz}"
    return ts, f"{title}, пояс {tz}"


def parse_csv(raw: bytes | str, delimiter: str = "auto", tz: str = "UTC", max_errors: int = 50,
              columns: dict | None = None) -> tuple[pd.DataFrame, ImportReport]:
    """Разбирает содержимое файла регистратора.

    Возвращает таблицу в единой модели и отчёт о загрузке. Файл, из которого
    не удалось принять ни одной записи, считается ошибочным (``DriverError``).
    """
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise DriverError("Файл должен быть в кодировке UTF-8.") from None
    else:
        text = raw.lstrip("﻿")

    numbered = [
        (no, line) for no, line in enumerate(text.splitlines(), start=1)
        if line.strip() and not line.lstrip().startswith(COMMENT_PREFIXES)
    ]
    if not numbered:
        raise DriverError("Файл не содержит данных.")
    lines = [line for _, line in numbered]
    line_no = np.array([no for no, _ in numbered])

    if delimiter in ("auto", None, ""):
        delim = _detect_delimiter(lines)
    else:
        delim = "\t" if delimiter == "tab" else delimiter
    report = ImportReport(delimiter=DELIMITER_TITLES.get(delim, delim))

    first = [f.strip() for f in lines[0].split(delim)]
    has_header = not any(_is_number(f) for f in first if f) and pd.isna(
        pd.to_datetime(first[0], format="ISO8601", errors="coerce")
    )
    header = first if has_header else None
    if has_header:
        lines, line_no = lines[1:], line_no[1:]
    if not lines:
        raise DriverError("В файле есть только строка заголовков.")
    n_cols = len(first)
    mapping = _map_columns(header, n_cols, columns)
    ts_col = mapping.get("unix", mapping.get(TS))
    if ts_col is None:
        raise DriverError("В файле не найден столбец времени.")
    channels = [c for c in (*CHANNELS, "dew_point") if c in mapping]
    if not any(c in mapping for c in CHANNELS):
        raise DriverError("В файле не найдены столбцы температуры и влажности.")
    names = header or [f"столбец {i + 1}" for i in range(n_cols)]
    report.columns = {"ts": names[ts_col], **{c: names[mapping[c]] for c in channels}}

    rows = [line.split(delim) for line in lines]
    report.total = len(rows)
    width_ok = np.fromiter((len(r) == n_cols for r in rows), dtype=bool, count=len(rows))
    reason = np.full(len(rows), "", dtype=object)
    reason[~width_ok] = "неверное число полей"

    good = [r for r, ok in zip(rows, width_ok) if ok]
    good_idx = np.flatnonzero(width_ok)
    data = pd.DataFrame(index=good_idx)
    if good:
        cols = list(zip(*good))
        ts_text = pd.Series(cols[ts_col], index=good_idx, dtype="string").str.strip()
        data[TS], report.time_format = _parse_time(ts_text, tz)
        decimal_comma = delim != ","
        for channel in channels:
            text_col = pd.Series(cols[mapping[channel]], index=good_idx, dtype="string").str.strip()
            if decimal_comma:
                text_col = text_col.str.replace(",", ".", regex=False)
            values = pd.to_numeric(text_col, errors="coerce")
            empty = text_col.str.lower().isin(("", "nan", "null", "none", "-", "na"))
            report.bad_values += int((values.isna() & ~empty).sum())
            data[channel] = values.astype(float)
        bad_ts = data[TS].isna().to_numpy()
        reason[good_idx[bad_ts]] = "не распознано время"
        no_values = data[[c for c in channels if c in CHANNELS]].isna().all(axis=1).to_numpy() & ~bad_ts
        reason[good_idx[no_values]] = "нет ни одного значения"
        data = data[~(bad_ts | no_values)]
        dup = data.duplicated(subset=[TS], keep="first").to_numpy()
        report.duplicates = int(dup.sum())
        reason[data.index[dup]] = "повтор метки времени"
        data = data[~dup]

    rejected = np.flatnonzero(reason != "")
    report.rejected = len(rejected)
    report.accepted = len(data)
    report.reasons = dict(Counter(reason[rejected]))
    report.errors = [
        {"line": int(line_no[i]), "reason": reason[i], "text": lines[i][:120]}
        for i in rejected[:max_errors]
    ]
    if report.accepted == 0:
        details = "; ".join(f"{k}: {v}" for k, v in report.reasons.items())
        raise DriverError(f"Из файла не принято ни одной записи ({details}).")

    frame = normalize_frame(data)
    report.first_ts = frame[TS].iloc[0].isoformat()
    report.last_ts = frame[TS].iloc[-1].isoformat()
    step = median_step(frame)
    report.step_s = None if np.isnan(step) else round(step, 1)
    return frame, report
