"""Вторая ступень распознавания: классификатор событий и оценка его качества.

Участки-кандидаты, найденные детектором, относятся к одному из классов
ТЗ (п. 4.1.1.1) либо к классу «прочее» (помеха, смена режима, не событие).
Основная модель — случайный лес; для сравнения в расчётно-пояснительной
записке предусмотрены градиентный бустинг и логистическая регрессия.

Качество оценивается двумя способами:
  * по участкам — точность, полнота и F1 по каждому классу при перекрёстной
    проверке, в которой сценарии (камеры) целиком попадают либо в обучающую,
    либо в проверочную часть (GroupKFold);
  * по событиям («сквозная» оценка) — истинное событие считается
    распознанным, если с ним пересекается участок, отнесённый к его классу;
    здесь учитываются и события, пропущенные детектором.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import quality
from .detector import DetectorConfig, Segment, detect
from .features import FEATURES, extract

CLASSES = ("defrost", "door", "ventilation", "cooling_failure", "power_outage", "other")
TITLES = {
    "defrost": "оттайка испарителя",
    "door": "открытие двери",
    "ventilation": "проветривание",
    "cooling_failure": "отказ охлаждения",
    "power_outage": "перерыв электроснабжения",
    "other": "прочее",
}
MODEL_KINDS = {"rf": "случайный лес", "hgb": "градиентный бустинг", "logreg": "логистическая регрессия"}
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "event_clf.joblib"


@dataclass
class Event:
    """Распознанное событие."""

    kind: str
    start: pd.Timestamp
    end: pd.Timestamp
    confidence: float  # оценка вероятности класса, 0…1
    trigger: str = ""  # что заметил детектор
    model_version: str = ""
    review: str = ""  # почему событие требует подтверждения технолога (пусто — не требует)

    @property
    def title(self) -> str:
        return TITLES[self.kind]

    @property
    def needs_review(self) -> bool:
        return bool(self.review)


@dataclass
class TrainingData:
    """Размеченные участки нескольких рядов."""

    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray  # номер ряда (сценария, камеры) для каждого участка
    segments: list[Segment] = field(default_factory=list)
    truths: dict[int, list[tuple[str, pd.Timestamp, pd.Timestamp]]] = field(default_factory=dict)
    weights: np.ndarray | None = None  # вес участка при обучении (реальные ряды можно усилить)
    names: dict[int, str] = field(default_factory=dict)  # название ряда по номеру группы

    def subset(self, mask: np.ndarray) -> "TrainingData":
        """Часть выборки (по булевой маске участков); истинные события — только оставшихся рядов."""
        idx = np.flatnonzero(mask)
        groups = set(int(g) for g in self.groups[idx])
        return TrainingData(self.X.iloc[idx].reset_index(drop=True), self.y[idx], self.groups[idx],
                            [self.segments[k] for k in idx], {g: v for g, v in self.truths.items() if g in groups},
                            None if self.weights is None else self.weights[idx],
                            {g: v for g, v in self.names.items() if g in groups})

    @staticmethod
    def concat(parts: list["TrainingData"]) -> "TrainingData":
        """Объединяет выборки; номера рядов перенумеровываются, чтобы не совпадать."""
        X, y, groups, segments, truths, weights, names, shift = [], [], [], [], {}, [], {}, 0
        for part in parts:
            keys = sorted(set(part.truths) | set(part.names) | set(int(g) for g in part.groups))
            remap = {g: shift + k for k, g in enumerate(keys)}
            X.append(part.X)
            y.append(part.y)
            groups.append(np.array([remap[int(g)] for g in part.groups], dtype=int))
            segments.extend(part.segments)
            truths.update({remap[g]: v for g, v in part.truths.items()})
            names.update({remap[g]: v for g, v in part.names.items()})
            weights.append(part.weights if part.weights is not None else np.ones(len(part.y)))
            shift += len(keys)
        return TrainingData(pd.concat(X, ignore_index=True), np.concatenate(y), np.concatenate(groups), segments,
                            truths, np.concatenate(weights), names)


def label_segments(segments: list[Segment], labels, min_share: float = 0.2,
                   default: str | None = "other") -> list[str | None]:
    """Метка участка — событие, с которым он пересекается дольше всего; иначе ``default``.

    Короткий обрывок длинного события (пересечение меньше ``min_share`` его
    длительности) событием не считается: по нему класс определить нельзя.
    С ``default=None`` участки без метки помечаются ``None`` — так отличаются
    от участков, явно размеченных как «прочее».
    """
    result = []
    for seg in segments:
        best, best_overlap = default, pd.Timedelta(0)
        for lab in labels:
            overlap = min(seg.end, lab.end) - max(seg.start, lab.start)
            if overlap > best_overlap and overlap >= min_share * (lab.end - lab.start):
                best, best_overlap = lab.kind, overlap
        result.append(best)
    return result


def build_training_data(series, cfg: DetectorConfig | None = None, tz: str = "UTC") -> TrainingData:
    """Готовит обучающую выборку.

    ``series`` — последовательность объектов с полями ``frame``, ``labels`` и
    (необязательно) ``weather``: сценарии имитатора либо размеченные вручную
    ряды реальных камер. Если у ряда есть признак ``partial = True``, разметка
    считается неполной: в выборку идут только участки, совпавшие с метками
    (в том числе с метками класса «прочее»), — о прочих участках такого ряда
    неизвестно, события это или нет. Признак ``complete_other = True`` у
    неполно размеченного ряда означает, что неразмеченные участки всё же
    считаются «прочим». Необязательный ``weight`` — вес участков ряда при обучении.
    """
    tables, y, groups, segments, truths, weights, names = [], [], [], [], {}, [], {}
    for g, item in enumerate(series):
        frame, _ = quality.assess(item.frame)
        segs = detect(frame, cfg)
        truths[g] = [(lab.kind, lab.start, lab.end) for lab in item.labels if lab.kind in CLASSES[:-1]]
        names[g] = getattr(item, "name", "") or f"ряд {g}"
        if not segs:
            continue
        table = extract(frame, segs, getattr(item, "weather", None), tz)
        partial = getattr(item, "partial", False) and not getattr(item, "complete_other", False)
        kinds = label_segments(segs, item.labels, default=None if partial else "other")
        keep = [k for k, kind in enumerate(kinds) if kind is not None]
        table, segs, kinds = table.iloc[keep], [segs[k] for k in keep], [kinds[k] for k in keep]
        tables.append(table)
        y.extend(kinds)
        groups.extend([g] * len(segs))
        segments.extend(segs)
        weights.extend([float(getattr(item, "weight", 1.0))] * len(segs))
    X = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=list(FEATURES))
    return TrainingData(X, np.array(y, dtype=object), np.array(groups, dtype=int), segments, truths,
                        np.array(weights, dtype=float), names)


def make_model(kind: str = "rf", seed: int = 0):
    """Создаёт необученную модель заданного вида."""
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2,
                                      random_state=seed, n_jobs=-1)
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, class_weight="balanced",
                                              random_state=seed)
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    raise ValueError(f"Неизвестный вид модели: {kind!r}; допустимы: {', '.join(MODEL_KINDS)}.")


def fit(model, X: pd.DataFrame, y: np.ndarray, weights: np.ndarray | None = None):
    """Обучает модель с весами участков (если они заданы)."""
    X = X[list(FEATURES)]
    if weights is None or np.allclose(weights, 1.0):
        return model.fit(X, y)
    if hasattr(model, "steps"):  # конвейер: вес передаётся последнему шагу
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": weights})
    return model.fit(X, y, sample_weight=weights)


def _class_table(y_true, y_pred) -> dict[str, dict[str, float]]:
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=list(CLASSES), zero_division=0)
    return {c: {"precision": round(float(p[k]), 4), "recall": round(float(r[k]), 4), "f1": round(float(f[k]), 4),
                "support": int(n[k])} for k, c in enumerate(CLASSES)}


def event_level_metrics(data: TrainingData, predicted: np.ndarray) -> dict[str, dict[str, float]]:
    """Сквозная оценка: по истинным событиям, включая пропущенные детектором."""
    stats = {c: {"events": 0, "found": 0, "missed_by_detector": 0, "misclassified": 0, "correct_segments": 0,
                 "false_segments": 0} for c in CLASSES[:-1]}
    by_group: dict[int, list[int]] = {}
    for k, g in enumerate(data.groups):
        by_group.setdefault(int(g), []).append(k)
    for g, truth in data.truths.items():
        idx = by_group.get(g, [])
        for kind, start, end in truth:
            touching = [k for k in idx if data.segments[k].start < end and data.segments[k].end > start]
            s = stats[kind]
            s["events"] += 1
            if any(predicted[k] == kind for k in touching):
                s["found"] += 1
            elif touching:
                s["misclassified"] += 1
            else:
                s["missed_by_detector"] += 1
        for k in idx:
            kind = predicted[k]
            if kind == "other":
                continue
            seg = data.segments[k]
            hit = any(c == kind and seg.start < e and seg.end > s0 for c, s0, e in truth)
            stats[kind]["correct_segments" if hit else "false_segments"] += 1
    for s in stats.values():
        claimed = s["correct_segments"] + s["false_segments"]
        s["precision"] = round(s["correct_segments"] / claimed, 4) if claimed else 0.0
        s["recall"] = round(s["found"] / s["events"], 4) if s["events"] else 0.0
        total = s["precision"] + s["recall"]
        s["f1"] = round(2 * s["precision"] * s["recall"] / total, 4) if total else 0.0
    return stats


def cross_validate(data: TrainingData, kind: str = "rf", n_splits: int = 5, seed: int = 0) -> dict[str, Any]:
    """Перекрёстная проверка с разбиением по рядам. Возвращает отчёт о качестве."""
    n_groups = len(np.unique(data.groups))
    if n_groups < 2:
        raise ValueError("Для оценки качества нужно не меньше двух размеченных рядов.")
    predicted = np.empty(len(data.y), dtype=object)
    for train, test in GroupKFold(n_splits=min(n_splits, n_groups)).split(data.X, data.y, data.groups):
        w = None if data.weights is None else data.weights[train]
        model = fit(make_model(kind, seed), data.X.iloc[train], data.y[train], w)
        predicted[test] = model.predict(data.X.iloc[test][list(FEATURES)])
    per_class = _class_table(data.y, predicted)
    present = [c for c in CLASSES if per_class[c]["support"]]
    return {
        "model": kind,
        "model_title": MODEL_KINDS[kind],
        "segments": int(len(data.y)),
        "series": int(n_groups),
        "accuracy": round(float(np.mean(predicted == data.y)), 4),
        "macro_f1": round(float(np.mean([per_class[c]["f1"] for c in present])), 4),
        "per_class": per_class,
        "confusion": {"labels": list(CLASSES),
                      "matrix": confusion_matrix(data.y, predicted, labels=list(CLASSES)).tolist()},
        "events": event_level_metrics(data, predicted),
    }


def compare_models(data: TrainingData, kinds=("rf", "hgb", "logreg"), n_splits: int = 5) -> dict[str, dict]:
    """Отчёты о качестве для нескольких видов моделей на одной и той же выборке."""
    return {kind: cross_validate(data, kind, n_splits) for kind in kinds}


class EventClassifier:
    """Обученная модель вместе со сведениями о ней (версия, признаки, метрики)."""

    def __init__(self, model, kind: str = "rf", version: str = "", metrics: dict | None = None,
                 trained_at: str = "", n_train: int = 0):
        self.model = model
        self.kind = kind
        self.version = version
        self.metrics = metrics or {}
        self.trained_at = trained_at
        self.n_train = n_train

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Классы участков и оценка вероятности выбранного класса."""
        if not len(X):
            return np.array([], dtype=object), np.array([])
        proba = self.model.predict_proba(X[list(FEATURES)])
        best = proba.argmax(axis=1)
        return self.model.classes_[best], proba[np.arange(len(best)), best]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "kind": self.kind, "version": self.version, "metrics": self.metrics,
                     "trained_at": self.trained_at, "n_train": self.n_train, "features": list(FEATURES),
                     "sklearn": sklearn.__version__}, path, compress=3)

    @classmethod
    def load(cls, path: str | Path) -> "EventClassifier":
        """Загружает модель. Файл должен быть создан самой системой: формат joblib исполняет код."""
        blob = joblib.load(path)
        if blob.get("features") != list(FEATURES):
            raise ValueError("Модель обучена на другом наборе признаков — её нужно переобучить.")
        return cls(blob["model"], blob["kind"], blob["version"], blob["metrics"], blob["trained_at"],
                   blob.get("n_train", 0))


def train(data: TrainingData, kind: str = "rf", version: str | None = None, n_splits: int = 5,
          seed: int = 0) -> EventClassifier:
    """Оценивает качество перекрёстной проверкой и обучает модель на всей выборке."""
    if len(np.unique(data.y)) < 2:
        raise ValueError("В обучающей выборке должны быть участки не менее двух классов.")
    metrics = cross_validate(data, kind, n_splits, seed)
    now = datetime.now(timezone.utc)
    model = fit(make_model(kind, seed), data.X, data.y, data.weights)
    return EventClassifier(model, kind, version or now.strftime("%Y%m%d-%H%M%S"), metrics,
                           now.isoformat(timespec="seconds"), int(len(data.y)))


@lru_cache(maxsize=1)
def default_classifier() -> EventClassifier:
    """Модель из поставки, обученная на данных имитатора (``scripts/train_classifier.py``)."""
    if not DEFAULT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Нет файла модели {DEFAULT_MODEL_PATH.name}: выполните scripts/train_classifier.py."
        )
    return EventClassifier.load(DEFAULT_MODEL_PATH)


#: Пороги проверки распознанных событий (веб-слой может брать их из базы знаний, раздел ``events.*``).
REVIEW_CONFIDENCE = 0.5
FAILURE_MIN_HOURS = 3.0
NOTE_WINDOW_HOURS = 12.0
#: Записи журнала работ технолога, которые объясняют рост температуры без отказа оборудования.
NOTE_TITLES = {"loading": "загрузка плодов", "setpoint": "смена уставки", "door": "открытие двери",
               "maintenance": "обслуживание оборудования"}


def explained_by_note(start: pd.Timestamp, notes, window_hours: float = NOTE_WINDOW_HOURS) -> str:
    """Запись журнала работ, сделанная за ``window_hours`` до начала события или во время его начала.

    ``notes`` — пары (время, вид записи) из ``NOTE_TITLES``. Проверка на реальной
    камере показала: две трети ложных «отказов охлаждения» приходятся на часы
    после загрузки тёплых плодов или повышения уставки.
    """
    for ts, kind in notes or ():
        ts = pd.Timestamp(ts)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        if ts - pd.Timedelta(hours=1) <= start <= ts + pd.Timedelta(hours=window_hours):
            return f"после записи журнала: {NOTE_TITLES.get(kind, kind)} ({ts:%d.%m %H:%M})"
    return ""


def review_reason(kind: str, confidence: float, features: pd.Series, review_confidence: float = REVIEW_CONFIDENCE,
                  failure_min_hours: float = FAILURE_MIN_HOURS) -> str:
    """Причина, по которой событие нужно подтвердить технологу; пустая строка — подтверждение не нужно.

    Тревожные классы (отказ охлаждения, перерыв электроснабжения) проверяются
    строже: ложная тревога ночью обходится дороже пропущенной оттайки.
    """
    reasons = []
    if confidence < review_confidence:
        reasons.append(f"низкая уверенность модели ({confidence:.2f})")
    if kind == "cooling_failure":
        if features["dur_min"] < failure_min_hours * 60.0:
            reasons.append(f"отказ короче {failure_min_hours:g} ч")
        if features["has_fruit"] and features["tf_exc_hi"] <= 0 and features["tf_slope_h"] <= 0:
            reasons.append("температура плодов не росла")
    return "; ".join(reasons)


def recognize(frame: pd.DataFrame, weather: pd.DataFrame | None = None, classifier: EventClassifier | None = None,
              cfg: DetectorConfig | None = None, tz: str = "UTC", include_other: bool = False,
              review_confidence: float = REVIEW_CONFIDENCE, failure_min_hours: float = FAILURE_MIN_HOURS,
              notes=None, note_window_hours: float = NOTE_WINDOW_HOURS, classify: bool = True) -> list[Event]:
    """Распознаёт события в ряду измерений камеры.

    Возвращает события пяти классов ТЗ; с ``include_other=True`` — также
    участки, отнесённые к классу «прочее». У сомнительных событий заполнено
    поле ``review`` — их стоит показывать как «требует подтверждения» и не
    поднимать по ним аварийную тревогу без подтверждения. ``notes`` — журнал
    работ технолога (пары «время, вид записи»): отказ, начавшийся вскоре после
    загрузки или смены уставки, тоже помечается как требующий подтверждения.
    При ``classify=False`` возвращаются все найденные участки с видом «прочее».
    """
    if classify:
        classifier = classifier or default_classifier()
    if "quality" not in frame.columns:
        frame, _ = quality.assess(frame)
    segments = detect(frame, cfg)
    if not classify:
        return [Event("other", seg.start, seg.end, 0.0, seg.trigger) for seg in segments]
    table = extract(frame, segments, weather, tz)
    kinds, confidence = classifier.predict(table)
    events = []
    for k, (seg, kind, conf) in enumerate(zip(segments, kinds, confidence)):
        if kind == "other" and not include_other:
            continue
        review = "" if kind == "other" else review_reason(str(kind), float(conf), table.iloc[k],
                                                          review_confidence, failure_min_hours)
        if kind in ("cooling_failure", "power_outage"):
            note = explained_by_note(seg.start, notes, note_window_hours)
            review = "; ".join(r for r in (review, note) if r)
        events.append(Event(str(kind), seg.start, seg.end, round(float(conf), 3), seg.trigger, classifier.version,
                            review))
    return events
