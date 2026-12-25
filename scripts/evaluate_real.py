"""Проверка распознавания на реальной камере с отложенным тестом (Mendeley 10.17632/h4sghvyjyt.2).

Метки строятся модулем ``coldstore.datasets.mendeley`` без участия
классификатора (журналы авторов + правило для оттаек на датчике подачи).
Каждый из четырёх тестов датасета (t2–t5) по очереди откладывается: модель
обучается на данных имитатора и, в зависимости от варианта, на размеченных
рядах остальных тестов, а проверяется на отложенном.

Что считается (по отложенному тесту, затем сумма по всем четырём):

* оттайка на датчике подачи — полнота и точность (метки правила полные);
* отказ охлаждения на всех датчиках — полнота и число ложных «отказов»
  (авторы записывали все отключения, поэтому ложные можно сосчитать);
* открытие двери — только полнота (журнал записывает не все открытия);
* участки, размеченные как «прочее» (загрузка, смена уставки), — доля верно
  отнесённых к «прочему».

С ``--trained-model`` проверяется сохранённая модель на всех четырёх тестах
без какого-либо обучения на Mendeley. Результат такой проверки записывается
в ``docs/metrics_real_final.json``.

Запуск из корня проекта:  python scripts/evaluate_real.py [--scenarios 100] [--weights 1 10 30]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coldstore import quality  # noqa: E402
from coldstore.datasets import mendeley  # noqa: E402
from coldstore.events import classifier as clf  # noqa: E402
from coldstore.events.detector import detect  # noqa: E402
from coldstore.events.features import FEATURES, extract  # noqa: E402
from scripts.train_classifier import synthetic_training  # noqa: E402

TESTS = ("t2", "t3", "t4", "t5")


@dataclass
class Prepared:
    """Все участки одного реального ряда с признаками и метками (None — без метки)."""

    series: mendeley.LabeledSeries
    segments: list
    X: pd.DataFrame
    label: list  # класс по меткам либо None


def prepare(series: list[mendeley.LabeledSeries]) -> list[Prepared]:
    out = []
    for s in series:
        frame, _ = quality.assess(s.frame)
        segs = detect(frame)
        X = extract(frame, segs) if segs else pd.DataFrame(columns=list(FEATURES))
        out.append(Prepared(s, segs, X, clf.label_segments(segs, s.labels, default=None)))
    return out


def real_training(prepared: list[Prepared], weight: float, containers_other: bool) -> clf.TrainingData:
    """Обучающая часть из реальных рядов: размеченные участки (и, по выбору, «прочее» в контейнерах)."""
    X, y, groups, segs, names = [], [], [], [], {}
    for g, p in enumerate(prepared):
        names[g] = p.series.name
        for k, lab in enumerate(p.label):
            if lab is None and containers_other and p.series.placement == "container":
                lab = "other"
            if lab is None:
                continue
            X.append(p.X.iloc[k])
            y.append(lab)
            groups.append(g)
            segs.append(p.segments[k])
    frame = pd.DataFrame(X, columns=list(FEATURES)).reset_index(drop=True) if X else pd.DataFrame(columns=list(FEATURES))
    return clf.TrainingData(frame, np.array(y, dtype=object), np.array(groups, dtype=int), segs, {},
                            np.full(len(y), weight), names)


def score(prepared: list[Prepared], model, notes=()) -> dict:
    """Оценка на отложенных рядах по полным и неполным меткам.

    ``notes`` — записи журнала работ (загрузка, смена уставки, дверь), как их вёл бы технолог:
    по ним считается, сколько ложных «отказов» система пометила бы «требует подтверждения».
    """
    res = {"defrost": {"events": 0, "found": 0, "claimed": 0, "correct": 0},
           "cooling_failure": {"events": 0, "found": 0, "claimed": 0, "correct": 0},
           "door": {"events": 0, "found": 0},
           "other": {"segments": 0, "as_other": 0},
           "review": {"true_failures": 0, "true_flagged": 0, "false_failures": 0, "false_flagged": 0},
           "false_failures": []}
    for p in prepared:
        if not p.segments:
            pred, conf = np.array([], dtype=object), np.array([])
        else:
            proba = model.predict_proba(p.X[list(FEATURES)])
            pred, conf = model.classes_[proba.argmax(axis=1)], proba.max(axis=1)
        s = p.series
        for lab in s.labels:
            touching = [k for k, seg in enumerate(p.segments) if seg.start < lab.end and seg.end > lab.start]
            if lab.kind == "defrost" or lab.kind == "cooling_failure" or lab.kind == "door":
                res[lab.kind]["events"] += 1
                res[lab.kind]["found"] += int(any(pred[k] == lab.kind for k in touching))
        for k, seg in enumerate(p.segments):
            if p.label[k] == "other":
                res["other"]["segments"] += 1
                res["other"]["as_other"] += int(pred[k] == "other")
            if pred[k] == "defrost" and s.sensor == mendeley.SUPPLY:
                res["defrost"]["claimed"] += 1
                res["defrost"]["correct"] += int(any(l.kind == "defrost" and seg.start < l.end and seg.end > l.start
                                                     for l in s.labels))
            if pred[k] == "cooling_failure":
                hit = any(l.kind == "cooling_failure" and seg.start < l.end and seg.end > l.start for l in s.labels)
                res["cooling_failure"]["claimed"] += 1
                res["cooling_failure"]["correct"] += int(hit)
                flagged = bool(clf.review_reason("cooling_failure", float(conf[k]), p.X.iloc[k])
                               or clf.explained_by_note(seg.start, notes))
                key = "true" if hit else "false"
                res["review"][f"{key}_failures"] += 1
                res["review"][f"{key}_flagged"] += int(flagged)
                if not hit:
                    res["false_failures"].append({"series": s.name, "start": seg.start.isoformat(),
                                                  "hours": round(seg.duration_min / 60.0, 1), "trigger": seg.trigger})
    return res


def merge(parts: list[dict]) -> dict:
    out = json.loads(json.dumps(parts[0]))
    for part in parts[1:]:
        for key, value in part.items():
            if key == "false_failures":
                out[key].extend(value)
            else:
                for k, v in value.items():
                    out[key][k] += v
    return out


def summary(r: dict, days: float) -> dict:
    def ratio(a, b):
        return round(a / b, 3) if b else None

    return {
        "defrost_recall": ratio(r["defrost"]["found"], r["defrost"]["events"]),
        "defrost_precision": ratio(r["defrost"]["correct"], r["defrost"]["claimed"]),
        "failure_recall": ratio(r["cooling_failure"]["found"], r["cooling_failure"]["events"]),
        "failure_false": len(r["false_failures"]),
        "failure_false_per_sensor_month": round(len(r["false_failures"]) / days * 30.0, 2),
        "door_recall": ratio(r["door"]["found"], r["door"]["events"]),
        "other_correct": ratio(r["other"]["as_other"], r["other"]["segments"]),
        # Доля ложных «отказов», которые попадут в «требует подтверждения», и доля настоящих, попавших туда же.
        "false_failures_flagged": ratio(r["review"]["false_flagged"], r["review"]["false_failures"]),
        "true_failures_flagged": ratio(r["review"]["true_flagged"], r["review"]["true_failures"]),
    }


def score_saved_models(paths, prepared, notes, sensor_days):
    """Проверяет готовые модели на одних и тех же размеченных рядах Mendeley."""
    days = sum(sensor_days.values())
    results = []
    for path in paths:
        classifier = clf.EventClassifier.load(path)
        without_notes = merge([score(prepared[t], classifier.model) for t in TESTS])
        with_notes = merge([score(prepared[t], classifier.model, notes[t]) for t in TESTS])
        results.append({
            "version": classifier.version, "model": classifier.kind, "n_train": classifier.n_train,
            "summary": summary(without_notes, days), "counts": without_notes,
            "review_with_operator_notes": with_notes["review"],
        })
        failure = without_notes["cooling_failure"]
        review = without_notes["review"]
        print(f"Модель {classifier.version}: отказов найдено {failure['found']} из {failure['events']}; "
              f"ложных {review['false_failures']}, требуют подтверждения {review['false_flagged']}.", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(ROOT / "datasets" / "mendeley_h4sghvyjyt" / "TTH_ColdRoom"))
    parser.add_argument("--scenarios", type=int, default=100)
    parser.add_argument("--days", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--container-share", type=float, default=0.0,
                        help="доля сценариев имитатора с датчиком внутри контейнера")
    parser.add_argument("--weights", type=float, nargs="+", default=[10.0])
    parser.add_argument("--models", nargs="+", default=["rf", "hgb"])
    parser.add_argument("--trained-model", nargs="+", type=Path,
                        help="путь к сохранённой модели, обученной на имитаторе; для сравнения можно указать несколько")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = Path(args.data)
    if not root.is_dir():
        sys.exit(f"Нет папки датасета: {root}")

    started = time.perf_counter()
    print("Чтение и разметка Mendeley...", flush=True)
    prepared = {t: prepare(mendeley.load_test(root, t)) for t in TESTS}
    notes = {}
    for t in TESTS:
        journal_path = next((root / t).glob("*._*vents.txt"), None)
        journal = mendeley.read_journal(journal_path) if journal_path else None
        notes[t] = [] if journal is None else [(r.ts, r.kind) for r in journal.itertuples()
                                               if r.kind in ("loading", "setpoint", "door")]
    sensor_days = {t: sum((p.series.frame.ts.iloc[-1] - p.series.frame.ts.iloc[0]).total_seconds() / 86400.0
                          for p in prepared[t]) for t in TESTS}
    if args.trained_model:
        report = {
            "labels": mendeley.schedule_check(root),
            "sensor_days": {t: round(v, 1) for t, v in sensor_days.items()},
            "measurements_only": True,
            "saved_models": score_saved_models(args.trained_model, prepared, notes, sensor_days),
        }
        report_path = args.report or ROOT / "docs" / "metrics_real_final.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Отчёт: {report_path}. Время: {time.perf_counter() - started:.0f} с")
        return

    print(f"Имитация и разметка: {args.scenarios} сценариев по {args.days:g} сут...", flush=True)
    sim = synthetic_training(args.scenarios, args.days, args.seed, args.container_share)

    variants = [("только имитатор", 0.0, False)]
    for w in args.weights:
        variants.append((f"имитатор + реальные (вес {w:g})", w, False))
        variants.append((f"имитатор + реальные (вес {w:g}) + «прочее» в контейнерах", w, True))

    report = {"labels": mendeley.schedule_check(root), "container_share": args.container_share, "variants": []}
    header = (f"{'вариант':58s} {'модель':6s} {'оттайка П/Т':>12s} {'отказ П':>8s} {'ложн.отк.':>9s} "
              f"{'на датч.·мес':>12s} {'дверь П':>8s} {'прочее':>7s} {'на подтв. ложн/ист':>18s}")
    print("\n" + header)
    for title, weight, containers_other in variants:
        for kind in args.models:
            parts = []
            for held in TESTS:
                train_parts = [sim]
                if weight > 0:
                    others = [p for t in TESTS if t != held for p in prepared[t]]
                    train_parts.append(real_training(others, weight, containers_other))
                data = clf.TrainingData.concat(train_parts)
                model = clf.fit(clf.make_model(kind), data.X, data.y, data.weights)
                parts.append(score(prepared[held], model, notes[held]))
            total = merge(parts)
            s = summary(total, sum(sensor_days.values()))
            per_test = {t: summary(p, sensor_days[t]) for t, p in zip(TESTS, parts)}
            report["variants"].append({"title": title, "weight": weight, "containers_other": containers_other,
                                       "model": kind, "summary": s, "per_test": per_test, "counts": total})
            print(f"{title:58s} {kind:6s} {s['defrost_recall']!s:>5}/{s['defrost_precision']!s:<6} "
                  f"{s['failure_recall']!s:>8} {s['failure_false']:>9d} {s['failure_false_per_sensor_month']:>12} "
                  f"{s['door_recall']!s:>8} {s['other_correct']!s:>7} {s['false_failures_flagged']!s:>9}/"
              f"{s['true_failures_flagged']!s}", flush=True)

    report["sensor_days"] = {t: round(v, 1) for t, v in sensor_days.items()}
    report_path = args.report or ROOT / "docs" / "metrics_real.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nП — полнота, Т — точность. Отчёт: {report_path}. Время: {time.perf_counter() - started:.0f} с")


if __name__ == "__main__":
    main()
