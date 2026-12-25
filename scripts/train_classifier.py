"""Обучение классификатора событий на данных имитатора.

Генерирует размеченные сценарии, сравнивает модели перекрёстной проверкой
(разбиение по сценариям), обучает случайный лес на всей выборке и сохраняет
модель в ``coldstore/models/event_clf.joblib``, а отчёт о качестве — в
``docs/metrics_synthetic.json`` (таблицы для расчётно-пояснительной записки).

Запуск из корня проекта:  python scripts/train_classifier.py [--scenarios 100] [--days 30]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coldstore.events import classifier as clf  # noqa: E402
from coldstore.simulator import generate_dataset  # noqa: E402


def synthetic_training(scenarios: int, days: float, seed: int, container_share: float) -> clf.TrainingData:
    """Готовит признаки только из измерений камеры, как при работе веб-приложения."""
    simulated = generate_dataset(scenarios, days, seed=seed, container_share=container_share)
    # Наружные условия влияют на имитацию, но классификатор получает только показания камеры.
    return clf.build_training_data(
        SimpleNamespace(frame=item.frame, labels=item.labels, name=item.name) for item in simulated
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", type=int, default=100)
    parser.add_argument("--days", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--model", default="rf", choices=list(clf.MODEL_KINDS))
    parser.add_argument("--no-compare", action="store_true", help="не сравнивать с другими моделями")
    parser.add_argument("--container-share", type=float, default=0.0,
                        help="доля сценариев имитатора с датчиком внутри контейнера")
    parser.add_argument("--real-weight", type=float, default=0.0,
                        help="добавить размеченные ряды Mendeley с этим весом (0 — только имитатор)")
    parser.add_argument("--containers-other", action="store_true",
                        help="неразмеченные участки датчиков в контейнерах считать «прочим»")
    parser.add_argument("--mendeley", default=str(ROOT / "datasets" / "mendeley_h4sghvyjyt" / "TTH_ColdRoom"))
    parser.add_argument("--out", default=str(clf.DEFAULT_MODEL_PATH))
    parser.add_argument("--report", default=str(ROOT / "docs" / "metrics_synthetic.json"))
    args = parser.parse_args()

    started = time.perf_counter()
    print(f"Имитация: {args.scenarios} сценариев по {args.days:g} сут...", flush=True)
    data = synthetic_training(args.scenarios, args.days, args.seed, args.container_share)
    counts = {c: int((data.y == c).sum()) for c in clf.CLASSES}
    print(f"Участков: {len(data.y)}; по классам: {counts}", flush=True)

    kinds = [args.model] if args.no_compare else list(dict.fromkeys([args.model, *clf.MODEL_KINDS]))
    reports = {}
    for kind in kinds:
        reports[kind] = clf.cross_validate(data, kind)
        r = reports[kind]
        print(f"\n{r['model_title']}: доля верных ответов {r['accuracy']:.3f}, макро-F1 {r['macro_f1']:.3f}")
        print(f"  {'класс':28s} {'точность':>9s} {'полнота':>9s} {'F1':>7s} {'участков':>9s}   "
              f"по событиям: {'точность':>9s} {'полнота':>9s} {'F1':>7s}")
        for c in clf.CLASSES:
            m = r["per_class"][c]
            line = f"  {clf.TITLES[c]:28s} {m['precision']:9.3f} {m['recall']:9.3f} {m['f1']:7.3f} {m['support']:9d}"
            if c in r["events"]:
                e = r["events"][c]
                line += f"   {'':13s} {e['precision']:9.3f} {e['recall']:9.3f} {e['f1']:7.3f}"
            print(line)

    real_info = None
    if args.real_weight > 0:
        # Перекрёстная проверка выше — только на имитаторе; качество на реальных данных
        # честно оценивает scripts/evaluate_real.py (с отложенным тестом).
        from coldstore.datasets import mendeley

        series = mendeley.load_all(Path(args.mendeley), assume_complete_containers=args.containers_other)
        for s in series:
            s.weight = args.real_weight
        real = clf.build_training_data(series)
        real_info = {"series": len(series), "segments": int(len(real.y)), "weight": args.real_weight,
                     "containers_other": args.containers_other,
                     "per_class": {c: int((real.y == c).sum()) for c in clf.CLASSES}}
        print(f"Реальные ряды Mendeley: {real_info['segments']} размеченных участков, вес {args.real_weight:g}; "
              f"по классам: {real_info['per_class']}", flush=True)
        data = clf.TrainingData.concat([data, real])
    now = datetime.now(timezone.utc)
    model = clf.EventClassifier(
        clf.fit(clf.make_model(args.model), data.X, data.y, data.weights),
        args.model, now.strftime("%Y%m%d-%H%M%S"), reports[args.model],
        now.isoformat(timespec="seconds"), int(len(data.y)),
    )
    model.save(args.out)
    Path(args.report).write_text(json.dumps({
        "dataset": {"scenarios": args.scenarios, "days": args.days, "seed": args.seed, "segments": len(data.y),
                    "container_share": args.container_share, "weather_features": False,
                    "per_class": counts},
        "saved_model": {"kind": model.kind, "version": model.version, "path": str(Path(args.out).name),
                        "real_data": real_info},
        "models": reports,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    size_mb = Path(args.out).stat().st_size / 1e6
    print(f"\nМодель {model.version} сохранена: {args.out} ({size_mb:.1f} МБ)")
    print(f"Отчёт о качестве: {args.report}")
    print(f"Время: {time.perf_counter() - started:.0f} с")


if __name__ == "__main__":
    main()
