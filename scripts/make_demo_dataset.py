"""Демонстрационный набор данных (ТЗ, п. 4.6.5).

Имитирует сезон хранения в одной камере и записывает в папку ``demo/``:

  chamber_1.csv   показания регистратора (температура воздуха и плода, влажность);
  events_truth.csv  истинные события сценария — для проверки распознавания;
  batch.json      сведения о партии и контрольные взвешивания.

Запуск из корня проекта:  python scripts/make_demo_dataset.py [--days 150] [--seed 7]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coldstore import massloss  # noqa: E402
from coldstore.kb import KnowledgeBase  # noqa: E402
from coldstore.simulator import demo_scenario  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=float, default=150.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--start", default="2025-10-01T00:00:00Z")
    parser.add_argument("--variety", default="lobo", help="код сорта яблок из базы знаний (по умолчанию lobo)")
    parser.add_argument("--mass", type=float, default=40_000.0, help="масса партии, кг")
    parser.add_argument("--price", type=float, default=55.0, help="цена, руб./кг")
    parser.add_argument("--out", default=str(ROOT / "demo"))
    args = parser.parse_args()

    kb = KnowledgeBase.load()
    variety = kb.varieties.get(args.variety)
    if variety is None or variety.crop != "apple":
        parser.error("Для демонстрации укажите код сорта яблок из базы знаний.")
    if not math.isfinite(args.days) or args.days < 2:
        parser.error("Демонстрационный период должен длиться не меньше двух суток.")
    if not math.isfinite(args.mass) or args.mass <= 0 or not math.isfinite(args.price) or args.price < 0:
        parser.error("Масса партии должна быть положительной, цена — неотрицательной.")
    if args.seed < 0:
        parser.error("Начальное число генератора должно быть неотрицательным.")
    try:
        start = pd.Timestamp(args.start)
        if pd.isna(start):
            raise ValueError
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    except (ValueError, OverflowError):
        parser.error("Укажите дату закладки в формате ISO 8601.")

    lower, upper, _, _ = variety.limits(day=0)
    scenario = demo_scenario(days=args.days, start=start.isoformat(), seed=args.seed, temperature_range=(lower, upper))
    frame = scenario.frame

    # Контрольные взвешивания: «настоящая» убыль партии на четверть выше расчётной по справочному
    # коэффициенту — так в демо-режиме видно уточнение коэффициента и расхождение расчёта с измерением.
    true_loss = massloss.estimate(frame, start=frame["ts"].iloc[0], mass_kg=args.mass, k_t=1.25 * kb.k_t(variety),
                                  a_w=kb.a_w(variety))
    rng = np.random.default_rng(args.seed)
    sample_kg = 20.0  # масса контрольной пробы при закладке
    weighings = []
    days = true_loss.daily
    checkpoints = list(range(29, len(days), 30)) or [len(days) - 1]
    for checkpoint in days.iloc[checkpoints].itertuples(index=False):
        moment = min(pd.Timestamp(checkpoint.date, tz="UTC") + pd.Timedelta(days=1), true_loss.end)
        mass = sample_kg * (1.0 - checkpoint.loss_pct / 100.0) + rng.normal(0.0, 0.004)
        weighings.append({"date": moment.isoformat(),
                          "sample_initial_kg": sample_kg, "sample_kg": round(mass, 3)})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = frame[["ts", "t_air", "t_fruit", "rh"]].copy()
    table["ts"] = table["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    table.to_csv(out / "chamber_1.csv", sep=";", index=False, float_format="%.2f", encoding="utf-8")
    event_rows = [{"kind": lab.kind, "start": lab.start.isoformat(), "end": lab.end.isoformat()}
                  for lab in scenario.labels + scenario.faults]
    pd.DataFrame(event_rows, columns=("kind", "start", "end")).sort_values("start").to_csv(
        out / "events_truth.csv", sep=";", index=False, encoding="utf-8")
    (out / "batch.json").write_text(json.dumps({
        "name": f"{variety.name}, камера 1", "variety": variety.code, "start": frame["ts"].iloc[0].isoformat(),
        "mass_kg": args.mass, "price_per_kg": args.price, "weighings": weighings,
        "synthetic": {"seed": args.seed, "days": args.days},
        "site": {"name": "Демонстрационное плодохранилище", "timezone": "Europe/Moscow"},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    size_mb = (out / "chamber_1.csv").stat().st_size / 1e6
    print(f"Демо-набор записан в {out}: {len(frame)} измерений за {args.days:g} сут ({size_mb:.1f} МБ), "
          f"событий в сценарии: {len(scenario.labels)}, взвешиваний: {len(weighings)}.")


if __name__ == "__main__":
    main()
