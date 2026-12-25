"""Рекомендация по очерёдности реализации партий (ТЗ, п. 4.1.1.1).

Для каждой партии по правилам базы знаний набирается балл срочности:
учитываются остаток предельного срока хранения, убыль массы относительно
нормы, нарушения режима, недавние отказы охлаждения. Партии выдаются по
убыванию балла; сработавшие правила служат обоснованием места в списке.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from ..kb import Engine, Inference, KnowledgeBase, Output, Variety
from .conclusion import loss_facts

DAYS_PER_MONTH = 30.4


@dataclass
class RankedBatch:
    batch_id: Any
    name: str
    position: int  # место в очереди на реализацию, с 1
    score: float
    reasons: list[Output]  # обоснование
    facts: dict[str, Any]
    inference: Inference = field(repr=False, default=None)

    def chain(self) -> list[str]:
        return self.inference.chain()


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def batch_facts(variety: Variety, start, now, loss=None, conclusion=None, events: Iterable = (),
                t_now: float | None = None) -> dict[str, Any]:
    """Факты о партии для правил очерёдности."""
    start, now = _utc(start), _utc(now)
    storage_days = (now - start).total_seconds() / 86400.0
    shelf_days = variety.shelf_life_months * DAYS_PER_MONTH
    facts: dict[str, Any] = {
        "variety": variety.name, "storage_days": round(storage_days, 1), "shelf_life_days": round(shelf_days, 0),
        "shelf_left_days": round(shelf_days - storage_days, 1), "shelf_over_days": round(storage_days - shelf_days, 1),
        "shelf_used_share": round(storage_days / shelf_days, 3) if shelf_days > 0 else None,
        "n_cooling_failure_30d": sum(1 for e in events if e.kind == "cooling_failure"
                                     and e.end >= now - pd.Timedelta(days=30)),
        **loss_facts(loss),
    }
    if loss is not None and len(loss.daily) and "norm_pct" in loss.daily:
        # Темп убыли за последние 30 суток относительно нормы за те же сутки.
        tail = loss.daily.iloc[-min(31, len(loss.daily)):]
        norm = tail["norm_pct"].iloc[-1] - tail["norm_pct"].iloc[0]
        if norm > 0:
            facts["loss_rate_ratio"] = round(float((tail["loss_pct"].iloc[-1] - tail["loss_pct"].iloc[0]) / norm), 2)
    if conclusion is not None:
        facts["verdict"] = conclusion.verdict
        facts["violation_share"] = conclusion.facts.get("violation_share", 0.0)
        for key in ("condensation_hours", "hot_spot_count", "hot_spot_sensors"):
            if conclusion.facts.get(key) is not None:
                facts[key] = conclusion.facts[key]
    if t_now is not None:
        facts["t_excess_now"] = round(t_now - variety.limits(storage_days)[1], 2)
    return facts


def rank(kb: KnowledgeBase, batches: Iterable[tuple[Any, str, dict[str, Any]]]) -> list[RankedBatch]:
    """Ранжирует партии. ``batches`` — тройки (идентификатор, название, факты из ``batch_facts``)."""
    engine = Engine(kb)
    ranked = []
    for batch_id, name, facts in batches:
        inference = engine.run(facts, "ranking")
        ranked.append(RankedBatch(batch_id, name, 0, round(float(inference.facts.get("score") or 0.0), 1),
                                  inference.of_kind("reason"), inference.facts, inference))
    ranked.sort(key=lambda b: (-b.score, b.facts.get("shelf_left_days", 0.0)))
    for position, batch in enumerate(ranked, start=1):
        batch.position = position
    return ranked
