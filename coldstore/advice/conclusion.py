"""Заключение о соответствии режима хранения ГОСТ 27819-88 (ТЗ, п. 4.1.1.1).

Модуль собирает факты (нарушения режима, распознанные события, потери
массы) и передаёт их машине вывода. Итог — вердикт, перечень сработавших
правил с фактическими значениями и цепочка вывода.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from ..kb import Engine, Inference, KnowledgeBase, Output, Variety
from .hotspot import HotSpot, hot_spot_facts
from .regime import RegimeReport, Violation, check_regime

VERDICT_TITLES = {
    "compliant": "режим соблюдён",
    "minor": "режим соблюдён с замечаниями",
    "noncompliant": "режим не соблюдён",
    "insufficient": "недостаточно данных",
}


@dataclass
class Conclusion:
    verdict: str  # compliant | minor | noncompliant | insufficient
    text: str  # формулировка заключения
    findings: list[Output]  # сработавшие правила с фактическими значениями
    violations: list[Violation]
    facts: dict[str, Any]
    inference: Inference = field(repr=False, default=None)
    condensation: list[Violation] = field(default_factory=list)  # участки конденсации влаги на плодах
    hot_spots: list[HotSpot] = field(default_factory=list)  # очаги нагрева (в т. ч. требующие подтверждения)

    @property
    def verdict_title(self) -> str:
        return VERDICT_TITLES.get(self.verdict, self.verdict)

    def chain(self) -> list[str]:
        """Цепочка вывода: какие правила и по каким значениям привели к заключению."""
        return self.inference.chain()


def event_facts(events: Iterable, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> dict[str, Any]:
    """События для заключения. Сомнительные сбои остаются в списке для проверки."""
    reliable = [
        event for event in events
        if event.kind not in ("cooling_failure", "power_outage") or not getattr(event, "review", "")
    ]
    facts: dict[str, Any] = {}
    names = {"defrost": "defrost", "door": "door", "ventilation": "ventilation",
             "cooling_failure": "failure", "power_outage": "outage"}
    for kind, short in names.items():
        chosen = [e for e in reliable if e.kind == kind and (start is None or e.end >= start)
                  and (end is None or e.start <= end)]
        facts[f"n_{kind}"] = len(chosen)
        facts[f"{short}_hours"] = round(sum((e.end - e.start).total_seconds() for e in chosen) / 3600.0, 2)
    return facts


def crop_facts(kb: KnowledgeBase, variety: Variety) -> dict[str, Any]:
    """Факты о культуре: по какому документу оценивается режим, точка замерзания, порча от холода."""
    crop = kb.crop(variety)
    default_standard = "ГОСТ 27819-88" if variety.crop == "apple" else "справочному режиму хранения (USDA AH-66)"
    return {
        "crop": variety.crop,
        "crop_name": crop.name if crop else variety.crop,
        "standard": variety.standard or default_standard,
        "freezing_point": None if crop is None else crop.freezing_point,
        # ниже этой температуры — риск подмораживания: точка замерзания плюс запас на погрешность датчика
        "freezing_risk_below": None if crop is None or crop.freezing_point is None
        else round(crop.freezing_point + float(kb.param("regime.freeze_margin", 0.5)), 2),
        "chilling_below": None if crop is None else crop.chilling_below,
    }


def loss_facts(loss) -> dict[str, Any]:
    """Факты о потерях массы (``loss`` — результат ``massloss.estimate`` или ``None``)."""
    if loss is None:
        return {}
    return {"loss_pct": round(loss.loss_pct, 3), "loss_kg": round(loss.loss_kg, 1),
            "loss_money": round(loss.loss_money, 2), "calibration": round(loss.calibration, 3),
            "norm_pct": None if loss.norm_pct is None else round(loss.norm_pct, 3),
            "excess_pct": None if loss.excess_pct is None else round(loss.excess_pct, 3)}


def conclude(kb: KnowledgeBase, variety: Variety, frame: pd.DataFrame, start, end=None, events: Iterable = (),
             loss=None, regime: RegimeReport | None = None, tz: str = "UTC",
             hot_spots: Iterable[HotSpot] | None = None) -> Conclusion:
    """Формирует заключение о соответствии режима хранения партии.

    ``hot_spots`` — найденные очаги нагрева (``hotspot.find_hot_spots``); ``None`` —
    в камере один датчик, очаги не искались.
    """
    events = list(events)
    regime = regime or check_regime(frame, variety, kb, start, end, events, tz)
    hot_spots = None if hot_spots is None else list(hot_spots)
    facts = {"variety": variety.name, **crop_facts(kb, variety), **regime.facts(),
             **event_facts(events, regime.start, regime.end), **loss_facts(loss),
             **({} if hot_spots is None else hot_spot_facts(hot_spots))}
    inference = Engine(kb).run(facts, "conclusion")
    verdicts = inference.of_kind("conclusion")
    verdict = inference.facts.get("verdict", "insufficient")
    text = verdicts[0].text if verdicts else "Заключение не сформировано: в базе знаний нет подходящего правила."
    return Conclusion(verdict, text, inference.of_kind("finding"), regime.violations, inference.facts, inference,
                      regime.condensation or [], hot_spots or [])
