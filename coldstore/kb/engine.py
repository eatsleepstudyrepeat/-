"""Машина вывода: прямой вывод по правилам базы знаний.

Исходные факты (числа и признаки, рассчитанные модулями системы)
сопоставляются с условиями правил. Сработавшее правило добавляет новые
факты и выдаёт результаты: замечания, заключения, рекомендации, тревоги.
Вывод повторяется, пока срабатывает хотя бы одно правило (каждое правило
срабатывает не более одного раза). Каждое срабатывание записывается в
цепочку вывода — по ней пользователь видит, на основании каких правил и
фактических значений получен результат (ТЗ, п. 4.6.3).

Условия и выражения правил — это данные (словари), а не программный код:
вычислять их через ``eval`` не требуется и небезопасно.
"""

from __future__ import annotations

import math
import re
import string
from dataclasses import dataclass, field
from typing import Any

from .model import KnowledgeBase, Rule

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_SPEC = re.compile(r"^[<>^+\- ]?\d*(,)?(\.\d+)?[dfs%]?$")
_OP_TITLES = {"==": "=", "!=": "≠", "<": "<", "<=": "≤", ">": ">", ">=": "≥", "in": "из", "not_in": "не из",
              "between": "в пределах", "exists": "задано", "missing": "не задано"}


@dataclass
class Output:
    """Результат, выданный правилом."""

    kind: str  # finding | conclusion | reason | recommendation | alarm
    code: str
    text: str
    level: str = "info"  # info | warning | critical
    rule_id: str = ""


@dataclass
class InferenceStep:
    """Одно срабатывание правила."""

    rule_id: str
    title: str
    group: str
    source: str
    conditions: list[dict[str, Any]]  # выполненные условия: факт, его значение, оператор, с чем сравнивали
    asserted: dict[str, Any]  # новые и изменённые факты
    outputs: list[Output]
    text: str  # объяснение для пользователя

    def to_dict(self) -> dict[str, Any]:
        return {"rule_id": self.rule_id, "title": self.title, "group": self.group, "source": self.source,
                "conditions": self.conditions, "asserted": self.asserted, "text": self.text,
                "outputs": [o.__dict__ for o in self.outputs]}


@dataclass
class Inference:
    """Итог вывода: факты, цепочка сработавших правил, результаты."""

    facts: dict[str, Any]
    steps: list[InferenceStep] = field(default_factory=list)
    outputs: list[Output] = field(default_factory=list)

    def of_kind(self, kind: str) -> list[Output]:
        return [o for o in self.outputs if o.kind == kind]

    def chain(self) -> list[str]:
        """Цепочка вывода в виде строк для показа пользователю."""
        lines = []
        for n, step in enumerate(self.steps, start=1):
            used = "; ".join(
                f"{c['fact']} {_OP_TITLES[c['op']]}" if c["op"] in ("exists", "missing")
                else f"{c['fact']} = {_show(c['value'])} ({_OP_TITLES[c['op']]} {_show(c['expected'])})"
                for c in step.conditions)
            lines.append(f"{n}. Правило {step.rule_id} «{step.title}»: {used}. {step.text}".strip())
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {"facts": {k: _plain(v) for k, v in self.facts.items()},
                "steps": [s.to_dict() for s in self.steps], "outputs": [o.__dict__ for o in self.outputs]}


def _plain(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value.item() if hasattr(value, "item") else value


def _show(value: Any) -> str:
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    if isinstance(value, (list, tuple)):
        return "…".join(_show(v) for v in value) if len(value) == 2 else ", ".join(_show(v) for v in value)
    return str(value)


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def evaluate(expr: Any, facts: dict[str, Any], kb: KnowledgeBase) -> Any:
    """Вычисляет выражение правила: константу либо дерево операций."""
    if not isinstance(expr, dict):
        return expr
    (name, arg), = expr.items()
    if name == "fact":
        return facts.get(arg)
    if name == "param":
        return kb.param(arg)
    values = [evaluate(item, facts, kb) for item in arg]
    if any(_missing(v) for v in values):
        return None
    if name == "sum":
        return sum(values)
    if name == "sub":
        return values[0] - sum(values[1:])
    if name == "mul":
        return math.prod(values)
    if name == "div":
        return values[0] / values[1] if values[1] else None
    if name == "min":
        return min(values)
    if name == "max":
        return max(values)
    if name == "clip":
        return min(max(values[0], values[1]), values[2])
    if name == "round":
        return round(values[0], int(values[1]) if len(values) > 1 else 0)
    raise ValueError(f"Неизвестная операция в правиле: {name}")


def _compare(op: str, left: Any, right: Any) -> bool:
    if op == "exists":
        return not _missing(left)
    if op == "missing":
        return _missing(left)
    if _missing(left) or _missing(right):
        return False  # о неизвестном факте ничего утверждать нельзя
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == "in":
        return left in right
    if op == "not_in":
        return left not in right
    if op == "between":
        return right[0] <= left <= right[1]
    try:
        return {"<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right}[op]
    except TypeError:
        return False


def check(cond: dict[str, Any], facts: dict[str, Any], kb: KnowledgeBase, used: list[dict[str, Any]]) -> bool:
    """Проверяет условие правила; выполненные простые условия добавляются в ``used``."""
    if "all" in cond:
        return all([check(item, facts, kb, used) for item in cond["all"]])
    if "any" in cond:
        return any([check(item, facts, kb, used) for item in cond["any"]])
    if "not" in cond:
        return not check(cond["not"], facts, kb, [])
    left = facts.get(cond["fact"])
    if "param" in cond:
        right = kb.param(cond["param"])
    elif "other" in cond:
        right = facts.get(cond["other"])
    else:
        right = cond.get("value")
    result = _compare(cond["op"], left, right)
    if result:
        used.append({"fact": cond["fact"], "value": _plain(left), "op": cond["op"], "expected": _plain(right)})
    return result


def render(template: str, facts: dict[str, Any], kb: KnowledgeBase) -> str:
    """Подставляет в текст значения фактов и параметров: ``{t_high_hours:.1f}``.

    Допускаются только простые имена и числовые форматы; обращения к
    атрибутам и индексам, возможные в ``str.format``, запрещены.
    """
    parts = []
    for literal, name, spec, conversion in string.Formatter().parse(template):
        parts.append(literal)
        if name is None:
            continue
        if conversion or not _NAME.match(name) or not _SPEC.match(spec or ""):
            parts.append("{" + name + "}")
            continue
        value = facts.get(name, kb.param(name))
        if _missing(value):
            parts.append("н/д")
        elif spec:
            try:
                # Для покрытия долю ниже порога нельзя округлять вверх до самого порога.
                if name == "coverage" and spec == ".0%" and isinstance(value, float):
                    parts.append(f"{value * 100:.8f}".rstrip("0").rstrip(".").replace(".", ",") + "%")
                    continue
                parts.append(format(value, spec).replace(".", ",") if isinstance(value, float) else format(value, spec))
            except (TypeError, ValueError):
                parts.append(_show(value))
        else:
            parts.append(_show(value).replace(".", ",") if isinstance(value, float) else _show(value))
    return "".join(parts)


class Engine:
    """Машина прямого вывода над базой знаний."""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def run(self, facts: dict[str, Any], group: str | None = None, max_passes: int = 30) -> Inference:
        """Выполняет вывод по правилам группы и возвращает результат с цепочкой."""
        result = Inference(dict(facts))
        rules = self.kb.rules_of(group)
        fired: set[str] = set()
        for _ in range(max_passes):
            progress = False
            for rule in rules:
                if rule.id in fired:
                    continue
                used: list[dict[str, Any]] = []
                if not check(rule.when, result.facts, self.kb, used):
                    continue
                fired.add(rule.id)
                progress = True
                result.steps.append(self._fire(rule, used, result))
            if not progress:
                break
        return result

    def _fire(self, rule: Rule, used: list[dict[str, Any]], result: Inference) -> InferenceStep:
        facts = result.facts
        asserted: dict[str, Any] = {}
        outputs: list[Output] = []
        for action in rule.then:
            (name, body), = action.items()
            if name == "set":
                for key, expr in body.items():
                    facts[key] = asserted[key] = _plain(evaluate(expr, facts, self.kb))
            elif name == "add":
                for key, expr in body.items():
                    delta = evaluate(expr, facts, self.kb)
                    if not _missing(delta):
                        facts[key] = asserted[key] = (facts.get(key) or 0) + delta
            elif name == "emit":
                outputs.append(Output(body["kind"], str(body["code"]), render(str(body.get("text", "")), facts, self.kb),
                                      str(body.get("level", "info")), rule.id))
        result.outputs.extend(outputs)
        text = render(rule.explain, facts, self.kb) if rule.explain else "; ".join(o.text for o in outputs)
        return InferenceStep(rule.id, rule.title, rule.group, rule.source, used, asserted, outputs, text)
