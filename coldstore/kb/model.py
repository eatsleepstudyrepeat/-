"""База знаний: параметры, сорта и нормативы, нормы убыли, правила.

База знаний хранится отдельно от программного кода (ТЗ, п. 4.6.2) — в виде
документа YAML (файл ``default_kb.yaml`` — исходное наполнение). Веб-слой
может держать её в таблицах базы данных и собирать объект через
``KnowledgeBase.from_dict``; ``to_yaml`` даёт выгрузку для резервной копии.

Правило состоит из условия ``when``, действий ``then`` и текста объяснения
``explain``; их разбор и выполнение — в ``coldstore.kb.engine``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).with_name("default_kb.yaml")

OPERATORS = ("==", "!=", "<", "<=", ">", ">=", "in", "not_in", "between", "exists", "missing")
FUNCTIONS = ("sum", "sub", "mul", "div", "min", "max", "clip", "round")
ACTIONS = ("set", "add", "emit")
EMIT_KINDS = ("finding", "conclusion", "reason", "recommendation", "alarm")


class KnowledgeBaseError(Exception):
    """База знаний составлена неверно. Текст содержит перечень ошибок."""


@dataclass
class Parameter:
    name: str
    value: Any = None
    title: str = ""
    unit: str = ""
    source: str = ""
    verified: bool = True  # False — значение требует сверки с первоисточником


@dataclass
class Crop:
    """Культура: свойства, общие для всех её сортов.

    Дыхание задаётся корреляцией Becker, Fricke: выделение CO2, мг/(кг·ч) =
    ``respiration_f · (9/5·T + 32) ^ respiration_g``, T в °C.
    """

    code: str
    name: str
    kind: str = "fruit"  # fruit | vegetable
    k_t: float | None = None  # коэффициент транспирации, нг/(кг·с·Па); None — нет данных
    a_w: float | None = None  # понижение давления пара над поверхностью (VPL)
    respiration_f: float | None = None
    respiration_g: float | None = None
    freezing_point: float | None = None  # °C, начало замерзания
    chilling_below: float | None = None  # ниже этой температуры — порча от холода (холодочувствительные культуры)
    extra_loss_pct_month: float = 0.0  # потери массы, не объяснимые транспирацией (дыхание, зачистка), % в месяц
    extra_loss_note: str = ""  # откуда взята оценка
    ethylene_production: str = ""  # very_low | low | moderate | high | varies
    ethylene_sensitive: bool = False
    storage_groups: list[int] = field(default_factory=list)  # группы совместимости при хранении (UC Davis, 1–7)
    staple: bool = False  # основная культура длительного хранения (зимний запас)
    notes: str = ""
    source: str = ""
    verified: bool = True

    def respiration(self, t: float) -> float | None:
        """Выделение CO2, мг/(кг·ч), при температуре ``t`` °C (None — нет данных)."""
        if self.respiration_f is None or self.respiration_g is None:
            return None
        return float(self.respiration_f * (1.8 * t + 32.0) ** self.respiration_g)


@dataclass
class Variety:
    """Сорт и нормативы режима его хранения."""

    code: str
    name: str
    crop: str = "apple"
    t_min: float = 0.0
    t_max: float = 0.0
    rh_min: float = 90.0
    rh_max: float = 95.0
    shelf_life_months: float = 0.0
    group: str | None = "winter"  # None: группа для норм естественной убыли не установлена
    k_t: float | None = None  # коэффициент транспирации, нг/(кг·с·Па); None — общий по умолчанию
    a_w: float | None = None
    stages: list[dict[str, float]] = field(default_factory=list)  # ступенчатый режим: until_day, t_min, t_max
    source: str = ""
    verified: bool = True
    standard: str = ""  # краткое название основания заключения в дательном падеже

    def limits(self, day: float = 1e9) -> tuple[float, float, float, float]:
        """Границы режима на ``day``-е сутки хранения: (t_min, t_max, rh_min, rh_max)."""
        for stage in self.stages:
            if day < stage.get("until_day", float("inf")):
                return float(stage["t_min"]), float(stage["t_max"]), self.rh_min, self.rh_max
        return self.t_min, self.t_max, self.rh_min, self.rh_max


@dataclass
class LossNorm:
    """Нормы естественной убыли по месяцам хранения, % за месяц."""

    code: str
    title: str
    crop: str
    group: str  # autumn | winter (яблоки) либо any — для всех сортов культуры
    cooled: bool
    monthly: dict[int, float]
    climate_group: int | None = None  # климатическая группа по приказу № 252; None — одинаково для всех групп
    source: str = ""
    verified: bool = True


@dataclass
class Rule:
    id: str
    group: str
    title: str
    when: Any
    then: list[dict[str, Any]]
    explain: str = ""
    priority: int = 0
    enabled: bool = True
    source: str = ""


class KnowledgeBase:
    """База знаний в памяти."""

    def __init__(self, parameters: list[Parameter], varieties: list[Variety], loss_norms: list[LossNorm],
                 rules: list[Rule], title: str = "", version: str = "", crops: list[Crop] | None = None):
        self.title, self.version = title, version
        self.parameters = {p.name: p for p in parameters}
        self.crops = {c.code: c for c in crops or []}
        self.varieties = {v.code: v for v in varieties}
        self.loss_norms = {n.code: n for n in loss_norms}
        self.rules = list(rules)
        errors = self.validate()
        if errors:
            raise KnowledgeBaseError("База знаний содержит ошибки:\n- " + "\n- ".join(errors))

    # --- Загрузка и выгрузка -------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeBase":
        if not isinstance(data, dict):
            raise KnowledgeBaseError("База знаний должна быть словарём с разделами parameters, varieties, rules.")
        try:
            parameters = [Parameter(name=name, **(spec if isinstance(spec, dict) else {"value": spec}))
                          for name, spec in (data.get("parameters") or {}).items()]
            crops = [Crop(**c) for c in data.get("crops") or []]
            varieties = [Variety(**v) for v in data.get("varieties") or []]
            norms = [LossNorm(**{**n, "monthly": {int(k): float(v) for k, v in n.get("monthly", {}).items()}})
                     for n in data.get("loss_norms") or []]
            rules = [Rule(**r) for r in data.get("rules") or []]
        except (TypeError, ValueError) as exc:
            raise KnowledgeBaseError(f"Неверная запись в базе знаний: {exc}") from None
        return cls(parameters, varieties, norms, rules, str(data.get("title", "")), str(data.get("version", "")),
                   crops)

    @classmethod
    def from_yaml(cls, text: str) -> "KnowledgeBase":
        try:
            return cls.from_dict(yaml.safe_load(text))
        except yaml.YAMLError as exc:
            raise KnowledgeBaseError(f"Файл базы знаний не является корректным YAML: {exc}") from None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "KnowledgeBase":
        """Читает базу знаний из файла; без аргумента — исходное наполнение из поставки."""
        return cls.from_yaml(Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))

    def to_dict(self) -> dict[str, Any]:
        def clean(obj) -> dict[str, Any]:
            return {k: v for k, v in asdict(obj).items() if v not in ("", None, [], {}) or k in ("value", "group")}

        return {
            "title": self.title,
            "version": self.version,
            "parameters": {p.name: {k: v for k, v in clean(p).items() if k != "name"} for p in self.parameters.values()},
            "crops": [clean(c) for c in self.crops.values()],
            "varieties": [clean(v) for v in self.varieties.values()],
            "loss_norms": [clean(n) for n in self.loss_norms.values()],
            "rules": [clean(r) for r in self.rules],
        }

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False, width=110)

    # --- Доступ ---------------------------------------------------------------

    def param(self, name: str, default: Any = None) -> Any:
        """Значение параметра; ``default``, если такого параметра нет."""
        p = self.parameters.get(name)
        return default if p is None else p.value

    def set_param(self, name: str, value: Any) -> None:
        """Меняет значение параметра (правка базы знаний из интерфейса)."""
        if name not in self.parameters:
            raise KnowledgeBaseError(f"В базе знаний нет параметра «{name}».")
        self.parameters[name].value = value

    def variety(self, code: str) -> Variety:
        try:
            return self.varieties[code]
        except KeyError:
            raise KnowledgeBaseError(f"В базе знаний нет сорта «{code}».") from None

    def crop(self, variety: Variety) -> Crop | None:
        """Культура сорта (None — в базе знаний нет записи о культуре)."""
        return self.crops.get(variety.crop)

    def norm_for(self, variety: Variety, cooled: bool = True, climate_group: int | None = None) -> LossNorm | None:
        """Таблица норм естественной убыли для сорта: по культуре, группе сортов и климатической группе.

        Если климатическая группа объекта не задана, берётся параметр ``massloss.climate_group``.
        """
        climate_group = climate_group if climate_group is not None else self.param("massloss.climate_group")
        fitting = [n for n in self.loss_norms.values()
                   if n.crop == variety.crop and n.group in (variety.group, "any") and n.cooled == cooled
                   and n.climate_group in (None, climate_group)]
        fitting.sort(key=lambda n: n.climate_group is None)  # сначала таблица именно для этой группы
        return fitting[0] if fitting else None

    def rules_of(self, group: str | None = None) -> list[Rule]:
        """Включённые правила группы в порядке применения: по убыванию приоритета."""
        chosen = [r for r in self.rules if r.enabled and (group is None or r.group == group)]
        return sorted(chosen, key=lambda r: -r.priority)

    def k_t(self, variety: Variety) -> float:
        """Коэффициент транспирации: сорта, затем культуры; для яблок — общий параметр.

        Для другой культуры без коэффициента расчёт невозможен: подставлять число от
        яблок нельзя (у моркови, например, он почти в 30 раз больше).
        """
        if variety.k_t is not None:
            return float(variety.k_t)
        crop = self.crop(variety)
        if crop is not None and crop.k_t is not None:
            return float(crop.k_t)
        if variety.crop == "apple":
            return float(self.param("massloss.k_t_default", 42.0))
        raise KnowledgeBaseError(
            f"Для культуры «{crop.name if crop else variety.crop}» в базе знаний нет коэффициента транспирации: "
            "потери массы можно оценить только по контрольным взвешиваниям."
        )

    def extra_loss(self, variety: Variety) -> float:
        """Потери массы сверх транспирации, % в месяц (0 — модель транспирации их объясняет)."""
        crop = self.crop(variety)
        return float(crop.extra_loss_pct_month) if crop is not None else 0.0

    def a_w(self, variety: Variety) -> float:
        if variety.a_w is not None:
            return float(variety.a_w)
        crop = self.crop(variety)
        if crop is not None and crop.a_w is not None:
            return float(crop.a_w)
        return float(self.param("massloss.a_w_default", 0.98))

    # --- Проверка -------------------------------------------------------------

    def validate(self) -> list[str]:
        """Возвращает перечень ошибок (пустой, если база знаний корректна)."""
        errors: list[str] = []
        for p in self.parameters.values():
            if p.value is None:
                errors.append(f"параметр «{p.name}»: не задано значение")
        for c in self.crops.values():
            where = f"культура «{c.name or c.code}»"
            if c.k_t is not None and c.k_t <= 0:
                errors.append(f"{where}: коэффициент транспирации должен быть больше нуля")
            if c.a_w is not None and not 0 < c.a_w <= 1:
                errors.append(f"{where}: понижение давления пара должно быть в пределах 0…1")
            if (c.respiration_f is None) != (c.respiration_g is None):
                errors.append(f"{where}: коэффициенты дыхания f и g задаются вместе")
        for v in self.varieties.values():
            where = f"сорт «{v.name or v.code}»"
            if v.t_min > v.t_max:
                errors.append(f"{where}: нижняя граница температуры выше верхней")
            if not 0 <= v.rh_min <= v.rh_max <= 100:
                errors.append(f"{where}: границы влажности должны быть в пределах 0…100 % и по возрастанию")
            if v.group not in (None, "autumn", "winter"):
                errors.append(f"{where}: группа должна быть autumn или winter либо не задана")
            if self.crops and v.crop not in self.crops:
                errors.append(f"{where}: культура «{v.crop}» не описана в разделе crops")
            if v.k_t is not None and v.k_t <= 0:
                errors.append(f"{where}: коэффициент транспирации должен быть больше нуля")
            for stage in v.stages:
                if not {"t_min", "t_max"} <= set(stage) or stage["t_min"] > stage["t_max"]:
                    errors.append(f"{where}: неверная ступень режима {stage}")
        for n in self.loss_norms.values():
            if any(not 1 <= m <= 12 or pct < 0 for m, pct in n.monthly.items()):
                errors.append(f"нормы «{n.title or n.code}»: месяц должен быть 1…12, норма — неотрицательной")
        seen: set[str] = set()
        for r in self.rules:
            where = f"правило {r.id}"
            if r.id in seen:
                errors.append(f"{where}: идентификатор повторяется")
            seen.add(r.id)
            errors.extend(f"{where}: {msg}" for msg in self._check_condition(r.when))
            if not isinstance(r.then, list) or not r.then:
                errors.append(f"{where}: не заданы действия")
                continue
            for action in r.then:
                errors.extend(f"{where}: {msg}" for msg in self._check_action(action))
        return errors

    def _check_condition(self, cond: Any) -> list[str]:
        if not isinstance(cond, dict) or not cond:
            return ["условие должно быть словарём"]
        if "all" in cond or "any" in cond:
            items = cond.get("all", cond.get("any"))
            if not isinstance(items, list) or not items:
                return ["в all/any нужен непустой список условий"]
            return [msg for item in items for msg in self._check_condition(item)]
        if "not" in cond:
            return self._check_condition(cond["not"])
        if "fact" not in cond or cond.get("op") not in OPERATORS:
            return [f"неверное условие {cond}: нужны fact и op из {', '.join(OPERATORS)}"]
        if cond["op"] in ("exists", "missing"):
            return []
        sides = [k for k in ("value", "param", "other") if k in cond]
        if len(sides) != 1:
            return [f"в условии для «{cond['fact']}» нужно ровно одно из value, param, other"]
        if "param" in cond and cond["param"] not in self.parameters:
            return [f"в условии для «{cond['fact']}» использован неизвестный параметр «{cond['param']}»"]
        if cond["op"] == "between" and not (isinstance(cond.get("value"), list) and len(cond["value"]) == 2):
            return [f"условие between для «{cond['fact']}» требует value из двух чисел"]
        return []

    def _check_expr(self, expr: Any) -> list[str]:
        if not isinstance(expr, dict):
            return []  # число, строка или логическое значение
        if len(expr) != 1:
            return [f"выражение {expr} должно содержать одну операцию"]
        (name, arg), = expr.items()
        if name == "fact":
            return []
        if name == "param":
            return [] if arg in self.parameters else [f"неизвестный параметр «{arg}»"]
        if name not in FUNCTIONS or not isinstance(arg, list) or not arg:
            return [f"неизвестная операция «{name}» (допустимы: {', '.join(FUNCTIONS)}, fact, param)"]
        return [msg for item in arg for msg in self._check_expr(item)]

    def _check_action(self, action: Any) -> list[str]:
        if not isinstance(action, dict) or len(action) != 1 or next(iter(action)) not in ACTIONS:
            return [f"неверное действие {action}: допустимы {', '.join(ACTIONS)}"]
        (name, body), = action.items()
        if not isinstance(body, dict) or not body:
            return [f"действие {name} должно содержать словарь"]
        if name == "emit":
            if body.get("kind") not in EMIT_KINDS or not body.get("code"):
                return [f"действие emit требует kind из {', '.join(EMIT_KINDS)} и code"]
            return []
        return [msg for expr in body.values() for msg in self._check_expr(expr)]
