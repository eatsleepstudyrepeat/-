"""База знаний и машина вывода."""

from __future__ import annotations

import copy

import pytest

from coldstore.kb import Engine, KnowledgeBase, KnowledgeBaseError, evaluate, render

FACTS = {
    "coverage": 0.97, "period_days": 120.0, "t_min": -1, "t_max": 0, "rh_min": 90, "rh_max": 95,
    "t_high_count": 3, "t_high_hours": 30.5, "t_high_max": 2.6, "t_low_count": 0, "rh_low_count": 0,
    "rh_high_count": 0, "violation_count": 3, "violation_hours": 30.5, "violation_share": 1.1,
    "n_cooling_failure": 1, "failure_hours": 26.0, "n_power_outage": 0,
    "loss_pct": 1.6, "norm_pct": 1.25, "excess_pct": 0.35,
}


@pytest.fixture()
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


def small_kb(rules: list[dict], parameters: dict | None = None) -> KnowledgeBase:
    return KnowledgeBase.from_dict({"parameters": parameters or {"limit": {"value": 10}}, "rules": rules})


def test_default_knowledge_base_is_consistent(kb):
    assert sum(v.crop == "apple" for v in kb.varieties.values()) == 38 and len(kb.rules) >= 40
    assert {r.group for r in kb.rules} == {"conclusion", "ranking", "ventilation", "alarm"}
    assert kb.param("regime.t_tolerance") == 0.5 and kb.param("нет такого", 7) == 7
    golden = kb.variety("golden_delicious")
    assert golden.limits() == (-1, 0, 90, 95) and kb.k_t(golden) == 58
    assert kb.k_t(kb.variety("lobo")) == kb.param("massloss.k_t_default")
    assert kb.norm_for(golden).code == "apple_winter_cooled"
    assert kb.norm_for(kb.variety("melba")).monthly[9] == 1.2  # осенние сорта
    assert kb.norm_for(golden, cooled=False).code == "apple_winter_uncooled"
    with pytest.raises(KnowledgeBaseError, match="нет сорта"):
        kb.variety("mango")


def test_gala_uses_sourced_regime_without_assuming_loss_norm(kb):
    from coldstore.advice.conclusion import crop_facts

    gala = kb.variety("gala")
    assert gala.limits() == (-1, 1, 90, 95)
    assert "UC Davis" in crop_facts(kb, gala)["standard"]
    assert kb.norm_for(gala) is None
    assert kb.k_t(gala) == kb.k_t(kb.variety("lobo"))


def test_staged_regime_for_jonathan(kb):
    jonathan = kb.variety("jonathan")
    assert jonathan.limits(10)[:2] == (2, 4)
    assert jonathan.limits(45)[:2] == (1, 3)
    assert jonathan.limits(90)[:2] == (0, 2)


def test_yaml_round_trip_keeps_everything(kb):
    again = KnowledgeBase.from_yaml(kb.to_yaml())
    assert again.to_dict() == kb.to_dict()
    assert "Голден Делишес" in kb.to_yaml()  # выгрузка читаема: кириллица не экранируется


def test_validation_reports_all_problems():
    data = {
        "parameters": {"limit": {"value": 10}, "empty": {"title": "без значения"}},
        "varieties": [{"code": "x", "name": "Сорт", "t_min": 3, "t_max": 1, "group": "summer"}],
        "rules": [
            {"id": "A", "group": "g", "title": "t", "when": {"fact": "x", "op": "~", "value": 1}, "then": [{"set": {"y": 1}}]},
            {"id": "A", "group": "g", "title": "t", "when": {"fact": "x", "op": ">", "param": "unknown"},
             "then": [{"fire": {}}]},
            {"id": "B", "group": "g", "title": "t", "when": {"fact": "x", "op": ">", "value": 1},
             "then": [{"set": {"y": {"eval": ["__import__('os')"]}}}]},
        ],
    }
    with pytest.raises(KnowledgeBaseError) as err:
        KnowledgeBase.from_dict(data)
    text = str(err.value)
    for fragment in ("не задано значение", "нижняя граница температуры выше верхней", "autumn или winter",
                     "идентификатор повторяется", "неизвестный параметр «unknown»", "неверное действие",
                     "неизвестная операция «eval»", "неверное условие"):
        assert fragment in text
    with pytest.raises(KnowledgeBaseError, match="YAML"):
        KnowledgeBase.from_yaml("rules: [unclosed")


def test_conditions_and_operators():
    rules = [
        {"id": "in", "group": "g", "title": "", "when": {"fact": "kind", "op": "in", "value": ["a", "b"]},
         "then": [{"set": {"r_in": True}}]},
        {"id": "between", "group": "g", "title": "", "when": {"fact": "x", "op": "between", "value": [1, 5]},
         "then": [{"set": {"r_between": True}}]},
        {"id": "param", "group": "g", "title": "", "when": {"fact": "x", "op": "<", "param": "limit"},
         "then": [{"set": {"r_param": True}}]},
        {"id": "other", "group": "g", "title": "", "when": {"fact": "x", "op": ">", "other": "y"},
         "then": [{"set": {"r_other": True}}]},
        {"id": "combo", "group": "g", "title": "",
         "when": {"all": [{"any": [{"fact": "x", "op": "==", "value": 99}, {"fact": "x", "op": ">=", "value": 3}]},
                          {"not": {"fact": "kind", "op": "==", "value": "c"}},
                          {"fact": "nothing", "op": "missing"}, {"fact": "x", "op": "exists"}]},
         "then": [{"set": {"r_combo": True}}]},
        {"id": "unknown", "group": "g", "title": "", "when": {"fact": "nothing", "op": "<", "value": 5},
         "then": [{"set": {"r_unknown": True}}]},
    ]
    result = Engine(small_kb(rules)).run({"kind": "a", "x": 3, "y": 2})
    assert all(result.facts.get(name) for name in ("r_in", "r_between", "r_param", "r_other", "r_combo"))
    assert "r_unknown" not in result.facts  # о неизвестном факте правило ничего не утверждает
    assert [s.rule_id for s in result.steps] == ["in", "between", "param", "other", "combo"]


def test_expressions_without_eval(kb):
    facts = {"a": 6.0, "b": 4.0}
    assert evaluate({"sum": [{"fact": "a"}, {"fact": "b"}, 1]}, facts, kb) == 11
    assert evaluate({"mul": [{"sub": [{"fact": "a"}, {"fact": "b"}]}, {"param": "regime.t_tolerance"}]}, facts, kb) == 1
    assert evaluate({"clip": [{"div": [{"fact": "a"}, {"fact": "b"}]}, 0, 1]}, facts, kb) == 1
    assert evaluate({"round": [{"div": [{"fact": "a"}, 7]}, 2]}, facts, kb) == 0.86
    assert evaluate({"min": [{"fact": "a"}, {"max": [{"fact": "b"}, 5]}]}, facts, kb) == 5
    assert evaluate({"div": [{"fact": "a"}, 0]}, facts, kb) is None
    assert evaluate({"sum": [{"fact": "a"}, {"fact": "missing"}]}, facts, kb) is None


def test_forward_chaining_reaches_fixed_point():
    rules = [
        {"id": "late", "group": "g", "title": "вывод из вывода", "priority": 100,
         "when": {"fact": "warm", "op": "==", "value": True}, "then": [{"add": {"score": 5}}]},
        {"id": "early", "group": "g", "title": "исходный факт", "priority": 1,
         "when": {"fact": "t", "op": ">", "param": "limit"},
         "then": [{"set": {"warm": True}}, {"add": {"score": {"sub": [{"fact": "t"}, {"param": "limit"}]}}}]},
        {"id": "off", "group": "g", "title": "", "enabled": False,
         "when": {"fact": "t", "op": ">", "value": 0}, "then": [{"add": {"score": 100}}]},
        {"id": "foreign", "group": "other", "title": "",
         "when": {"fact": "t", "op": ">", "value": 0}, "then": [{"add": {"score": 100}}]},
    ]
    result = Engine(small_kb(rules)).run({"t": 12}, "g")
    # Правило late сработало на втором проходе — после того как early добавило факт warm.
    assert [s.rule_id for s in result.steps] == ["early", "late"]
    assert result.facts["score"] == 7 and result.steps[0].asserted == {"warm": True, "score": 2}
    assert len(Engine(small_kb(rules)).run({"t": 5}, "g").steps) == 0


def test_render_is_safe_and_readable(kb):
    facts = {"hours": 30.456, "count": 3, "share": 0.973, "flag": True, "name": "Лобо"}
    assert render("{count} нарушений, {hours:.1f} ч, {share:.0%}, {name}, {flag}", facts, kb) == \
        "3 нарушений, 30,5 ч, 97%, Лобо, да"
    assert render("допуск {regime.t_tolerance} °C, нет: {unknown}", facts, kb) == "допуск 0,5 °C, нет: н/д"
    # Обращения к атрибутам и индексам, возможные в str.format, не выполняются.
    assert render("{name.__class__}", facts, kb) == "н/д"
    assert render("{name[0]} {count!r} {hours:>{count}}", facts, kb) == "{name[0]} {count} {hours}"


def test_conclusion_rules_produce_chain(kb):
    result = Engine(kb).run(FACTS, "conclusion")
    assert result.facts["verdict"] == "noncompliant"
    assert [s.rule_id for s in result.steps] == ["C10", "C11", "C20", "C22", "C92"]
    codes = [o.code for o in result.of_kind("finding")]
    assert codes == ["t_high", "t_high_severe", "cause_failure", "loss_excess"]
    assert "суммарно 30,5 ч" in result.of_kind("finding")[0].text
    chain = result.chain()
    assert chain[0].startswith("1. Правило C10 «Температура воздуха выше допустимой»: verdict не задано; t_high_count = 3 (> 0).")
    stored = result.to_dict()  # в таком виде цепочку сохраняет веб-слой
    assert stored["steps"][1]["conditions"][-1] == {"fact": "t_high_max", "value": 2.6, "op": ">", "expected": 2}


def test_editing_knowledge_base_changes_conclusion_without_code(kb):
    """ТЗ, п. 4.6.2: правка порога в базе знаний меняет заключение, код не трогаем."""
    assert Engine(kb).run(FACTS, "conclusion").facts["verdict"] == "noncompliant"
    kb.set_param("conclusion.severe_t_excess", 5)
    softer = Engine(kb).run(FACTS, "conclusion")
    assert softer.facts["verdict"] == "minor" and "C11" not in [s.rule_id for s in softer.steps]
    with pytest.raises(KnowledgeBaseError, match="нет параметра"):
        kb.set_param("conclusion.unknown", 1)

    data = copy.deepcopy(kb.to_dict())
    next(r for r in data["rules"] if r["id"] == "C10")["enabled"] = False  # технолог отключил правило
    relaxed = Engine(KnowledgeBase.from_dict(data)).run(FACTS, "conclusion")
    assert relaxed.facts["verdict"] == "compliant"


def test_insufficient_data_blocks_other_rules(kb):
    result = Engine(kb).run({**FACTS, "coverage": 0.3}, "conclusion")
    assert result.facts["verdict"] == "insufficient"
    assert [s.rule_id for s in result.steps] == ["C01"]
    assert "обеспечено 30%" in result.of_kind("conclusion")[0].text


def test_coverage_below_limit_is_not_rounded_to_limit(kb):
    result = Engine(kb).run({**FACTS, "coverage": 0.499}, "conclusion")
    assert result.facts["verdict"] == "insufficient"
    assert "49,9%" in result.of_kind("conclusion")[0].text
