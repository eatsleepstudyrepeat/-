"""Культуры в базе знаний: коэффициенты, нормы убыли, заключение для разных культур."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coldstore import massloss, physics
from coldstore.advice import conclude
from coldstore.kb import KnowledgeBase, KnowledgeBaseError
from coldstore.pipeline import BatchInfo, analyze_batch
from coldstore.readings import normalize_frame

START = pd.Timestamp("2025-10-01T00:00:00Z")


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


def series(days: float, t_air: float, rh: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int(days * 288)
    return normalize_frame(pd.DataFrame({
        "ts": pd.date_range(START, periods=n, freq="300s"),
        "t_air": t_air + rng.normal(0, 0.05, n), "rh": rh + rng.normal(0, 0.3, n)}))


def test_fifteen_crops_with_regimes(kb):
    assert len(kb.crops) == 15
    for code in kb.crops:
        assert any(v.crop == code for v in kb.varieties.values()), code
    assert kb.crop(kb.variety("lobo")).name == "Яблоки"
    carrot, garlic = kb.variety("carrot"), kb.variety("garlic")
    assert (carrot.rh_min, carrot.rh_max) == (98, 100) and (garlic.rh_min, garlic.rh_max) == (60, 70)


def test_coefficients_come_from_crop_and_never_from_apples_by_mistake(kb):
    assert kb.k_t(kb.variety("golden_delicious")) == 58  # сорт
    assert kb.k_t(kb.variety("lobo")) == kb.param("massloss.k_t_default")  # яблоки — общий параметр
    assert kb.k_t(kb.variety("carrot")) == 1207 and kb.a_w(kb.variety("carrot")) == 0.99  # культура
    with pytest.raises(KnowledgeBaseError, match="нет коэффициента транспирации"):
        kb.k_t(kb.variety("cucumber"))


def test_respiration_correlation_matches_usda_table(kb):
    """Корреляция Becker, Fricke против сводной таблицы USDA AH-66 (мг CO2/(кг·ч))."""
    apple = kb.crops["apple"]
    assert 3 <= apple.respiration(0) <= 5 and 9 <= apple.respiration(10) <= 17
    assert 5 <= kb.crops["cabbage"].respiration(0) <= 6
    assert kb.crops["garlic"].respiration(0) is None


def test_loss_norms_by_crop_and_climate_group(kb):
    potato = kb.variety("potato")
    assert kb.norm_for(potato).code == "potato_cooled_1"  # группа по умолчанию — параметр базы знаний
    assert kb.norm_for(potato, climate_group=2).monthly[9] == 1.2
    assert kb.norm_for(kb.variety("onion"), climate_group=2).code == "onion_cooled"  # общая для групп
    assert kb.norm_for(kb.variety("pear")).code == "pear_cooled"
    assert kb.norm_for(kb.variety("cucumber")) is None  # для длительного хранения огурцов норм нет


def test_model_reproduces_norm_for_winter_apples(kb):
    """Проверка модели нормативом: при режиме ГОСТ (1 °C, 92 %) расчёт за сентябрь–февраль
    совпадает с суммой норм естественной убыли зимних яблок (2,5 %) с точностью до 10 %."""
    vpd = float(physics.vapor_pressure_deficit(1.0, 92.0, 1.0, 0.98))
    days = (pd.Timestamp("2026-03-01") - pd.Timestamp("2025-09-01")).days
    model = 100 * (1 - np.exp(-kb.k_t(kb.variety("lobo")) * 1e-12 * vpd * days * 86400))
    norm, _ = massloss.norm_for_period("2025-09-01", "2026-03-01", kb.norm_for(kb.variety("lobo")).monthly)
    assert norm == pytest.approx(2.5) and model == pytest.approx(norm, rel=0.1)


def test_conclusion_names_reference_regime_for_other_crops(kb):
    result = conclude(kb, kb.variety("carrot"), series(5, 0.5, 99.0), START)
    assert result.verdict == "compliant" and "справочному режиму" in result.text
    apples = conclude(kb, kb.variety("lobo"), series(5, 0.5, 92.0), START)
    assert "ГОСТ 27819-88" in apples.text


def test_chilling_injury_for_cucumbers(kb):
    result = conclude(kb, kb.variety("cucumber"), series(5, 6.0, 95.0), START)
    codes = [f.code for f in result.findings]
    assert "chilling" in codes and result.verdict == "noncompliant"
    assert "ниже порога холодовой порчи" in next(f.text for f in result.findings if f.code == "chilling")


def test_freezing_risk_by_crop_freezing_point(kb):
    frame = series(5, 0.5, 92.0)
    frame.loc[600:700, "t_air"] = -1.6 + np.random.default_rng(1).normal(0, 0.03, 101)  # 8 ч у точки замерзания (−1,5 °C)
    result = conclude(kb, kb.variety("lobo"), frame, START)
    assert "freezing" in [f.code for f in result.findings]
    assert result.facts["freezing_risk_below"] == -1.0
    assert "могли подмёрзнуть" in next(f.text for f in result.findings if f.code == "freezing")


def test_batch_of_crop_without_coefficient_reports_reason(kb):
    batch = BatchInfo("Огурцы", "cucumber", START, 1000.0, 120.0)
    result = analyze_batch(kb, series(3, 11.0, 95.0), batch, events=[])
    assert result.loss is None and "нет коэффициента транспирации" in result.loss_error
    assert result.conclusion.verdict == "compliant"


def test_extra_loss_brings_saturated_crops_to_norm(kb):
    """Морковь и капусту хранят почти при насыщении: транспирация убыль не объясняет,
    поэтому добавлены прочие потери (оценка по нормам приказа № 252)."""
    start = pd.Timestamp("2025-11-01T00:00:00Z")
    for code, t, rh in (("carrot", 0.5, 99.0), ("cabbage", 0.0, 99.0)):
        rng = np.random.default_rng(0)
        n = 30 * 288
        frame = normalize_frame(pd.DataFrame({"ts": pd.date_range(start, periods=n, freq="300s"),
                                              "t_air": t + rng.normal(0, 0.05, n), "rh": rh + rng.normal(0, 0.3, n)}))
        v = kb.variety(code)
        without = massloss.estimate(frame, start=start, mass_kg=1000, k_t=kb.k_t(v), a_w=kb.a_w(v))
        with_extra = massloss.estimate(frame, start=start, mass_kg=1000, k_t=kb.k_t(v), a_w=kb.a_w(v),
                                       extra_pct_month=kb.extra_loss(v), monthly_norms=kb.norm_for(v).monthly)
        assert without.loss_pct < 0.3 * with_extra.norm_pct
        assert with_extra.loss_pct == pytest.approx(with_extra.norm_pct, rel=0.15)
    assert kb.extra_loss(kb.variety("lobo")) == 0.0
