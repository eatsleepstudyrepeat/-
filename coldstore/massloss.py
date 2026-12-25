"""Оценка потерь массы партии по модели транспирации.

Скорость убыли массы пропорциональна массе и движущей силе — дефициту
давления водяного пара между поверхностью плода и воздухом:

    dm/dt = −k_t · m · VPD,    VPD = a_w · p_s(T_плода) − (RH/100) · p_s(T_воздуха),

где ``k_t`` — коэффициент транспирации сорта, ``a_w`` — понижение давления
пара над поверхностью плода, ``p_s`` — давление насыщенного пара (формула
Магнуса). Отсюда ``m(t) = m0 · exp(−k_t · ∫VPD dt)``. Если температура плода
не измеряется, вместо неё берётся температура воздуха.

Коэффициент уточняется по контрольным взвешиваниям: подбирается множитель
``c`` к ``k_t`` методом наименьших квадратов, после чего сообщается
расхождение расчётной и измеренной убыли до и после уточнения
(ТЗ, пп. 4.1.1.1, 4.1.1.3). Результат сопоставляется с нормой естественной убыли.
"""

from __future__ import annotations

import calendar
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import physics, quality
from .readings import seconds

NG = 1e-12  # нг/(кг·с·Па) -> кг/(кг·с·Па)


class InsufficientDataError(Exception):
    """Достоверных данных меньше допустимого — расчёт запрещён (ТЗ, п. 4.2.2)."""


@dataclass(frozen=True)
class Weighing:
    """Контрольное взвешивание: момент и измеренная убыль в долях начальной массы."""

    ts: pd.Timestamp
    loss_frac: float

    @classmethod
    def from_masses(cls, ts, initial_kg: float, current_kg: float) -> "Weighing":
        """Убыль по массе контрольной пробы при закладке и при взвешивании."""
        if initial_kg <= 0 or current_kg <= 0:
            raise ValueError("Масса должна быть больше нуля.")
        return cls(_utc(ts), 1.0 - current_kg / initial_kg)


@dataclass
class MassLossResult:
    """Результат расчёта потерь массы партии."""

    start: pd.Timestamp
    end: pd.Timestamp
    mass0_kg: float
    k_t: float  # использованный коэффициент транспирации, нг/(кг·с·Па), с учётом уточнения
    k_t_base: float  # коэффициент из базы знаний
    calibration: float  # множитель уточнения (1 — взвешиваний нет)
    coverage: float  # доля периода, обеспеченная достоверными измерениями
    loss_frac: float
    loss_kg: float
    loss_pct: float
    loss_money: float
    mean_vpd_pa: float
    norm_pct: float | None = None  # норма естественной убыли за тот же срок, %
    norm_complete: bool = True  # False — для части месяцев нормы в таблице нет
    weighings: list[dict[str, Any]] = field(default_factory=list)
    rmse_before: float | None = None  # расхождение расчёта и взвешиваний, процентные пункты
    rmse_after: float | None = None
    daily: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    extra_pct_month: float = 0.0  # заданные потери, не связанные с транспирацией, % в месяц

    @property
    def excess_pct(self) -> float | None:
        """Превышение нормы, процентные пункты (отрицательное — убыль в пределах нормы)."""
        return None if self.norm_pct is None else self.loss_pct - self.norm_pct

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "daily"}
        out["start"], out["end"] = self.start.isoformat(), self.end.isoformat()
        out["excess_pct"] = self.excess_pct
        return out


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def monthly_rate_pct(k_t: float, vpd_pa: float, days: float = 30.0) -> float:
    """Убыль за ``days`` суток при постоянном дефиците давления пара, %."""
    return 100.0 * (1.0 - math.exp(-k_t * NG * vpd_pa * days * 86400.0))


def norm_for_period(start, end, monthly: dict[int, float]) -> tuple[float, bool]:
    """Норма естественной убыли за период, %, и признак полноты таблицы.

    ``monthly`` — нормы по календарным месяцам (номер месяца -> % за месяц).
    За неполный месяц норма берётся пропорционально числу суток хранения.
    """
    start, end = _utc(start), _utc(end)
    total, complete = 0.0, True
    cursor = start
    while cursor < end:
        days_in_month = calendar.monthrange(cursor.year, cursor.month)[1]
        month_end = (cursor.normalize().replace(day=1) + pd.offsets.MonthBegin(1))
        stop = min(end, month_end)
        share = (stop - cursor).total_seconds() / (days_in_month * 86400.0)
        if cursor.month in monthly:
            total += float(monthly[cursor.month]) * share
        else:
            complete = False
        cursor = stop
    return total, complete


def estimate(frame: pd.DataFrame, *, start, mass_kg: float, k_t: float, end=None, a_w: float = 0.98,
             price_per_kg: float = 0.0, weighings: Iterable[Weighing] = (),
             monthly_norms: dict[int, float] | None = None, min_coverage: float = 0.5,
             gap_minutes: float = 10.0, tz: str = "UTC", extra_pct_month: float = 0.0) -> MassLossResult:
    """Рассчитывает потери массы партии за период хранения.

    ``frame`` — измерения камеры в единой модели (желательно с оценкой
    достоверности); ``start`` — дата закладки; ``k_t`` — коэффициент
    транспирации в нг/(кг·с·Па). Недостоверные участки и пропуски
    восполняются средним дефицитом давления пара за те же сутки (а если
    суток почти нет — за весь период). При доле достоверных данных ниже
    ``min_coverage`` расчёт не выполняется.

    ``extra_pct_month`` — потери, не связанные с транспирацией (дыхание, зачистка),
    % в месяц: для культур, которые хранят почти при насыщении (морковь, капуста),
    транспирация их почти не объясняет. Взвешивания уточняют общий множитель.
    """
    if mass_kg <= 0:
        raise ValueError("Масса партии должна быть больше нуля.")
    if k_t < 0 or (k_t == 0 and extra_pct_month <= 0):
        raise ValueError("Коэффициент транспирации должен быть больше нуля.")
    if "quality" not in frame.columns:
        frame, _ = quality.assess(frame)
    start = _utc(start)
    end = _utc(end) if end is not None else (frame["ts"].iloc[-1] if len(frame) else start)
    if end <= start:
        raise InsufficientDataError("Период хранения пуст: нет измерений после даты закладки.")
    t_all = seconds(frame)
    t0, t1 = start.timestamp(), end.timestamp()
    sel = (t_all >= t0) & (t_all <= t1)
    t = t_all[sel]
    if len(t) < 2:
        raise InsufficientDataError("За период хранения партии нет измерений.")

    ok_air = quality.ok_mask(frame, "t_air")[sel] & quality.ok_mask(frame, "rh")[sel]
    t_fruit = np.where(quality.ok_mask(frame, "t_fruit")[sel], frame["t_fruit"].to_numpy(dtype=float)[sel], np.nan)
    vpd = physics.vapor_pressure_deficit(frame["t_air"].to_numpy(dtype=float)[sel],
                                         frame["rh"].to_numpy(dtype=float)[sel], t_fruit, a_w)
    vpd = np.where(ok_air, vpd, np.nan)

    # Интервалы между записями; первый и последний дополняют период до его границ.
    edges = np.concatenate(([t0], t, [t1]))
    dt = np.diff(edges)  # dt[0] — от начала периода до первой записи, dt[i+1] — после записи i
    value = np.concatenate(([np.nan], vpd))
    step = float(np.median(np.diff(t)))
    gap_limit = max(gap_minutes * 60.0, 3.0 * step)
    valid = np.isfinite(value) & (dt <= gap_limit)
    covered = float(dt[valid].sum())
    coverage = covered / (t1 - t0)
    if coverage < min_coverage:
        # Даже непосредственно под порогом сообщение не должно показывать равенство.
        limit = f"{100 * min_coverage:g}".replace(".", ",")
        percent = round(100 * coverage, 2)
        shown = f"{percent:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        detail = f"{shown} % при минимуме {limit} %" if percent < 100 * min_coverage else f"менее {limit} %"
        raise InsufficientDataError(
            f"Достоверные измерения охватывают {detail} периода хранения: расчёт потерь массы невозможен."
        )
    mean_vpd = float((value[valid] * dt[valid]).sum() / covered)

    # Интервалы дополнительно делятся по границам суток (в часовом поясе объекта),
    # чтобы длинный пропуск распределился по всем суткам, на которые он приходится.
    midnights = pd.date_range(start.tz_convert(tz).normalize(), end.tz_convert(tz), freq="D")
    cuts = np.array([d.timestamp() for d in midnights])
    fine = np.unique(np.concatenate((edges, cuts[(cuts > t0) & (cuts < t1)])))
    source = np.searchsorted(edges, fine[:-1], side="right") - 1
    edges, dt, valid, value = fine, np.diff(fine), valid[source], value[source]
    left = pd.to_datetime(edges[:-1], unit="s", utc=True).tz_convert(tz)
    day = left.normalize()
    stats = pd.DataFrame({"day": day, "dt": dt, "ok": valid, "w": np.where(valid, value * dt, 0.0)})
    per_day = stats.groupby("day").agg(total=("dt", "sum"), w=("w", "sum"))
    per_day["covered"] = stats[stats.ok].groupby("day")["dt"].sum().reindex(per_day.index).fillna(0.0)
    per_day["coverage"] = per_day["covered"] / per_day["total"]
    day_mean = np.where(per_day["coverage"] >= 0.25, per_day["w"] / per_day["covered"].replace(0.0, np.nan), mean_vpd)
    fill = pd.Series(day_mean, index=per_day.index).reindex(day).to_numpy()
    effective = np.where(valid, value, fill)
    integral = np.concatenate(([0.0], np.cumsum(effective * dt)))  # ∫VPD dt на границах интервалов, Па·с

    # Показатель экспоненты: транспирация k·∫VPD dt плюс прочие потери e·(t − t0).
    k_base = k_t * NG
    e_rate = -math.log(1.0 - extra_pct_month / 100.0) / (30 * 86400.0) if extra_pct_month > 0 else 0.0

    def exponent(at):
        at = np.asarray(at, dtype=float)
        return k_base * np.interp(at, edges, integral) + e_rate * (at - t0)

    # Уточнение по контрольным взвешиваниям: общий множитель к показателю.
    calibration, rows, rmse_before, rmse_after = 1.0, [], None, None
    used = [w for w in weighings if t0 < _utc(w.ts).timestamp() <= t1 and 0.0 < w.loss_frac < 1.0]
    if used:
        x = exponent([_utc(w.ts).timestamp() for w in used])
        y = -np.log(1.0 - np.array([w.loss_frac for w in used]))
        if float(np.dot(x, x)) > 0:
            calibration = float(np.clip(np.dot(x, y) / np.dot(x, x), 0.2, 5.0))
        measured = 100.0 * np.array([w.loss_frac for w in used])
        before, after = 100.0 * (1.0 - np.exp(-x)), 100.0 * (1.0 - np.exp(-calibration * x))
        rmse_before = float(np.sqrt(np.mean((before - measured) ** 2)))
        rmse_after = float(np.sqrt(np.mean((after - measured) ** 2)))
        rows = [{"ts": _utc(w.ts).isoformat(), "measured_pct": round(float(m), 3),
                 "calculated_pct": round(float(b), 3), "calibrated_pct": round(float(a), 3),
                 "difference_pct": round(float(a - m), 3)}
                for w, m, b, a in zip(used, measured, before, after)]
    # Суточная таблица: накопленная убыль на конец каждых суток.
    bounds = np.array([(d + pd.Timedelta(days=1)).timestamp() for d in per_day.index])
    bounds = np.minimum(bounds, t1)
    cum = np.interp(bounds, edges, integral)
    loss_cum = 1.0 - np.exp(-calibration * exponent(bounds))
    daily = pd.DataFrame({
        "date": [d.date() for d in per_day.index],
        "coverage": per_day["coverage"].round(3).to_numpy(),
        "vpd_pa": np.round(np.diff(np.concatenate(([0.0], cum))) / per_day["total"].to_numpy(), 2),
        "loss_pct": np.round(100.0 * loss_cum, 4),
        "loss_kg": np.round(mass_kg * loss_cum, 2),
        "mass_kg": np.round(mass_kg * (1.0 - loss_cum), 2),
    })
    norm_pct, norm_complete = None, True
    if monthly_norms:
        norm_pct, norm_complete = norm_for_period(start, end, monthly_norms)
        daily["norm_pct"] = [round(norm_for_period(start, pd.Timestamp(b, unit="s", tz="UTC"), monthly_norms)[0], 4)
                             for b in bounds]

    loss_frac = float(1.0 - math.exp(-calibration * float(exponent(t1))))
    return MassLossResult(
        start=start, end=end, mass0_kg=float(mass_kg), k_t=k_t * calibration, k_t_base=float(k_t),
        calibration=calibration, coverage=coverage, loss_frac=loss_frac, loss_kg=mass_kg * loss_frac,
        loss_pct=100.0 * loss_frac, loss_money=mass_kg * loss_frac * price_per_kg, mean_vpd_pa=mean_vpd,
        norm_pct=norm_pct, norm_complete=norm_complete, weighings=rows, rmse_before=rmse_before,
        rmse_after=rmse_after, daily=daily, extra_pct_month=float(extra_pct_month),
    )
