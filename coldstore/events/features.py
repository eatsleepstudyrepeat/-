"""Признаки участка-кандидата для классификатора событий.

Каждый участок описывается числами, отражающими физику событий:
длительность и пропуски данных, величина и скорость изменения температуры
воздуха, поведение влажности и точки росы, отклик температуры плода,
время суток и повторяемость (оттайка идёт по расписанию), близость к
состоянию наружного воздуха (проветривание), наличие фаз охлаждения
(отказ холодильной установки).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import physics, quality
from ..readings import seconds
from .detector import Segment

FEATURES = (
    "dur_min", "log_dur", "gap_min", "gap_frac", "n_samples", "step_min", "band",
    "t_exc_hi", "t_exc_lo", "t_mean", "t_end", "t_after_gap", "t_peak_frac", "rise_max", "fall_max", "slope_h",
    "above_frac", "below_frac", "cold_frac", "cyc_ratio",
    "rh_exc_hi", "rh_exc_lo", "rh_mean", "rh_after_gap", "has_rh",
    "dew_max", "dew_min", "dew_mean",
    "tf_exc_hi", "tf_exc_lo", "tf_end", "tf_slope_h", "tf_ratio", "has_fruit",
    "hour_sin", "hour_cos", "work_hours", "prev_start_h", "next_start_h", "tod_dist_min", "n_similar",
    "has_weather", "out_dt", "out_ddew", "conv_t", "conv_dew",
    "recov_min", "undershoot", "trig_stall", "trig_gap", "rebased",
)


def _slope_per_hour(t: np.ndarray, x: np.ndarray) -> float:
    ok = np.isfinite(x)
    if ok.sum() < 3 or t[ok][-1] - t[ok][0] < 60.0:
        return 0.0
    return float(np.polyfit((t[ok] - t[ok][0]) / 3600.0, x[ok], 1)[0])


def _finite(value: float, default: float = 0.0) -> float:
    return float(value) if value is not None and math.isfinite(value) else default


def extract(frame: pd.DataFrame, segments: list[Segment], weather: pd.DataFrame | None = None,
            tz: str = "UTC") -> pd.DataFrame:
    """Таблица признаков: строка на участок, столбцы — ``FEATURES``.

    ``weather`` — наружный воздух в единой модели (необязательно); ``tz`` —
    часовой пояс объекта, нужен для признаков времени суток.
    """
    if "quality" not in frame.columns:
        frame, _ = quality.assess(frame)
    t = seconds(frame)
    ta = np.where(quality.ok_mask(frame, "t_air"), frame["t_air"].to_numpy(dtype=float), np.nan)
    tf = np.where(quality.ok_mask(frame, "t_fruit"), frame["t_fruit"].to_numpy(dtype=float), np.nan)
    rh = np.where(quality.ok_mask(frame, "rh"), frame["rh"].to_numpy(dtype=float), np.nan)
    dew = physics.dew_point(ta, rh)
    step = float(np.median(np.diff(t))) if len(t) > 1 else 60.0
    gap_limit = max(600.0, 3.0 * step)
    if weather is not None and len(weather):
        w_t = seconds(weather)
        w_temp = weather["t_air"].to_numpy(dtype=float)
        w_dew = weather["dew_point"].to_numpy(dtype=float)

    rows: list[dict[str, float]] = []
    starts = np.array([s.start.timestamp() for s in segments])
    for seg in segments:
        t0, t1 = seg.start.timestamp(), seg.end.timestamp()
        i0, i1 = int(np.searchsorted(t, t0, "left")), int(np.searchsorted(t, t1, "right"))
        tt, a, f, r, d = t[i0:i1], ta[i0:i1], tf[i0:i1], rh[i0:i1], dew[i0:i1]
        j0, j1 = int(np.searchsorted(t, t0 - 3 * 3600.0)), int(np.searchsorted(t, t0 - 300.0))
        dur = max(t1 - t0, step)
        hi, lo = seg.base_hi, seg.base_lo
        mid, band = (hi + lo) / 2.0, max(hi - lo, 0.05)
        row = dict.fromkeys(FEATURES, 0.0)
        row.update(dur_min=dur / 60.0, log_dur=math.log1p(dur / 60.0), gap_min=seg.gap_min,
                   gap_frac=min(seg.gap_min * 60.0 / dur, 1.0), n_samples=math.log1p(i1 - i0), step_min=step / 60.0,
                   band=band, trig_stall=float(seg.trigger == "stall"), trig_gap=float(seg.trigger == "gap"),
                   rebased=float(seg.rebased))

        ok = np.isfinite(a)
        if ok.any():
            av, tv = a[ok], tt[ok]
            dev = av - mid
            k_peak = int(np.argmax(np.abs(dev)))
            row.update(t_exc_hi=float(av.max() - hi), t_exc_lo=float(av.min() - lo), t_mean=float(dev.mean()),
                       t_end=float(dev[-1]), t_peak_frac=float((tv[k_peak] - t0) / dur),
                       above_frac=float(np.mean(av > hi + 0.1)), below_frac=float(np.mean(av < lo - 0.1)),
                       cold_frac=float(np.mean(av < lo + 0.5 * band)), slope_h=_slope_per_hour(tv, av),
                       recov_min=float((t1 - tv[k_peak]) / 60.0),
                       undershoot=float(max(lo - av[k_peak:].min(), 0.0)))
            if len(av) > 1:
                dt = np.diff(tv)
                rate = np.diff(av)[dt <= gap_limit] / (dt[dt <= gap_limit] / 60.0)
                if len(rate):
                    row.update(rise_max=float(max(rate.max(), 0.0)), fall_max=float(max(-rate.min(), 0.0)))
            if len(av) >= 5:
                resid = av - np.polyval(np.polyfit(tv - tv[0], av, 1), tv - tv[0])
                row["cyc_ratio"] = float(np.subtract(*np.percentile(resid, [95, 5])) / band)
            if seg.has_gap and len(tv) > 1:
                k_gap = int(np.argmax(np.diff(tv))) + 1  # первая запись после самого длинного разрыва
                row["t_after_gap"] = float(av[k_gap] - hi)
                r_after = r[ok][k_gap]
                if math.isfinite(r_after) and math.isfinite(seg.base_rh_hi):
                    row["rh_after_gap"] = float(r_after - (seg.base_rh_hi + seg.base_rh_lo) / 2.0)

        if np.isfinite(r).any() and math.isfinite(seg.base_rh_hi):
            row.update(has_rh=1.0, rh_exc_hi=float(np.nanmax(r) - seg.base_rh_hi),
                       rh_exc_lo=float(np.nanmin(r) - seg.base_rh_lo),
                       rh_mean=float(np.nanmean(r) - (seg.base_rh_hi + seg.base_rh_lo) / 2.0))
        dew_pre = np.nanmedian(dew[j0:j1]) if j1 > j0 and np.isfinite(dew[j0:j1]).any() else math.nan
        if np.isfinite(d).any() and math.isfinite(dew_pre):
            row.update(dew_max=float(np.nanmax(d) - dew_pre), dew_min=float(np.nanmin(d) - dew_pre),
                       dew_mean=float(np.nanmean(d) - dew_pre))
        if np.isfinite(f).any() and math.isfinite(seg.base_tf_hi):
            fv = f[np.isfinite(f)]
            tf_mid = (seg.base_tf_hi + seg.base_tf_lo) / 2.0
            air_rise = max(row["t_exc_hi"] + band / 2.0, 0.2)
            row.update(has_fruit=1.0, tf_exc_hi=float(fv.max() - seg.base_tf_hi),
                       tf_exc_lo=float(fv.min() - seg.base_tf_lo), tf_end=float(fv[-1] - tf_mid),
                       tf_slope_h=_slope_per_hour(tt, f),
                       tf_ratio=float(np.clip((fv.max() - tf_mid) / air_rise, -3.0, 3.0)))

        local = seg.start.tz_convert(tz)
        hour = local.hour + local.minute / 60.0
        row.update(hour_sin=math.sin(2 * math.pi * hour / 24.0), hour_cos=math.cos(2 * math.pi * hour / 24.0),
                   work_hours=float(7.0 <= hour < 19.0))

        if weather is not None and len(weather):
            t_mid = (t0 + t1) / 2.0
            if w_t[0] - 3600.0 <= t_mid <= w_t[-1] + 3600.0:
                out_dt = float(np.interp(t_mid, w_t, w_temp)) - mid
                out_ddew = _finite(float(np.interp(t_mid, w_t, w_dew)) - dew_pre)
                row.update(has_weather=1.0, out_dt=out_dt, out_ddew=out_ddew)
                if abs(out_dt) >= 1.0:
                    row["conv_t"] = float(np.clip(row["t_mean"] / out_dt, -2.0, 2.0))
                if abs(out_ddew) >= 0.5:
                    row["conv_dew"] = float(np.clip(row["dew_mean"] / out_ddew, -2.0, 2.0))
        rows.append(row)

    table = pd.DataFrame(rows, columns=list(FEATURES))
    if len(table):
        # Признаки повторяемости считаются по всем участкам ряда.
        dur_min = table["dur_min"].to_numpy()
        exc = table["t_exc_hi"].to_numpy()
        prev_h, next_h, tod, similar = [], [], [], []
        for k, s0 in enumerate(starts):
            prev_h.append(min((s0 - starts[k - 1]) / 3600.0, 48.0) if k else 48.0)
            next_h.append(min((starts[k + 1] - s0) / 3600.0, 48.0) if k + 1 < len(starts) else 48.0)
            lag = s0 - starts[(starts < s0) & (starts > s0 - 74 * 3600.0)]
            # Расстояние до начала участка «в то же время» в предыдущие сутки.
            day_dist = np.abs(lag - 86400.0 * np.round(lag / 86400.0))[lag > 12 * 3600.0] if len(lag) else lag
            tod.append(min(float(day_dist.min()) / 60.0, 720.0) if len(day_dist) else 720.0)
            near = (np.abs(starts - s0) <= 26 * 3600.0) & (np.arange(len(starts)) != k)
            ratio = dur_min[near] / max(dur_min[k], 1e-6)
            close = np.abs(exc[near] - exc[k]) <= np.maximum(0.5, 0.4 * abs(exc[k]))
            similar.append(float(np.sum((ratio > 0.6) & (ratio < 1.6) & close)))
        table["prev_start_h"], table["next_start_h"] = prev_h, next_h
        table["tod_dist_min"], table["n_similar"] = tod, similar
    return table.replace([np.inf, -np.inf], 0.0).fillna(0.0)
