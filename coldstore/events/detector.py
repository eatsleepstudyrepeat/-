"""Первая ступень распознавания: поиск участков, где режим камеры нарушен.

В обычном режиме температура воздуха колеблется в полосе, заданной
термостатом; температура плодов и влажность тоже держатся в своих полосах.
Детектор отслеживает границы полос (медленно меняющиеся базовые уровни
верхней и нижней огибающих) и выделяет участок-кандидат, когда

  * температура воздуха, температура плода или влажность выходят за полосу;
  * исчезают фазы охлаждения — температура воздуха долго не опускается в
    нижнюю часть полосы (компрессор не работает);
  * в данных есть пропуск.

Участок заканчивается, когда ряд вернулся в полосу и держится в ней заданное
время. Если установился новый устойчивый режим (например, изменили уставку),
базовые уровни переносятся на него. Что именно произошло на участке, решает
вторая ступень — классификатор (``coldstore.events.classifier``).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import quality
from ..readings import seconds


@dataclass
class DetectorConfig:
    """Настройки детектора (значения по умолчанию подобраны на имитаторе)."""

    base_tau_h: float = 24.0  # сглаживание базовых уровней
    init_hours: float = 24.0  # участок в начале ряда для начальных уровней
    margin_t: float = 0.35  # выход температуры воздуха за полосу, K
    low_band_frac: float = 0.3  # вниз запас больше: глубина фаз охлаждения непостоянна
    margin_tf: float = 0.12  # выход температуры плода за полосу, K
    margin_rh: float = 2.5  # выход влажности за полосу, %
    noise_k: float = 4.0  # запас не меньше noise_k уровней шума датчика
    out_ratio: float = 0.45  # запас возврата в полосу — доля запаса выхода
    confirm_s: float = 100.0  # выход должен длиться не меньше...
    strong_factor: float = 3.0  # ...либо превышать запас во столько раз
    hold_min: float = 15.0  # столько минут в полосе — участок окончен
    stall_min_band: float = 0.4  # признак «нет фаз охлаждения» работает при полосе не уже, K
    stall_frac: float = 0.5
    gap_factor: float = 3.0  # пропуск: разрыв больше gap_factor шагов...
    gap_min_minutes: float = 10.0  # ...и не короче
    backtrack_h: float = 12.0  # на сколько начало участка можно сдвинуть назад
    stationary_h: float = 12.0  # новый режим: полосы двух соседних окон совпадают
    stationary_tol: float = 0.15  # допуск по верхней границе полосы, K
    stationary_tol_lo: float = 0.3  # ...и по нижней (она менее стабильна)
    repeat_count: int = 5  # столько однотипных участков подряд в такт циклам — это новый режим
    repeat_max_ratio: float = 2.5  # ...с интервалом до стольких типичных периодов (после отказа циклы длиннее)
    max_event_days: float = 14.0


@dataclass
class Segment:
    """Участок-кандидат."""

    start: pd.Timestamp
    end: pd.Timestamp
    trigger: str  # t_high | t_low | tf_high | tf_low | rh_high | rh_low | stall | gap
    has_gap: bool
    gap_min: float
    base_hi: float  # полоса температуры воздуха перед участком
    base_lo: float
    base_tf_hi: float  # полоса температуры плода (NaN, если датчика нет)
    base_tf_lo: float
    base_rh_hi: float  # полоса влажности (NaN, если влажность непригодна)
    base_rh_lo: float
    rebased: bool = False  # закрыт переходом на новый режим
    open: bool = False  # ряд закончился раньше участка

    @property
    def duration_min(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0


def cycle_stats(t: np.ndarray, x: np.ndarray) -> tuple[float, float] | None:
    """Период цикла термостата: (медиана, 90-й процентиль), с; ``None``, если циклов не видно.

    Цикл засчитывается, когда ряд опустился в нижнюю треть размаха, а затем
    поднялся в верхнюю (триггер с гистерезисом не реагирует на шум).
    """
    if not np.isfinite(x).any():
        return None
    lo, hi = np.nanpercentile(x, [5, 80])  # верхний уровень берём ниже пиков оттайки
    if hi - lo < 0.15:
        return None
    state = np.where(x > lo + 0.65 * (hi - lo), 1.0, np.where(x < lo + 0.35 * (hi - lo), -1.0, np.nan))
    state = pd.Series(state).ffill().to_numpy()
    ups = t[1:][(state[1:] > 0) & (state[:-1] < 0)]
    if len(ups) < max(4, (t[-1] - t[0]) / (12 * 3600.0)):
        return None
    periods = np.diff(ups)
    return float(np.median(periods)), float(np.percentile(periods, 90))


def cycle_period_s(t: np.ndarray, x: np.ndarray) -> float | None:
    """Типичный (медианный) период цикла термостата, с."""
    stats = cycle_stats(t, x)
    return stats[0] if stats else None


def _noise(x: np.ndarray) -> float:
    d = np.abs(np.diff(x))
    d = d[np.isfinite(d)]
    return 1.4826 * float(np.median(d)) / math.sqrt(2.0) if len(d) else 0.0


def _band(hi_env: np.ndarray, lo_env: np.ndarray, j0: int, j1: int) -> tuple[float, float]:
    """Устойчивая оценка полосы на отрезке: короткие события на неё почти не влияют."""
    hi, lo = hi_env[j0:j1], lo_env[j0:j1]
    if not np.isfinite(hi).any():
        return math.nan, math.nan
    top, bottom = float(np.nanquantile(hi, 0.25)), float(np.nanquantile(lo, 0.75))
    return max(top, bottom), min(top, bottom)


def detect(frame: pd.DataFrame, cfg: DetectorConfig | None = None) -> list[Segment]:
    """Находит участки-кандидаты в ряду измерений (единая модель)."""
    cfg = cfg or DetectorConfig()
    if "quality" not in frame.columns:
        frame, _ = quality.assess(frame)
    rows = np.flatnonzero(quality.ok_mask(frame, "t_air"))
    n = len(rows)
    if n < 20:
        return []
    t = seconds(frame)[rows]
    stamps = frame["ts"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()[rows]
    values = {"t_air": frame["t_air"].to_numpy(dtype=float)[rows]}
    for name in ("t_fruit", "rh"):
        values[name] = np.where(quality.ok_mask(frame, name), frame[name].to_numpy(dtype=float), np.nan)[rows]
        if np.isfinite(values[name]).mean() < 0.5:  # канал почти пуст — не используем
            values[name] = np.full(n, np.nan)

    step = float(np.median(np.diff(t)))
    gap_limit = max(cfg.gap_min_minutes * 60.0, cfg.gap_factor * step)
    gap_before = np.zeros(n, dtype=bool)
    gap_before[1:] = np.diff(t) > gap_limit

    index = pd.to_datetime(t, unit="s")
    smooth = {k: pd.Series(v, index=index).rolling(3, center=True, min_periods=1).median() for k, v in values.items()}
    cycles = cycle_stats(t, smooth["t_air"].to_numpy())
    period = cycles[0] if cycles else None
    p_s = period or 3600.0
    env_s = min(max(1.5 * p_s, 3600.0), 4 * 3600.0)  # окно огибающих
    # Столько времени без фаз охлаждения означает, что компрессор стоит: заметно дольше самых длинных циклов.
    stall_s = min(max(2.5 * (cycles[1] if cycles else p_s), 3.0 * p_s, 2 * 3600.0), 12 * 3600.0)
    rearm_s = max(p_s, 3600.0)
    repeat_s = (cfg.repeat_count + 1.5) * p_s
    env = f"{int(env_s)}s"
    hi_env = {k: s.rolling(env, min_periods=1).max().to_numpy() for k, s in smooth.items()}
    lo_env = {k: s.rolling(env, min_periods=1).min().to_numpy() for k, s in smooth.items()}
    lo_stall = smooth["t_air"].rolling(f"{int(stall_s)}s").min().to_numpy()
    tm = smooth["t_air"].to_numpy()

    margins = {"t_air": cfg.margin_t, "t_fruit": cfg.margin_tf, "rh": cfg.margin_rh}
    m_in = {k: max(margins[k], cfg.noise_k * _noise(values[k])) for k in values}
    m_out = {k: cfg.out_ratio * m_in[k] for k in values}

    j_init0 = int(np.searchsorted(t, t[0] + env_s))
    j_init1 = int(np.searchsorted(t, t[0] + env_s + cfg.init_hours * 3600.0))
    if j_init1 - j_init0 < 5:
        j_init0, j_init1 = 0, n
    base = {k: list(_band(hi_env[k], lo_env[k], j_init0, j_init1)) for k in values}

    ta, tf, rh = values["t_air"].tolist(), values["t_fruit"].tolist(), values["rh"].tolist()
    a_hi_env, a_lo_env = hi_env["t_air"], lo_env["t_air"]
    f_hi_env, f_lo_env = hi_env["t_fruit"], lo_env["t_fruit"]
    r_hi_env, r_lo_env = hi_env["rh"], lo_env["rh"]
    ma, mf, mr = m_in["t_air"], m_in["t_fruit"], m_in["rh"]
    mao, mfo, mro = m_out["t_air"], m_out["t_fruit"], m_out["rh"]
    ah, al = base["t_air"]
    fh, fl = base["t_fruit"]
    rhh, rhl = base["rh"]

    hold_s = cfg.hold_min * 60.0
    back_s = cfg.backtrack_h * 3600.0
    stat_s = cfg.stationary_h * 3600.0
    max_s = cfg.max_event_days * 86400.0
    tau = cfg.base_tau_h * 3600.0
    strong = cfg.strong_factor * ma
    frac = cfg.stall_frac
    stall_possible = period is not None
    segments: list[Segment] = []
    recent: deque[tuple[float, float, str]] = deque()  # (окончание, начало, причина) недавних участков

    def make(i_start: int, i_end: int, **kw) -> Segment:
        i_end = min(max(i_end, i_start + 1), n - 1)
        return Segment(
            start=pd.Timestamp(stamps[i_start]).tz_localize("UTC"), end=pd.Timestamp(stamps[i_end]).tz_localize("UTC"),
            trigger=trigger, has_gap=has_gap, gap_min=gap_s / 60.0, base_hi=z_ah, base_lo=z_al,
            base_tf_hi=z_fh, base_tf_lo=z_fl, base_rh_hi=z_rh, base_rh_lo=z_rl, **kw,
        )

    def rebase(j0: int, j1: int) -> None:
        """Переносит базовые уровни на режим, установившийся на отрезке [j0, j1)."""
        nonlocal ah, al, fh, fl, rhh, rhl
        ah, al = _band(a_hi_env, a_lo_env, j0, j1)
        new_f, new_r = _band(f_hi_env, f_lo_env, j0, j1), _band(r_hi_env, r_lo_env, j0, j1)
        if new_f[0] == new_f[0]:
            fh, fl = new_f
        if new_r[0] == new_r[0]:
            rhh, rhl = new_r

    in_event = False
    pending, pending_kind = -1, ""
    last_end, last_end_i = -math.inf, 0
    seg_start = 0
    trigger = ""
    has_gap = False
    gap_s = 0.0
    inside_since = -1
    next_check = 0.0
    # Температура плода и влажность после события приходят в норму медленно. Чтобы «хвост» не дробился
    # на новые участки, канал снова может открыть участок, только пробыв в полосе не меньше rearm_s.
    tf_armed = rh_armed = True
    tf_in_since = rh_in_since = -1.0
    pk_fh = pk_fl = pk_rh = pk_rl = 0.0  # наибольшие выходы температуры плода и влажности за участок
    rewind_floor = 0
    z_ah = z_al = z_fh = z_fl = z_rh = z_rl = 0.0  # уровни, «замороженные» на время участка
    i = 0
    while i < n:
        ti = t[i]
        a, f, r = ta[i], tf[i], rh[i]  # сравнения с NaN всегда ложны: пустой канал не срабатывает
        gap = gap_before[i]
        if not in_event:
            if not tf_armed:
                if f > fh + mf or f < fl - mf:
                    tf_in_since = -1.0
                elif tf_in_since < 0:
                    tf_in_since = ti
                elif ti - tf_in_since >= rearm_s:
                    tf_armed = True
            if not rh_armed:
                if r < rhl - mr or r > rhh + mr:
                    rh_in_since = -1.0
                elif rh_in_since < 0:
                    rh_in_since = ti
                elif ti - rh_in_since >= rearm_s:
                    rh_armed = True
            calm = ti - last_end >= env_s  # сразу после участка вспомогательные каналы не срабатывают
            excess, kind = 0.0, ""
            mal = max(1.5 * ma, cfg.low_band_frac * (ah - al))
            if a > ah + ma:
                excess, kind = a - ah, "t_high"
            elif a < al - mal:
                excess, kind = (al - a) * ma / mal, "t_low"
            elif calm and tf_armed and f > fh + mf:
                kind = "tf_high"
            elif calm and tf_armed and f < fl - mf:
                kind = "tf_low"
            elif calm and rh_armed and r < rhl - mr:
                kind = "rh_low"
            elif calm and rh_armed and r > rhh + mr:
                kind = "rh_high"
            start = -1
            if gap:
                kind, start = "gap", i - 1
            elif kind:
                if pending < 0:
                    pending, pending_kind = i, kind
                if excess > strong or ti - t[pending] >= cfg.confirm_s:
                    start = pending
                    if not kind.startswith("t_"):  # причина участка — по возможности температура воздуха
                        kind = pending_kind
                    # Начало сдвигается назад, пока ряд был хотя бы немного вне полосы.
                    use_f, use_r = kind.startswith("tf"), kind.startswith("rh")
                    while start > 0 and t[pending] - t[start - 1] <= back_s and not gap_before[start]:
                        ya, yf, yr = ta[start - 1], tf[start - 1], rh[start - 1]
                        if (ya > ah + mao or ya < al - cfg.out_ratio * mal
                                or (use_f and (yf > fh + mfo or yf < fl - mfo))
                                or (use_r and (yr < rhl - mro or yr > rhh + mro))):
                            start -= 1
                        else:
                            break
            else:
                pending = -1
                band = ah - al
                if (stall_possible and band >= cfg.stall_min_band and ti - t[0] >= stall_s
                        and ti - last_end >= stall_s and lo_stall[i] > al + frac * band):
                    kind, start = "stall", i
                    level = al + frac * band
                    while (start > 0 and ti - t[start - 1] <= stall_s + back_s and tm[start - 1] > level
                           and not gap_before[start]):
                        start -= 1
            if start >= 0:
                in_event, pending = True, -1
                seg_start, trigger = max(start, last_end_i), kind
                z_ah, z_al, z_fh, z_fl, z_rh, z_rl = ah, al, fh, fl, rhh, rhl
                has_gap = bool(gap)
                gap_s = float(ti - t[i - 1]) if gap else 0.0
                inside_since = -1
                next_check = t[seg_start] + 2 * stat_s
                pk_fh = pk_fl = pk_rh = pk_rl = 0.0
            elif pending < 0 and i and ti - last_end >= env_s:
                # Обычный режим: базовые уровни медленно следуют за огибающими.
                alpha = 1.0 - math.exp(-min(ti - t[i - 1], 3600.0) / tau)
                ah += alpha * (a_hi_env[i] - ah)
                al += alpha * (a_lo_env[i] - al)
                v = f_hi_env[i]
                if v == v:
                    fh = v if fh != fh else fh + alpha * (v - fh)
                    fl = f_lo_env[i] if fl != fl else fl + alpha * (f_lo_env[i] - fl)
                v = r_hi_env[i]
                if v == v:
                    rhh = v if rhh != rhh else rhh + alpha * (v - rhh)
                    rhl = r_lo_env[i] if rhl != rhl else rhl + alpha * (r_lo_env[i] - rhl)
            i += 1
            continue

        # Внутри участка: сравнение с уровнями, зафиксированными перед его началом.
        if gap:
            has_gap = True
            gap_s += float(ti - t[i - 1])
        band = z_ah - z_al
        # Температура плода и влажность возвращаются в норму медленно, поэтому они удерживают
        # участок лишь до тех пор, пока не вернулись наполовину от наибольшего выхода за полосу.
        e_fh, e_fl, e_rh, e_rl = f - z_fh, z_fl - f, r - z_rh, z_rl - r
        if e_fh > pk_fh:
            pk_fh = e_fh
        if e_fl > pk_fl:
            pk_fl = e_fl
        if e_rh > pk_rh:
            pk_rh = e_rh
        if e_rl > pk_rl:
            pk_rl = e_rl
        out = (gap or a > z_ah + mao or a < z_al - cfg.out_ratio * max(1.5 * ma, cfg.low_band_frac * band)
               or e_fh > max(mf, 0.5 * pk_fh) or e_fl > max(mf, 0.5 * pk_fl)
               or e_rh > max(mr, 0.5 * pk_rh) or e_rl > max(mr, 0.5 * pk_rl)
               or (stall_possible and band >= cfg.stall_min_band and ti - t[seg_start] >= stall_s
                   and lo_stall[i] > z_al + frac * band))
        if out:
            inside_since = -1
        else:
            if inside_since < 0:
                inside_since = i
            if ti - t[inside_since] >= hold_s:
                segments.append(make(seg_start, inside_since))
                in_event, last_end, last_end_i = False, t[inside_since], inside_since
                tf_armed = not (f > fh + mf or f < fl - mf)
                rh_armed = not (r < rhl - mr or r > rhh + mr)
                tf_in_since = rh_in_since = -1.0
                # Однотипные участки, повторяющиеся в такт циклам термостата, — признак того,
                # что сменился сам режим (например, уставка), а не произошли события.
                recent.append((last_end, t[seg_start], trigger))
                while len(recent) > cfg.repeat_count:
                    recent.popleft()
                if stall_possible and len(recent) == cfg.repeat_count and trigger != "gap":
                    gaps = [recent[k + 1][1] - recent[k][1] for k in range(cfg.repeat_count - 1)]
                    if (all(kind == trigger for _, _, kind in recent)
                            and all(0.6 * p_s <= g <= cfg.repeat_max_ratio * p_s for g in gaps)):
                        first = len(segments) - cfg.repeat_count
                        merged = segments[first]
                        merged.end, merged.rebased = segments[-1].end, True
                        del segments[first + 1:]
                        rebase(int(np.searchsorted(t, ti - repeat_s)), i + 1)
                        recent.clear()
                        last_end = -math.inf
                        tf_armed = rh_armed = True
                i += 1
                continue
        duration = ti - t[seg_start]
        if duration >= max_s:
            segments.append(make(seg_start, i, rebased=True))
            rebase(int(np.searchsorted(t, ti - stat_s)), i + 1)
            in_event, last_end, last_end_i = False, -math.inf, i
            tf_armed = rh_armed = True
        elif ti >= next_check:
            # Раз в час проверяем, не установился ли новый устойчивый режим.
            next_check = ti + 3600.0
            j1, j0 = int(np.searchsorted(t, ti - stat_s)), int(np.searchsorted(t, ti - 2 * stat_s))
            now, before = _band(a_hi_env, a_lo_env, j1, i + 1), _band(a_hi_env, a_lo_env, j0, j1)
            steady = (abs(now[0] - before[0]) < cfg.stationary_tol
                      and abs(now[1] - before[1]) < cfg.stationary_tol_lo)
            if steady and (band < cfg.stall_min_band or now[0] - now[1] >= 0.6 * band):
                j_end = max(j0, seg_start + 1)
                segments.append(make(seg_start, j_end, rebased=True))
                rebase(j1, i + 1)
                in_event, last_end, last_end_i = False, -math.inf, j_end
                tf_armed = rh_armed = True
                pending = -1
                recent.clear()
                if j_end >= rewind_floor:
                    # Отрезок после перехода просматривается заново — уже относительно нового режима.
                    rewind_floor = i
                    i = j_end
                    continue
        i += 1
    if in_event:
        segments.append(make(seg_start, n - 1, open=True))
    return segments
