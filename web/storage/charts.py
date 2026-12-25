"""Данные для графиков SVG с сохранением экстремумов и разрывов ряда."""

import numpy as np

from coldstore import quality, readings

_LEFT, _RIGHT, _TOP, _BOTTOM = 54, 876, 12, 201
_BUCKETS = 200


def _points(values):
    """Для отображения оставляет начало, конец, минимум и максимум блока."""
    indexes = set()
    for block in np.array_split(np.arange(len(values)), min(_BUCKETS, len(values))):
        valid = block[np.isfinite(values[block])]
        if valid.size:
            indexes.update((valid[0], valid[-1], valid[values[valid].argmin()], valid[values[valid].argmax()]))
    return sorted(indexes)


def build_chart(frame, channels, start, end, *, highlight=None):
    """Строит линии нескольких каналов с общей шкалой значений."""
    if frame.empty:
        return None
    values_by_channel = {}
    for key, label, color in channels:
        values = frame[key].to_numpy(dtype=float)
        valid = (quality.ok_mask(frame, "rh") & quality.ok_mask(frame, "t_air") if key == "dew_point"
                 else quality.ok_mask(frame, key))
        valid = valid & np.isfinite(values)
        if valid.any():
            values_by_channel[(label, color)] = np.where(valid, values, np.nan)
    if not values_by_channel:
        return None

    timestamps = readings.seconds(frame)
    span = max((end - start).total_seconds(), 1.0)
    x = _LEFT + (_RIGHT - _LEFT) * (timestamps - start.timestamp()) / span
    low = min(float(np.nanmin(values)) for values in values_by_channel.values())
    high = max(float(np.nanmax(values)) for values in values_by_channel.values())
    padding = max((high - low) * 0.08, 0.2)
    low, high = low - padding, high + padding
    breaks = (frame["quality"].to_numpy(dtype=int) & int(quality.Flag.GAP_BEFORE)) != 0

    def y(value):
        return _BOTTOM - (_BOTTOM - _TOP) * (value - low) / (high - low)

    series = []
    for (label, color), values in values_by_channel.items():
        # Если в прореженный ряд не попала битая запись, линия всё равно прервётся.
        runs = np.cumsum(breaks | ~np.isfinite(values))
        previous = None
        commands = []
        for idx in _points(values):
            position = f"{x[idx]:.1f} {y(values[idx]):.1f}"
            if runs[idx] != previous:
                commands.append(f"M {position} h 0.1")
            else:
                commands.append(f"L {position}")
            previous = runs[idx]
        series.append({"label": label, "color": color, "path": " ".join(commands)})
    ticks = [{"y": f"{y(value):.1f}", "value": float(value)} for value in np.linspace(low, high, 5)]
    band = None
    if highlight is not None:
        left, right = (max(start, highlight[0]), min(end, highlight[1]))
        if left <= right:
            offset = (_RIGHT - _LEFT) * (left - start).total_seconds() / span
            width = (_RIGHT - _LEFT) * (right - left).total_seconds() / span
            band = {"x": f"{_LEFT + offset:.1f}", "width": f"{max(width, 2.0):.1f}"}
    return {"series": series, "ticks": ticks, "highlight": band}
