"""Страница для ручной проверки участков на реальных данных (Mendeley).

Для выбранных рядов выгружает каждый участок, найденный детектором: график
температуры воздуха, температуры плодов и влажности за 3 ч до и после
участка, метку из журнала или правила (если есть) и ответ модели. На
странице у каждого участка есть выбор правильного класса; кнопка внизу
сохраняет ответы в CSV. Этот CSV — ручная разметка: её можно подать в
обучение и, главное, в проверку качества (см. ``coldstore.datasets.mendeley``).

Страница — один HTML-файл без внешних библиотек, открывается в любом браузере.

Запуск из корня проекта:
    python scripts/review_segments.py --series t5.LoraS t5.LoraR t2.LoraK --out review/segments.html
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coldstore import quality  # noqa: E402
from coldstore.datasets import mendeley  # noqa: E402
from coldstore.events import CLASSES, TITLES, default_classifier  # noqa: E402
from coldstore.events.classifier import label_segments  # noqa: E402
from coldstore.events.detector import detect  # noqa: E402
from coldstore.events.features import extract  # noqa: E402

W, H, PAD = 560, 150, 4
COLORS = {"t_air": "#1f6fb2", "t_fruit": "#c0392b", "rh": "#2e8b57"}


def polyline(t: np.ndarray, v: np.ndarray, t0: float, t1: float, lo: float, hi: float) -> str:
    ok = np.isfinite(v)
    if ok.sum() < 2 or hi <= lo:
        return ""
    x = PAD + (t[ok] - t0) / (t1 - t0) * (W - 2 * PAD)
    y = H - PAD - (v[ok] - lo) / (hi - lo) * (H - 2 * PAD)
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))


def svg(frame: pd.DataFrame, seg) -> str:
    t_all = frame["ts"].astype("int64").to_numpy() / 1e9
    t0, t1 = seg.start.timestamp() - 3 * 3600, seg.end.timestamp() + 3 * 3600
    sel = (t_all >= t0) & (t_all <= t1)
    t = t_all[sel]
    parts = [f'<svg viewBox="0 0 {W} {H * 2 + 10}" width="{W}" height="{H * 2 + 10}">']
    xs, xe = (PAD + (np.array([seg.start.timestamp(), seg.end.timestamp()]) - t0) / (t1 - t0) * (W - 2 * PAD))
    parts.append(f'<rect x="{xs:.1f}" y="0" width="{max(xe - xs, 2):.1f}" height="{H * 2 + 10}" fill="#f5d76e" opacity="0.35"/>')
    temps = np.concatenate([frame["t_air"].to_numpy(float)[sel], frame["t_fruit"].to_numpy(float)[sel]])
    temps = temps[np.isfinite(temps)]
    if len(temps):
        lo, hi = float(temps.min()) - 0.2, float(temps.max()) + 0.2
        for col in ("t_air", "t_fruit"):
            pts = polyline(t, frame[col].to_numpy(float)[sel], t0, t1, lo, hi)
            if pts:
                parts.append(f'<polyline fill="none" stroke="{COLORS[col]}" stroke-width="1.3" points="{pts}"/>')
        parts.append(f'<text x="4" y="12" font-size="11">{hi:.1f} °C</text>'
                     f'<text x="4" y="{H - 4}" font-size="11">{lo:.1f} °C</text>')
    rh = frame["rh"].to_numpy(float)[sel]
    if np.isfinite(rh).any():
        lo, hi = float(np.nanmin(rh)) - 0.5, float(np.nanmax(rh)) + 0.5
        pts = polyline(t, rh, t0, t1, lo, hi)
        parts.append(f'<g transform="translate(0,{H + 10})"><polyline fill="none" stroke="{COLORS["rh"]}" '
                     f'stroke-width="1.3" points="{pts}"/><text x="4" y="12" font-size="11">{hi:.0f} %</text>'
                     f'<text x="4" y="{H - 4}" font-size="11">{lo:.0f} %</text></g>')
    parts.append("</svg>")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(ROOT / "datasets" / "mendeley_h4sghvyjyt" / "TTH_ColdRoom"))
    parser.add_argument("--series", nargs="+", default=["t5.LoraS", "t5.LoraR"],
                        help="ряды вида tN.LoraX")
    parser.add_argument("--only-unlabelled", action="store_true", help="только участки без метки")
    parser.add_argument("--out", default=str(ROOT / "review" / "segments.html"))
    args = parser.parse_args()

    classifier = default_classifier()
    cards, rows = [], []
    for name in args.series:
        test, sensor = name.split(".")
        loaded = mendeley.load_test(Path(args.data), test, sensors=[sensor], min_rows=0)
        if not loaded:
            print(f"Нет ряда {name}", file=sys.stderr)
            continue
        series = loaded[0]
        frame, _ = quality.assess(series.frame)
        segments = detect(frame)
        if not segments:
            continue
        kinds, conf = classifier.predict(extract(frame, segments))
        labels = label_segments(segments, series.labels, default=None)
        for k, seg in enumerate(segments):
            if args.only_unlabelled and labels[k] is not None:
                continue
            seg_id = f"{name}#{k}"
            rows.append({"id": seg_id, "series": name, "start": seg.start.isoformat(), "end": seg.end.isoformat(),
                         "label": labels[k] or "", "model": kinds[k], "confidence": round(float(conf[k]), 3)})
            # Исходная метка остаётся в label. В truth попадёт только явный выбор проверяющего.
            options = "".join(f'<option value="{c}">{TITLES[c]}</option>' for c in CLASSES)
            cards.append(
                f'<div class="card"><div class="head"><b>{html.escape(seg_id)}</b> · '
                f'{seg.start:%d.%m.%Y %H:%M} – {seg.end:%d.%m.%Y %H:%M} UTC · {seg.duration_min:.0f} мин · причина: {seg.trigger}<br>'
                f'метка: <b>{TITLES.get(labels[k], "нет")}</b> · модель: <b>{TITLES[kinds[k]]}</b> ({conf[k]:.2f})</div>'
                f'{svg(frame, seg)}<div>верный класс: <select data-id="{html.escape(seg_id)}">'
                f'<option value="">— без ручной метки —</option>{options}</select></div></div>')
        print(f"{name}: участков {len(segments)}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    page = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Проверка участков</title>
<style>body{{font-family:sans-serif;margin:16px;background:#fafafa}} .card{{background:#fff;border:1px solid #ddd;
margin:10px 0;padding:8px;max-width:600px}} .head{{font-size:13px;margin-bottom:4px}}
.legend span{{margin-right:12px}}</style></head><body>
<h2>Ручная проверка участков ({len(rows)})</h2>
<p>В столбец truth попадут только выбранные вручную ответы. Исходная метка и прогноз модели сохраняются отдельно.</p>
<div class="legend"><span style="color:{COLORS['t_air']}">— температура воздуха</span>
<span style="color:{COLORS['t_fruit']}">— температура плодов</span>
<span style="color:{COLORS['rh']}">— влажность (нижний график)</span> · жёлтым — участок</div>
{''.join(cards)}
<p><button onclick="save()">Сохранить ответы в CSV</button></p>
<script>
const rows = {json.dumps(rows, ensure_ascii=False)};
function save() {{
  const answer = {{}};
  document.querySelectorAll('select[data-id]').forEach(s => answer[s.dataset.id] = s.value);
  const head = ['id','series','start','end','label','model','confidence','truth'];
  const lines = [head.join(';')].concat(rows.map(r => head.slice(0,7).map(h => r[h]).concat([answer[r.id]||'']).join(';')));
  const blob = new Blob(['\\ufeff' + lines.join('\\n')], {{type: 'text/csv;charset=utf-8'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'review_answers.csv'; a.click();
}}
</script></body></html>"""
    out.write_text(page, encoding="utf-8")
    print(f"Страница: {out} (участков: {len(rows)})")


if __name__ == "__main__":
    main()
