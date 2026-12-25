"""PDF по сохранённому расчёту партии с кириллическим шрифтом."""

import os
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from django.utils import timezone

from .incident_timeline import read_timeline, visible_chain


class ReportUnavailableError(Exception):
    """На сервере не хватает компонента для печати."""


def _font_path():
    custom = os.environ.get("COLDSTORE_PDF_FONT")
    candidates = (
        Path(custom) if custom else None,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf",
    )
    for path in candidates:
        if path and path.is_file():
            return path
    raise ReportUnavailableError("Установите DejaVu Sans или задайте путь к TTF в COLDSTORE_PDF_FONT.")


def build_pdf(snapshot):
    """Возвращает A4-отчёт, соответствующий сохранённому расчёту."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle
    except ImportError as exc:
        raise ReportUnavailableError("Установите ReportLab из requirements.txt.") from exc

    data = snapshot.payload
    font_name = "ColdStore"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, str(_font_path())))
    ink, accent, faint = map(colors.HexColor, ("#17282A", "#245646", "#D3DFDA"))
    body = ParagraphStyle("Body", fontName=font_name, fontSize=9.5, leading=14, textColor=ink, spaceAfter=5)
    small = ParagraphStyle("Small", parent=body, fontSize=8, leading=11, spaceAfter=0)
    title = ParagraphStyle("Title", parent=body, fontSize=19, leading=24, textColor=accent, spaceAfter=8)
    heading = ParagraphStyle(
        "Heading", parent=body, fontSize=12, leading=17, textColor=accent,
        spaceBefore=8, spaceAfter=5, keepWithNext=True,
    )
    content = []

    def line(text, style=body):
        return Paragraph(escape(str(text)), style)

    def section(text):
        content.append(line(text, heading))

    def table(headers, rows, widths):
        cells = [[line(item, small) for item in row] for row in (headers, *rows)]
        grid = Table(cells, colWidths=[width * mm for width in widths], repeatRows=1, hAlign="LEFT")
        grid.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F0EC")),
            ("LINEBELOW", (0, 0), (-1, -1), 0.35, faint),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        content.append(grid)

    def number(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")

    date_format = "%d.%m.%Y %H:%M"
    with timezone.override(data["timezone"]):
        calculated_at = timezone.localtime(snapshot.calculated_at).strftime(date_format)

    def room_sections(report, show_weighings=True):
        section("Заключение о режиме хранения")
        content.append(line(report["conclusion"]))
        if report.get("analysis_error"):
            return
        limits = report["limits"]
        if limits and all(value is not None for value in limits.values()):
            content.append(line(
                f"Границы режима на конец периода — {number(limits['t_min'], 1)}…"
                f"{number(limits['t_max'], 1)} °C, влажность "
                f"{number(limits['rh_min'], 0)}–{number(limits['rh_max'], 0)} %."
            ))
        if report["regime_source"]:
            content.append(line(f"Источник — {report['regime_source']}"))
        if not report["regime_verified"]:
            content.append(line("Справочные значения сорта требуют сверки с первоисточником."))
        content.append(line(
            f"Проверено измерений — {report['measurement_count']}. "
            f"Нарушений режима — {len(report['violations'])}, суммарно "
            f"{number(report['violation_hours'], 1)} ч."
        ))
        if report["measurement_flags"]:
            descriptions = ", ".join(f"{title.lower()} ({count})" for title, count in report["measurement_flags"])
            content.append(line(f"Отметки качества данных — {descriptions}."))

        section("Оценка убыли массы")
        loss = report["loss"]
        if loss:
            content.append(line(
                f"{number(loss['loss_kg'], 1)} кг · {number(loss['loss_pct'])} % · "
                f"{number(loss['loss_money'], 0)} руб. Покрытие достоверными данными — "
                f"{number(100 * loss['coverage'], 1)} %."
            ))
            if loss["norm_pct"] is not None:
                suffix = "" if loss["norm_complete"] else " (частичная)"
                content.append(line(f"Справочная норма за период — {number(loss['norm_pct'])} %{suffix}."))
                if report["norm_verified"] is False:
                    content.append(line("Таблица нормы требует сверки с первоисточником."))
        else:
            content.append(line(report["loss_error"] or "Расчёт убыли недоступен."))

        if show_weighings:
            section("Контрольные взвешивания")
            if report["weighings"]:
                rows = [
                    (row["date"], number(row["mass"], 3), number(row["actual"]),
                     number(row["before"]), number(row["after"]))
                    for row in report["weighings"]
                ]
                table(("Дата", "Масса, кг", "Убыль, %", "Расчёт до, %", "Расчёт после, %"), rows, (42, 30, 30, 35, 37))
            else:
                content.append(line("Взвешиваний за период нет."))

        section("События и рекомендации")
        timeline = read_timeline(report)
        if "timeline" in report:
            alarms = sum(row["level"] in {"critical", "warning"} for row in timeline)
            reviews = sum(row["level"] == "review" for row in timeline)
            content.append(line(f"Всего эпизодов — {len(timeline)}. Предупреждений — {alarms}. "
                                f"Наблюдений без тревоги — {reviews}."))
        else:
            content.append(line(f"Распознано событий — {report['events_count']}."))
        if report["classifier_warning"]:
            content.append(line(report["classifier_warning"]))
        alert_rows = []
        with timezone.override(report["timezone"]):
            for item in timeline:
                if item["level"] in {"critical", "warning"} and item["action"]:
                    moments = (timezone.localtime(moment).strftime(date_format)
                               for moment in (item["start"], item["end"]) if moment is not None)
                    label = item["rule"] or item["title"]
                    basis = f"{label} · {item['text']}"
                    if item.get("observation"):
                        basis = f"{item['observation']}. {basis}"
                    if item.get("reference"):
                        basis += " " + item["reference"]
                    alert_rows.append((" — ".join(moments), basis, item["action"]))
        if alert_rows:
            table(("Время", "Основание", "Что проверить"), alert_rows, (40, 64, 70))
        elif not report["classifier_warning"]:
            content.append(line("По распознанным событиям отдельных действий нет."))
        unknown = [item for item in timeline if item["kind"] == "unclassified"][:5]
        if unknown:
            section("Последние отклонения с неизвестной причиной")
            with timezone.override(report["timezone"]):
                rows = [
                    (" — ".join(timezone.localtime(item[key]).strftime(date_format) for key in ("start", "end")),
                     " ".join(filter(None, (item["title"] + ".", item["observation_detail"]))))
                    for item in unknown
                ]
            table(("Интервал", "Наблюдение"), rows, (64, 110))

        if report["violations"]:
            section("Последние нарушения")
            rows = [
                (item["title"], item["start"], item["end"], number(item["hours"], 1))
                for item in report["violations"][-12:]
            ]
            if len(report["violations"]) > len(rows):
                content.append(line(f"Показано {len(rows)} последних нарушений из {len(report['violations'])}."))
            table(("Вид", "Начало", "Конец", "Часы"), rows, (60, 45, 45, 24))

        chain = visible_chain(report["chain"])
        if chain:
            section("Основания заключения")
            content.extend(line(step) for step in chain)

    rooms = data.get("chambers")
    content.extend([
        line("Отчёт по партии яблок", title),
        line(f"{data['batch']} · сорт {data['variety']}"),
        line(data["site"] if rooms else f"{data['site']} · {data['chamber']}"),
        line(f"Период анализа — {data['period_start']} — {data['period_end']} ({data['timezone']})."),
        line(f"Расчёт от {calculated_at}. Масса при закладке — {number(data['mass_kg'], 1)} кг."),
    ])
    if data["is_demo"]:
        label = "Демонстрационная партия. Измерения синтетические." if rooms else (
            "Демонстрационная партия. Измерения и взвешивания синтетические."
        )
        content.append(line(label))

    if rooms:
        section("Размещение партии")
        rows = [
            (room["chamber"], number(room["mass_kg"], 1), room["measurement_count"],
             number((room["loss"] or {}).get("loss_kg"), 1), number((room["loss"] or {}).get("loss_pct")))
            for room in rooms
        ]
        table(("Камера", "Масса, кг", "Измерения", "Убыль, кг", "Убыль, %"), rows, (50, 33, 29, 32, 30))
        section("Суммарная оценка убыли массы")
        loss = data["loss"]
        if loss:
            content.append(line(
                f"{number(loss['loss_kg'], 1)} кг · {number(loss['loss_pct'])} % · "
                f"{number(loss['loss_money'], 0)} руб. Минимальное покрытие по камерам — "
                f"{number(100 * loss['coverage'], 1)} %."
            ))
        else:
            content.append(line(data["loss_error"]))
        for room in rooms:
            section(room["chamber"])
            content.append(line(f"Масса при закладке — {number(room['mass_kg'], 1)} кг."))
            room_sections(room, show_weighings=False)
    else:
        room_sections(data)

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=19 * mm, title="Отчёт по партии яблок",
    )

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(accent)
        canvas.drawString(18 * mm, 11 * mm, "Плодохранилище")
        canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, str(doc.page))
        canvas.restoreState()

    document.build(content, onFirstPage=footer, onLaterPages=footer)
    output.seek(0)
    return output
