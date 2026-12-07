"""ReportLab PDF audit report built only from a completed AuditResult."""
from __future__ import annotations

import io
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

import config
from modules.audit_engine import AuditResult
from modules.formatting import fmt_int, fmt_pct, fmt_pp, fmt_threshold
from modules.visualizations import CHART_METRICS, metric_chart_png

NAVY = colors.HexColor(config.COLOR_NAVY)
TEAL = colors.HexColor(config.COLOR_TEAL)
TINT = colors.HexColor(config.COLOR_TEAL_TINT)
BORDER = colors.HexColor(config.COLOR_BORDER)
MUTED = colors.HexColor(config.COLOR_MUTED)

# Bump when report content or layout changes so cached PDFs are refreshed.
PDF_LAYOUT_VERSION = 5

_FONTS_READY = False


def _register_fonts() -> None:
    """Use DejaVu (shipped with matplotlib) so symbols like >= and en-dashes render."""
    global _FONTS_READY
    if _FONTS_READY:
        return
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DV", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DV-Bold", str(fonts / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DV-Italic", str(fonts / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont("DV-Mono", str(fonts / "DejaVuSansMono.ttf")))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-Bold", italic="DV-Italic", boldItalic="DV-Bold")
    _FONTS_READY = True


def _styles() -> dict[str, ParagraphStyle]:
    base = dict(fontName="DV", textColor=NAVY, alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("title", fontSize=20, leading=25, fontName="DV-Bold", textColor=NAVY),
        "subtitle": ParagraphStyle("subtitle", fontSize=10, leading=14, fontName="DV", textColor=MUTED),
        "h1": ParagraphStyle("h1", fontSize=12.5, leading=16, fontName="DV-Bold", textColor=NAVY,
                             spaceBefore=5, spaceAfter=2, keepWithNext=1),
        "body": ParagraphStyle("body", fontSize=9, leading=12, spaceAfter=1, **base),
        "small": ParagraphStyle("small", fontSize=7.5, leading=10, **base),
        "cell": ParagraphStyle("cell", fontSize=8, leading=10.5, **base),
        "cellb": ParagraphStyle("cellb", fontSize=8, leading=10.5, fontName="DV-Bold", textColor=NAVY),
        "head": ParagraphStyle("head", fontSize=7.8, leading=10, fontName="DV-Bold", textColor=colors.white),
        "mono": ParagraphStyle("mono", fontSize=6.8, leading=9, fontName="DV-Mono", textColor=NAVY),
        "bullet": ParagraphStyle("bullet", fontSize=9, leading=12, leftIndent=12, bulletIndent=2,
                                 spaceAfter=1, **base),
        "warn": ParagraphStyle("warn", fontSize=8.5, leading=12, fontName="DV-Bold",
                               textColor=colors.HexColor(config.COLOR_WARNING_TEXT)),
    }


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text).replace("`", "")), style)


def _finding_p(text: str, style: ParagraphStyle) -> Paragraph:
    heading, separator, body = str(text).partition("\n")
    if not separator:
        return _p(text, style)
    return Paragraph(f"<b>{escape(heading)}</b><br/>{escape(body)}", style)


def _table(rows: list[list], widths: list[float], st: dict, header: bool = True) -> Table:
    data = []
    for r_i, row in enumerate(rows):
        data.append([
            c if not isinstance(c, str)
            else _p(c, st["head"] if header and r_i == 0 else st["cell"])
            for c in row
        ])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
        style += [("BACKGROUND", (0, i), (-1, i), TINT) for i in range(2, len(data), 2)]
    t.setStyle(TableStyle(style))
    return t


def _footer(result: AuditResult):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("DV", 7)
        canvas.setFillColor(MUTED)
        canvas.setStrokeColor(BORDER)
        canvas.line(0.75 * inch, 0.62 * inch, LETTER[0] - 0.75 * inch, 0.62 * inch)
        canvas.drawString(
            0.75 * inch, 0.45 * inch,
            f"{config.APP_NAME} \u2014 v{result.app_version} \u2022 {config.FOOTER_TEXT}",
        )
        canvas.drawRightString(LETTER[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.restoreState()
    return draw


def _chart(png: bytes, width: float) -> Image:
    w, h = ImageReader(io.BytesIO(png)).getSize()
    return Image(io.BytesIO(png), width=width, height=width * h / w)


def build_pdf(result: AuditResult) -> bytes:
    """Build the PDF for one completed audit. Contains no values from any other audit."""
    _register_fonts()
    st = _styles()
    s = result.settings
    width = LETTER[0] - 1.5 * inch
    story: list = []

    # 1-2. Title and disclaimer
    story += [
        _p("Clinical AI Bias Audit \u2014 Audit Report", st["title"]),
        _p("Research prototype \u2022 " + config.APP_TAGLINE, st["subtitle"]),
        Spacer(1, 5),
    ]
    banner = Table(
        [[_p("RESEARCH DEMONSTRATION. This report is not a clinical tool, not a diagnosis, "
             "not a validated fairness assessment, and makes no HIPAA, FDA "
             "or other regulatory compliance claim.", st["warn"])]],
        colWidths=[width],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(config.COLOR_WARNING_BG)),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#e0b84a")),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story += [banner]

    # 3-10. Audit details
    story.append(_p("Audit details", st["h1"]))
    details = [
        ["Item", "Value"],
        ["Dataset filename", result.dataset_filename],
        ["Dataset SHA-256", Paragraph(escape(result.dataset_sha256), st["mono"])],
        ["Application version", result.app_version],
        ["Analysis date and time", result.analysed_at],
        ["Audit ID", result.audit_id],
        ["Selected comparison", f"{s.comparison_label} (column: {s.comparison_key})"],
        ["Prediction threshold", f"{fmt_threshold(s.threshold)} (predicted positive if score \u2265 threshold)"],
        ["Records loaded", fmt_int(result.n_loaded)],
        ["Records analysed", fmt_int(result.n_eligible)],
        ["Unique excluded records", fmt_int(result.n_excluded)],
    ]
    story.append(_table(details, [1.9 * inch, width - 1.9 * inch], st))

    # 12. Overall performance
    o = result.overall
    story.append(_p("Overall performance", st["h1"]))
    rows = [["Metric", "Value"],
            ["Accuracy", fmt_pct(o.accuracy)],
            ["Sensitivity", fmt_pct(o.sensitivity)],
            ["Specificity", fmt_pct(o.specificity)],
            ["False-positive rate", fmt_pct(o.fpr)],
            ["False-negative rate", fmt_pct(o.fnr)],
            ["Selection rate", fmt_pct(o.selection_rate)],
            ["Precision", fmt_pct(o.precision)],
            ["F1 score", fmt_pct(o.f1)]]
    story.append(_table(rows, [3.1 * inch, width - 3.1 * inch], st))
    notes = [f"{k}: {v}" for k, v in o.reasons.items()]
    if notes:
        story += [Spacer(1, 3), _p("Not estimable \u2014 " + " ".join(notes), st["small"])]

    story.append(_p("Overall Classification Counts", st["h1"]))
    count_rows = [
        ["Measure", "Value", "Definition"],
        ["TP", fmt_int(o.tp), "Actual positive, predicted positive"],
        ["FP", fmt_int(o.fp), "Actual negative, predicted positive"],
        ["TN", fmt_int(o.tn), "Actual negative, predicted negative"],
        ["FN", fmt_int(o.fn), "Actual positive, predicted negative"],
    ]
    story.append(_table(count_rows, [.9 * inch, 1.0 * inch, width - 1.9 * inch], st))
    story.append(_p(
        f"Supporting totals: actual positives {fmt_int(o.positives)}, actual negatives "
        f"{fmt_int(o.negatives)}, predicted positives {fmt_int(o.predicted_positive)}.", st["small"],
    ))

    # Group definitions and exclusions follow page-one overall performance so its
    # classification counts remain together with the eight overall metrics.
    story.append(_p("Group definitions", st["h1"]))
    rows = [["Category", "Records loaded", "Records analysed (N)"]]
    for g in result.groups:
        rows.append([g.display_name, fmt_int(g.n_loaded), fmt_int(g.metrics.n)])
    story.append(_table(rows, [2.6 * inch, 2.0 * inch, width - 4.6 * inch], st))
    if s.comparison_key == "group":
        story.append(_p(config.GROUP_COMPARISON_NOTE, st["small"]))
    if result.age_band_definitions:
        story.append(_p("Age-band boundaries (non-overlapping, lower bound inclusive):", st["body"]))
        story += [Paragraph(escape(d), st["bullet"], bulletText="\u2022") for d in result.age_band_definitions]

    story.append(_p("Record exclusions", st["h1"]))
    if result.n_excluded == 0:
        story.append(_p(
            f"Data Quality: All {fmt_int(result.n_loaded)} records were eligible for analysis. No records were excluded.",
            st["body"],
        ))
    else:
        rows = [["Reason", "Records"]] + [[k, fmt_int(v)] for k, v in result.reason_counts.items()]
        story.append(_table(rows, [4.4 * inch, width - 4.4 * inch], st))
        story.append(_p(f"Unique excluded records: {fmt_int(result.n_excluded)} of {fmt_int(result.n_loaded)}. "
                        "Counts by reason can overlap because one record may have several problems; excluded records "
                        "were not removed from the original data.", st["body"]))

    # 13. Subgroup table
    story.append(_p("Subgroup performance", st["h1"]))
    rows_a = [["Group", "N", "Actual +", "Actual \u2212", "Accuracy", "Sensitivity", "Specificity"]]
    rows_b = [["Group", "FPR", "FNR", "Selection", "Precision", "F1 score"]]
    for g in result.groups:
        m = g.metrics
        rows_a.append([g.display_name, f"{m.n:,}", f"{m.positives:,}", f"{m.negatives:,}",
                       fmt_pct(m.accuracy), fmt_pct(m.sensitivity), fmt_pct(m.specificity)])
        rows_b.append([g.display_name, fmt_pct(m.fpr), fmt_pct(m.fnr), fmt_pct(m.selection_rate),
                       fmt_pct(m.precision), fmt_pct(m.f1)])
    story.append(_table(rows_a, [1.35 * inch, .55 * inch, .72 * inch, .72 * inch,
                                 .9 * inch, .9 * inch, width - 5.14 * inch], st))
    story.append(Spacer(1, 2))
    story.append(_table(rows_b, [1.35 * inch, .9 * inch, .9 * inch, 1.15 * inch,
                                 1.1 * inch, width - 5.4 * inch], st))
    story.append(_p("N is the number of eligible records used for the group's calculations. "
                    "FPR = false-positive rate; FNR = false-negative rate.", st["small"]))

    # Classification counts directly follow the subgroup results.
    story.append(_p("Subgroup classification errors", st["h1"]))
    err_rows = [["Group", "TP", "FP", "TN", "FN"]]
    err_rows += [[g.display_name, fmt_int(g.metrics.tp), fmt_int(g.metrics.fp),
                  fmt_int(g.metrics.tn), fmt_int(g.metrics.fn)] for g in result.groups]
    story.append(_table(err_rows, [2.5 * inch, .8 * inch, .8 * inch, .8 * inch,
                                  width - 4.9 * inch], st))
    story.append(_p("TP = actual 1, predicted 1; FP = actual 0, predicted 1; "
                    "TN = actual 0, predicted 0; FN = actual 1, predicted 0.", st["small"]))

    # 14. Fairness gaps
    fr = result.fairness
    story.append(_p("Fairness gaps (percentage points)", st["h1"]))
    rows = [["Gap", "Value", "Detail"]]
    for gap, noun in ((fr.demographic_parity, "selection rate"), (fr.equal_opportunity, "sensitivity"),
                      (fr.fpr_gap, "false-positive rate")):
        detail = (gap.reason or "") if gap.value is None else (
            f"{noun}: highest {gap.high_group} {fmt_pct(gap.high_value)}, "
            f"lowest {gap.low_group} {fmt_pct(gap.low_value)}. Included: {', '.join(gap.included_groups)}")
        rows.append([gap.name, fmt_pp(gap.value), detail])
    eo = fr.equalized_odds
    rows.append([eo.name, fmt_pp(eo.value),
                 eo.reason if eo.value is None else
                 "Larger of the sensitivity gap and the false-positive-rate gap"
                 + (f" (set by the {fr.equalized_odds_driver})." if fr.equalized_odds_driver not in (None, "tie") else ".")])
    story.append(_table(rows, [1.8 * inch, 1.0 * inch, width - 2.8 * inch], st))
    story.append(_p("pp = percentage points (a difference between two percentages), not percent change.", st["small"]))

    # 15. Charts
    chart_items = iter(CHART_METRICS.items())
    first_metric, first_title = next(chart_items)
    first_chart = _chart(metric_chart_png(result.groups, first_metric, first_title), width * 0.84)
    story.append(KeepTogether([_p("Charts", st["h1"]), first_chart]))
    story.append(Spacer(1, 2))
    for metric, title in chart_items:
        png = metric_chart_png(result.groups, metric, title)
        story += [KeepTogether([_chart(png, width * 0.84)]), Spacer(1, 2)]

    # 16. Findings
    story.append(KeepTogether([_p("Findings summary", st["h1"])] + [_finding_p(t, st["body"]) for t in result.findings]))
    story.append(_p(result.review_warning, st["warn"]))

    # 17. Definitions
    story.append(_p("Metric definitions", st["h1"]))
    story.append(_table([["Metric", "Definition"]] + [[a, b] for a, b in config.METRIC_DEFINITIONS],
                        [1.9 * inch, width - 1.9 * inch], st))
    story.append(Spacer(1, 3))
    story.append(_table([["Fairness metric", "What it measures"]] + [[a, b] for a, b in config.FAIRNESS_DEFINITIONS],
                        [1.9 * inch, width - 1.9 * inch], st))
    story.append(_p(config.FAIRNESS_CAVEAT, st["body"]))

    # 18. Data-quality warnings
    story.append(_p("Data-quality warnings", st["h1"]))
    warns = result.data_quality_warnings + result.small_group_flags
    if warns:
        story += [Paragraph(escape(w.replace("`", "")), st["bullet"], bulletText="\u2022") for w in warns]
    else:
        story.append(_p("No data-quality warnings were raised for this dataset and comparison.", st["body"]))

    # 19. Limitations
    story.append(_p("Research limitations", st["h1"]))
    story += [Paragraph(escape(x), st["bullet"], bulletText="\u2022") for x in result.limitations]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=LETTER, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.7 * inch, bottomMargin=0.85 * inch,
        title=f"{config.APP_NAME} \u2014 Audit Report", author=config.APP_NAME,
        subject="Synthetic data research demonstration",
    )
    footer = _footer(result)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
