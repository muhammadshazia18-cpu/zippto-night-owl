"""
Generates the publication-quality PDF report (with Page 1 = standalone 1-page CFO Memo).
Output: reports/Zippto_Night_Owl_Report.pdf
"""

import json
import os
import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle
)

# Register Unicode TrueType fonts (renders ₹, →, −, χ², Δ, ≥, ≤ crisply with zero missing glyphs)
_TTF_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(_TTF_DIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(_TTF_DIR, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Italic", os.path.join(_TTF_DIR, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-BoldItalic", os.path.join(_TTF_DIR, "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Italic", boldItalic="DejaVu-BoldItalic")
pdfmetrics.registerFont(TTFont("DejaVuMono", os.path.join(_TTF_DIR, "DejaVuSansMono.ttf")))

BASE_DIR = r"C:\Users\Muhammad Shazia\.gemini\antigravity\scratch\zippto-night-owl"
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
PDF_PATH = os.path.join(BASE_DIR, "reports", "Zippto_Night_Owl_Report.pdf")

# Brand Colors
NAVY = colors.HexColor("#0F172A")
BLUE = colors.HexColor("#1D4ED8")
TEAL = colors.HexColor("#0D9488")
RED = colors.HexColor("#DC2626")
AMBER = colors.HexColor("#D97706")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F8FAFC")
BLUE_BG = colors.HexColor("#EFF6FF")
RED_BG = colors.HexColor("#FEF2F2")
TEAL_BG = colors.HexColor("#F0FDFA")
BORDER = colors.HexColor("#CBD5E1")

# Load verified outputs
with open(os.path.join(OUT_DIR, "dq_summary.json")) as f:
    dq = json.load(f)
with open(os.path.join(OUT_DIR, "experiment_summary.json")) as f:
    exp = json.load(f)
with open(os.path.join(OUT_DIR, "halo_summary.json")) as f:
    halo = json.load(f)
with open(os.path.join(OUT_DIR, "forecast_summary.json")) as f:
    fc = json.load(f)

nov = pd.read_csv(os.path.join(OUT_DIR, "experiment_novelty_weekly.csv"))
ue_city_dp = pd.read_csv(os.path.join(OUT_DIR, "unit_economics_city_daypart.csv"))
be_city = pd.read_csv(os.path.join(OUT_DIR, "night_breakeven_by_city.csv"))
store_25 = pd.read_csv(os.path.join(OUT_DIR, "scenario_store_25fee.csv"))
dq_city = pd.read_csv(os.path.join(OUT_DIR, "dq_city_mapping.csv"))
dq_tz = pd.read_csv(os.path.join(OUT_DIR, "dq_tz_flips.csv"))
fc_comp = pd.read_csv(os.path.join(OUT_DIR, "forecast_model_comparison.csv"))
fc_city = pd.read_csv(os.path.join(OUT_DIR, "forecast_city_4w.csv"))

# Styles (DejaVu Unicode TTF)
styles = getSampleStyleSheet()
s_title = ParagraphStyle("TitleX", parent=styles["Title"], fontName="DejaVu-Bold", fontSize=16.5, leading=20, textColor=colors.white, alignment=TA_LEFT)
s_sub = ParagraphStyle("SubX", parent=styles["Normal"], fontName="DejaVu", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#CBD5E1"))
s_h1 = ParagraphStyle("H1X", parent=styles["Heading1"], fontName="DejaVu-Bold", fontSize=11.6, leading=14, textColor=NAVY, spaceBefore=5, spaceAfter=3)
s_h2 = ParagraphStyle("H2X", parent=styles["Heading2"], fontName="DejaVu-Bold", fontSize=9.0, leading=11.2, textColor=BLUE, spaceBefore=4.5, spaceAfter=2)
s_body = ParagraphStyle("BodyX", parent=styles["Normal"], fontName="DejaVu", fontSize=7.4, leading=10.1, textColor=NAVY, spaceAfter=2.5)
s_small = ParagraphStyle("SmallX", parent=styles["Normal"], fontName="DejaVu", fontSize=6.8, leading=9.0, textColor=SLATE, spaceAfter=2)
s_kpi_val = ParagraphStyle("KPIVal", fontName="DejaVu-Bold", fontSize=11.5, leading=13.5, textColor=NAVY, alignment=TA_CENTER)
s_kpi_lbl = ParagraphStyle("KPILbl", fontName="DejaVu-Bold", fontSize=6.2, leading=8.0, textColor=SLATE, alignment=TA_CENTER)
s_memo_hdr = ParagraphStyle("MemoHdr", fontName="DejaVu-Bold", fontSize=13.0, leading=15.5, textColor=colors.white)
s_memo_meta = ParagraphStyle("MemoMeta", fontName="DejaVu", fontSize=7.3, leading=10.0, textColor=colors.HexColor("#E2E8F0"))
s_callout = ParagraphStyle("CalloutX", fontName="DejaVu", fontSize=7.8, leading=10.8, textColor=NAVY)
s_td = ParagraphStyle("TDX", fontName="DejaVu", fontSize=6.8, leading=8.6, textColor=NAVY)
s_th = ParagraphStyle("THX", fontName="DejaVu-Bold", fontSize=6.8, leading=8.6, textColor=colors.white)
s_code = ParagraphStyle("CodeX", fontName="DejaVuMono", fontSize=4.4, leading=5.15, textColor=NAVY)


def make_table(data, col_widths, header_bg=NAVY, align_right_cols=None, font_size=7.4):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "DejaVu-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2.4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
    ]
    if align_right_cols:
        for c in align_right_cols:
            cmds.append(("ALIGN", (c, 1), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(cmds))
    return t


def callout(text, bg=BLUE_BG, border_color=BLUE, width=17.4 * cm):
    t = Table([[Paragraph(text, s_callout)]], colWidths=[width])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3.5, border_color),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def add_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.8 * cm, 1.2 * cm, A4[0] - 1.8 * cm, 1.2 * cm)
    canvas.setFont("DejaVu", 6.8)
    canvas.setFillColor(SLATE)
    canvas.drawString(1.8 * cm, 0.8 * cm, "Zippto Night Owl · India AI Open Round 2  |  Live: zippto-night-owl-f822hczdzng5w2mhqckgzc.streamlit.app")
    canvas.drawRightString(A4[0] - 1.8 * cm, 0.8 * cm, f"Page {doc.page} of 5")
    canvas.restoreState()


doc = SimpleDocTemplate(
    PDF_PATH, pagesize=A4,
    leftMargin=1.8 * cm, rightMargin=1.8 * cm,
    topMargin=1.0 * cm, bottomMargin=1.35 * cm,
    title="Zippto Night Owl: Unit Economics, Experiment & Strategic Report",
)

story = []
W = 17.4 * cm

# ==========================================================
# PAGE 1: STANDALONE 1-PAGE CFO MEMO (M6)
# ==========================================================
hdr = Table([
    [
        Paragraph("EXECUTIVE CFO MEMO — ZIPPTO NIGHT OWL", s_memo_hdr),
        Paragraph("<b>TO:</b> Chief Financial Officer &amp; VP Growth<br/><b>DATE:</b> Dec 2026 &nbsp;|&nbsp; <b>DATA:</b> 16 Wks (316,981 clean orders)", s_memo_meta)
    ]
], colWidths=[10.2 * cm, 7.2 * cm])
hdr.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), NAVY),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("LEFTPADDING", (0, 0), (-1, -1), 11),
    ("RIGHTPADDING", (0, 0), (-1, -1), 11),
    ("TOPPADDING", (0, 0), (-1, -1), 10),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
]))
story.append(hdr)
story.append(Spacer(1, 0.25 * cm))

story.append(callout(
    "<b>DECISION: KEEP &amp; OPTIMIZE — DO NOT SHUT DOWN, DO NOT SUBSIDIZE.</b><br/>"
    "1. <b>End the INR 25 free-delivery waiver immediately</b> across all 4 cities. &nbsp;"
    "2. <b>Keep Bengaluru &amp; Mumbai</b> at 4 night stores each (all 8 turn profitable at INR 25 fee). &nbsp;"
    "3. <b>Consolidate Gurugram &amp; Hyderabad</b> from 4 → 2 night-enabled dark stores each (halving fixed cost to cross break-even).",
    bg=TEAL_BG, border_color=TEAL, width=W
))
story.append(Spacer(1, 0.25 * cm))

# KPI Strip
kpi_data = [
    [
        Paragraph("<b>-INR 21.52</b>", s_kpi_val),
        Paragraph("<b>+INR 48.71</b>", s_kpi_val),
        Paragraph("<b>-0.02%</b>", s_kpi_val),
        Paragraph("<b>85.72%</b>", s_kpi_val),
        Paragraph("<b>+INR 6.69L</b>", s_kpi_val),
    ],
    [
        Paragraph("NIGHT CM / ORDER<br/>(-INR 6.32L / 8 Wks)", s_kpi_lbl),
        Paragraph("VARIABLE CM / ORDER<br/>(Before Fixed Store Cost)", s_kpi_lbl),
        Paragraph("WK 8 FREE-DEL LIFT<br/>(Down from +36.6% Wk 1)", s_kpi_lbl),
        Paragraph("NIGHT REPEAT RATE<br/>(Strong Organic Habit)", s_kpi_lbl),
        Paragraph("EST. 8-WK SWING<br/>(No Waiver + 4→2 Stores)", s_kpi_lbl),
    ]
]
kpi_t = Table(kpi_data, colWidths=[W / 5] * 5)
kpi_t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
    ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
    ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
    ("TOPPADDING", (0, 0), (-1, 0), 7),
    ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
    ("TOPPADDING", (0, 1), (-1, 1), 1),
    ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
]))
story.append(kpi_t)
story.append(Spacer(1, 0.25 * cm))

story.append(Paragraph("Why Neither 'Shut It Down' Nor 'Keep Burning Cash' Is Right — 3 Pieces of Evidence", s_h2))

ev_rows = [
    [Paragraph("<b>#1</b>", s_th), Paragraph("<b>Evidence</b>", s_th), Paragraph("<b>Key Numbers (Post-Launch, 8 Weeks)</b>", s_th), Paragraph("<b>Implication</b>", s_th)],
    [
        Paragraph("<b>1</b>", s_td),
        Paragraph("<b>Variable economics work; fixed store density drives 84% of losses</b>", s_td),
        Paragraph(
            "Night net rev is INR 113.71/ord minus INR 65.00 var cost (INR 58 rider + INR 7 pkg) = <b>+INR 48.71 var CM</b>. "
            "Fixed night store cost (16 stores × 56 nights × INR 2,300 = <b>INR 20.61L</b>) pushes CM to <b>-INR 21.52/ord</b>. "
            "Hyderabad (-INR 52.14) and Gurugram (-INR 50.65) represent <b>83.8% of total losses (-INR 5.29L of -INR 6.32L)</b>.", s_td),
        Paragraph("Problem is <b>low orders/store-night</b> (23 in HYD/GUR vs 45 in BLR), not product demand. Consolidating stores solves the root cause.", s_td),
    ],
    [
        Paragraph("<b>2</b>", s_td),
        Paragraph("<b>Free-delivery lift was a novelty spike that evaporated by Week 8</b>", s_td),
        Paragraph(
            "Overall 8-wk lift = <b>+14.85%</b> (0.7467 vs 0.6501 ord/user, p=1.66e-10). Week-by-week lift collapsed: "
            "<b>Wk 1 +36.6% → Wk 3 +12.0% → Wk 7 +7.5% (ns) → Wk 8 -0.02% (p=0.994)</b>. "
            "Conversion lift was NOT significant (+0.35 pp, p=0.377). CM dropped <b>-INR 19.17/user</b> (p&lt;1e-170).", s_td),
        Paragraph("Stop paying INR 25/order for zero incremental steady-state volume. Restoring INR 25 fee flips <b>all 8 BLR &amp; MUM stores profitable</b> (+INR 1.54L/8 wks).", s_td),
    ],
    [
        Paragraph("<b>3</b>", s_td),
        Paragraph("<b>No daytime halo effect offsets the night loss</b>", s_td),
        Paragraph(
            "Naive day orders: 3.439 (night users) vs 3.437 (non-night, p=0.960). "
            "DiD controlling for pre-launch orders: <b>-0.053 orders (p=0.089)</b>. "
            "Causal ITT (free delivery → day orders): <b>+0.033 (p=0.275)</b>. "
            "Total CM/user (night+day) <b>fell -INR 14.16 (-4.34%, p=8.4e-6)</b>.", s_td),
        Paragraph("Growth's 'night builds a daytime habit' hypothesis is <b>not supported</b> by the data. Night must stand on its own P&amp;L.", s_td),
    ],
]
story.append(make_table(ev_rows, [0.7 * cm, 3.6 * cm, 8.2 * cm, 4.9 * cm], header_bg=NAVY, font_size=7.4))
story.append(Spacer(1, 0.22 * cm))

story.append(Image(os.path.join(FIG_DIR, "fig2_city_night_margin.png"), width=11.6 * cm, height=4.4 * cm))
story.append(Spacer(1, 0.06 * cm))

story.append(Paragraph("Financial Bridge: Action Plan Impact Over Next 8 Weeks (Annualized Run-Rate ~INR 43.5L Swing)", s_h2))
plan_rows = [
    ["Lever", "Target Cities", "Expected 8-Week Impact", "Operational Action"],
    ["Status Quo (Baseline)", "All 4 cities", "-INR 6.32L CM", "16 night stores, 50% users on INR 0 delivery fee"],
    ["1. End INR 25 Free-Delivery Waiver", "All 4 cities", "+INR 3.94L fee recovery*", "Charge INR 25 fee to 100% night orders (break-even drops 47→37 ord/store-night)"],
    ["2. Consolidate Night Stores (4→2)", "Gurugram & Hyderabad", "+INR 5.15L fixed cost saved", "Keep 2 highest-density hubs/city (orders/store-night jump ~23 → ~46)"],
    ["<b>Target Steady-State (Base Case)</b>", "<b>12 night stores total</b>", "<b>+INR 2.77L CM (+INR 9.09L gross swing)</b>", "All 4 cities profitable if ≥85% demand retained post-consolidation"],
]
plan_t = make_table([[Paragraph(str(c), s_th if r == 0 else s_td) for c in row] for r, row in enumerate(plan_rows)],
                    [4.2 * cm, 3.3 * cm, 4.2 * cm, 5.7 * cm], header_bg=BLUE, font_size=7.2)
story.append(plan_t)
story.append(Paragraph("<font size='6.4' color='#64748B'>*Note: 15,754 free-delivery night orders × INR 25 = INR 3.94L. Assumes steady-state Wk 8 volume (~0% lift from waiver). If modest demand drop occurs in HYD/GUR consolidation, net swing remains strongly positive (~INR 5–6.7L/8 wks).</font>", s_small))
story.append(Spacer(1, 0.12 * cm))

story.append(Paragraph("Key Risks &amp; Mitigations", s_h2))
risks_text = (
    "• <b>Catchment / SLA Risk (HYD &amp; GUR 4→2 consolidation):</b> Longer delivery radii may push night delivery beyond 15 min (currently 80.3% on-time). "
    "<i>Mitigation:</i> Pilot consolidation for 4 weeks; monitor SLA, cancel rate, and order retention before decommissioning equipment.<br/>"
    "• <b>Fee-Restoration Churn Risk:</b> Even though Wk 8 lift hit -0.02%, sudden removal of a perk can cause short-term sentiment friction. "
    "<i>Mitigation:</i> Offer free night delivery only on baskets ≥ INR 650 (where 22% gross margin absorbs the rider cost).<br/>"
    "• <b>Higher Night Refund Rate:</b> Night GMV refund rate is <b>2.72% vs 1.81% day (+50%)</b>; 4.62% of night orders refund. "
    "<i>Mitigation:</i> Audit picker accuracy and cold-chain items on the 00:00–04:00 shift."
)
story.append(Paragraph(risks_text, s_body))
story.append(PageBreak())

# ==========================================================
# PAGE 2: M1 DATA QUALITY & M2 UNIT ECONOMICS
# ==========================================================
story.append(Paragraph("1. Data Quality Audit &amp; Cleaning Pipeline (M1)", s_h1))
story.append(Paragraph(
    "Raw ingest (`orders.csv`) contains <b>340,249 rows</b> spanning 16 weeks (Aug 3 – Nov 22, 2026 IST; night delivery launched Sep 28, 2026). "
    "All cleaning was executed deterministically in DuckDB SQL (`sql/01_clean_tables.sql`) and cross-verified independently in Pandas.", s_body))

dq_rows = [
    ["Data Quality Issue", "Raw Rows Affected", "Unique Fixed / Removed", "Cleaning Logic &amp; Why It Matters"],
    ["Duplicate order_id (cross-system)", "3,702 extra rows", "3,702 removed", "1,133 exact full-row + <b>2,569 cross-system (app/legacy_pos)</b>. Naive drop_duplicates() misses 69% of duplicates! Verified 0 conflicting fields post-normalization."],
    ["Mixed UTC &amp; IST timestamps", "102,224 raw UTC rows", "100,367 unique UTC", "100% of `legacy_pos` rows end in `Z` (UTC). Converted UTC→IST (+05:30). <b>12,164 post-launch orders flip Night↔Day</b> if ignored (8,835 night→day, 3,329 day→night)!"],
    ["Inconsistent city spellings", "102,359 raw rows", "13 variants → 4 cities", "Mapped BLR/Bangalore/bengaluru → Bengaluru; Bombay/mumbai → Mumbai; Gurgaon/gurugram → Gurugram; Hyd/hyderabad → Hyderabad. Post-clean mismatch vs stores = 0."],
    ["Test orders (`is_test = TRUE`)", "917 raw rows", "900 unique removed", "QA account `C_TEST_QA` (GMV=INR 1.0, order_id prefix `T`). Excluded from all KPIs and joins."],
    ["Refund rows (negative GMV, `-R`)", "10,128 raw rows", "10,005 unique linked", "<b>Trap:</b> Refund rows are stamped <b>+6 hours after</b> original order! Joined via `base_order_id` to attribute refunds to the original order's daypart, city, and week."],
    ["Cancelled orders", "8,793 raw rows", "8,661 unique excluded", "Excluded per brief definition (delivered orders only for business KPIs)."],
    ["<b>Final Clean Delivered Orders</b>", "<b>340,249 → 316,981</b>", "<b>173,726 post-launch</b>", "<b>29,343 Night</b> (00:00–03:59 IST) + <b>144,383 Day</b> (06:00–23:59 IST). 896/896 night store-nights active (0 zero-order store-nights)."],
]
story.append(make_table([[Paragraph(str(c), s_th if r == 0 else s_td) for c in row] for r, row in enumerate(dq_rows)],
                        [4.1 * cm, 2.7 * cm, 2.8 * cm, 7.8 * cm], header_bg=NAVY, font_size=7.0))
story.append(Spacer(1, 0.2 * cm))

story.append(Paragraph("2. Unit Economics Deep-Dive (M2)", s_h1))
story.append(Paragraph(
    "Formula (from `cost_sheet.json` &amp; `cost_rider_by_hour.csv`): "
    "<b>Net Revenue = 22% × (GMV − Discount) + Delivery Fee</b>. "
    "<b>Contribution Margin = Net Revenue − Rider Cost − INR 7 Packaging − Allocated Night Store Cost (INR 2,300/store-night)</b>. "
    "Net-of-refund sensitivity (deducting 22% gross margin on refunded GMV) lowers Night CM from -INR 21.52 to -INR 24.36/order and Day CM from +INR 97.17 to +INR 94.88/order — conclusions are unchanged.", s_body))
story.append(Image(os.path.join(FIG_DIR, "fig1_margin_waterfall.png"), width=15.8 * cm, height=6.0 * cm))
story.append(Spacer(1, 0.1 * cm))

story.append(Image(os.path.join(FIG_DIR, "fig5_hourly_margin.png"), width=15.6 * cm, height=6.0 * cm))
story.append(Paragraph(
    "<b>City Night Break-Even Summary:</b> All 4 cities have nearly identical unit revenue (~INR 113–115/ord) and variable CM (~INR 48–50/ord). "
    "The entire city gap comes from fixed-cost absorption: Bengaluru averages <b>45.0 orders/store-night</b> (near 46.6 break-even, -INR 1.77/ord), "
    "Mumbai averages <b>40.1</b> (-INR 9.41/ord), Gurugram averages <b>23.4</b> (-INR 50.65/ord), and Hyderabad averages <b>22.6</b> (-INR 52.14/ord).", s_small))
story.append(PageBreak())

# ==========================================================
# PAGE 3: M3 12 BUSINESS QUESTIONS + M4 EXPERIMENT READOUT
# ==========================================================
story.append(Paragraph("3. The 12 Business Questions — Official Answer Table (M3)", s_h1))
q_rows = [
    ["#", "Business Question", "Verified Answer", "SQL / Methodology Note"],
    ["Q1", "Delivered orders after cleaning (all 16 weeks)", "<b>316,981</b>", "Orders deduped on `order_id`, `status='DELIVERED'`, `is_test=FALSE`"],
    ["Q2", "Net GMV (GMV − refunds) by city since launch, ranked", "#1 BLR: <b>INR 3.21 Cr</b> (32,123,771.74)<br/>#2 MUM: <b>INR 2.92 Cr</b> (29,164,027.49)<br/>#3 GUR: <b>INR 1.70 Cr</b> (17,017,372.66)<br/>#4 HYD: <b>INR 1.68 Cr</b> (16,815,852.52)", "Refunds linked via `base_order_id` to original order's city &amp; launch date"],
    ["Q3", "Share of orders since launch that are night (%)", "<b>16.89%</b> (29,343 / 173,726)", "Night = 00:00–03:59 IST after UTC→IST conversion"],
    ["Q4", "Average order value (GMV) — Night vs Day", "Night: <b>INR 475.08</b> · Day: <b>INR 575.30</b>", "Night baskets are 17.4% smaller than day baskets"],
    ["Q5", "On-time % (within promised min) — Night vs Day", "Night: <b>80.31%</b> · Day: <b>66.58%</b>", "Night SLA is 15 min (avg 12.51); Day SLA is 10 min (avg 9.12)"],
    ["Q6", "CM per order — Night vs Day (incl. all store-nights)", "Night: <b>-INR 21.52</b> · Day: <b>+INR 97.17</b>", "896 store-nights × INR 2,300 = INR 20.61L (INR 70.23/night ord)"],
    ["Q7", "City with most negative CM per night order", "<b>Hyderabad (-INR 52.14/ord)</b>", "Gurugram close 2nd (-INR 50.65); MUM -INR 9.41; BLR -INR 1.77"],
    ["Q8", "Night repeat rate (% with ≥2 night orders)", "<b>85.72%</b> (7,687 / 8,968)", "Free Del: 88.11% vs Control: 83.26% (+4.85 pp, p=5.2e-11)"],
    ["Q9", "Refund rate (refunded GMV % of GMV)", "Night: <b>2.72%</b> · Day: <b>1.81%</b>", "Order refund rate: Night 4.62% vs Day 2.99% (+50% higher)"],
    ["Q10", "Duplicate order rows removed", "<b>3,702</b>", "1,133 exact + 2,569 cross-system (`app` vs `legacy_pos`)"],
    ["Q11", "Raw rows stamped in UTC", "<b>102,224</b>", "100% match `source_system='legacy_pos'` &amp; trailing `Z`"],
    ["Q12", "Experiment: night ord/user &amp; % lift", "Free Del: <b>0.7467</b> · Ctrl: <b>0.6501</b><br/>Lift: <b>+14.85%</b> (p=1.66e-10)", "15,754 / 21,098 vs 13,589 / 20,902 assigned users"],
]
story.append(make_table([[Paragraph(str(c), s_th if r == 0 else s_td) for c in row] for r, row in enumerate(q_rows)],
                        [0.8 * cm, 4.9 * cm, 5.1 * cm, 6.6 * cm], header_bg=NAVY, font_size=6.9))
story.append(Paragraph("<font size='6.7' color='#475569'>Full copy-pasteable DuckDB SQL queries for every question are committed in <b>sql/02_answer_12_questions.sql</b> and viewable interactively in the Streamlit dashboard.</font>", s_small))
story.append(Spacer(1, 0.22 * cm))

story.append(Paragraph("4. Experiment Readout: Free Delivery vs Control (M4)", s_h1))
story.append(Paragraph(
    "<b>Randomisation &amp; Integrity Checks:</b> SRM 50/50 split PASSED (21,098 vs 20,902, χ²=0.915, p=0.339). City distribution PASSED (χ²=2.406, p=0.493). "
    "Pre-launch orders (p=0.826), GMV (p=0.534), and CM (p=0.485) are balanced. <i>Minor flag:</i> account tenure differs by -1.15% (253.6 vs 256.6 days, p=0.0088) — small noise unlikely to explain the effect. "
    "Delivery fee compliance is 100% exact (free_delivery = INR 0, control = INR 25 on all 29,343 night orders).", s_body))

exp_rows = [
    ["Metric (ITT unless noted *)", "Free Del", "Control", "Abs Diff", "Lift %", "95% CI", "p-value"],
    ["Night Conversion (% users ≥1 ord)", "21.53%", "21.18%", "+0.35 pp", "+1.67%", "[-0.43, +1.14]", "0.377 (ns)"],
    ["Night Orders / Assigned User", "0.7467", "0.6501", "+0.0966", "+14.85%", "[+0.067, +0.126]", "<0.0001"],
    ["Night Freq (ord / night buyer)", "3.4685", "3.0703", "+0.3982", "+12.97%", "[+0.329, +0.467]", "<0.0001"],
    ["Night Order AOV (GMV, INR)*", "INR 475.54", "INR 474.54", "+INR 0.99", "+0.21%", "[-4.19, +6.18]", "0.707 (ns)"],
    ["Night CM / Assigned User (INR)", "-INR 24.58", "-INR 5.41", "-INR 19.17", "—", "[-20.50, -17.84]", "<0.0001"],
    ["Day Orders / User (Halo check)", "3.4539", "3.4213", "+0.0326", "+0.95%", "[-0.026, +0.091]", "0.275 (ns)"],
    ["Total CM / User (Night + Day)", "INR 311.97", "INR 326.13", "-INR 14.16", "-4.34%", "[-20.39, -7.93]", "<0.0001"],
]
story.append(make_table([[Paragraph(str(c), s_th if r == 0 else s_td) for c in row] for r, row in enumerate(exp_rows)],
                        [4.8 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 1.8 * cm, 2.8 * cm, 2.0 * cm], header_bg=BLUE, font_size=7.0))
story.append(Spacer(1, 0.16 * cm))
story.append(Image(os.path.join(FIG_DIR, "fig3_novelty_effect.png"), width=13.2 * cm, height=5.2 * cm))
story.append(Paragraph(
    "<b>Why the experiment result could be wrong if read naively:</b> Quoting the 8-week average lift (+14.85%) hides a dramatic <b>novelty decay</b>: "
    "lift peaked at <b>+36.58% in Week 1</b>, dropped to <b>+12.04% by Week 3</b>, lost statistical significance in <b>Week 7 (+7.46%, p=0.062)</b>, "
    "and reached <b>-0.02% in Week 8 (p=0.994)</b>. Note also that order-level metrics (*) condition on post-treatment purchase; user-level ITT metrics are primary.", s_small))
story.append(PageBreak())

# ==========================================================
# PAGE 4: BONUS ANALYSES + M7 AI JUDGMENT
# ==========================================================
story.append(Paragraph("5. Bonus Analyses: Halo Effect &amp; 4-Week Demand Forecast (+30 pts)", s_h1))

story.append(Paragraph("5A. Do Night Users Order More During the Day? (Halo / Cannibalization Check)", s_h2))
halo_rows = [
    ["Method", "Comparison", "Difference (Day Orders)", "95% CI", "p-value", "Verdict"],
    ["Naive Post-Launch", "Night users (3.439) vs Non-night (3.437)", "+0.002 (+0.05%)", "[-0.069, +0.073]", "0.960", "No effect"],
    ["Pre-Period Baseline", "Night users (3.454) vs Non-night (3.399)", "+0.055 (+1.61%)", "[-0.016, +0.126]", "0.130", "Minimal selection"],
    ["Diff-in-Diff (Post−Pre)", "Δ Day orders: Night (-0.015) vs Non (+0.038)", "-0.053", "[-0.114, +0.008]", "0.089", "No halo (ns)"],
    ["Causal ITT (Randomized)", "Free delivery (3.454) vs Control (3.421)", "+0.033 (+0.95%)", "[-0.026, +0.091]", "0.275", "No halo (ns)"],
]
story.append(make_table([[Paragraph(str(c), s_th if r == 0 else s_td) for c in row] for r, row in enumerate(halo_rows)],
                        [3.2 * cm, 5.2 * cm, 2.8 * cm, 2.6 * cm, 1.5 * cm, 2.1 * cm], header_bg=TEAL, font_size=7.0))
story.append(Spacer(1, 0.14 * cm))

story.append(Paragraph("5B. 4-Week Night Demand Forecast (Nov 23 – Dec 20, 2026)", s_h2))
story.append(Image(os.path.join(FIG_DIR, "fig4_forecast_4w.png"), width=15.4 * cm, height=6.2 * cm))
story.append(Spacer(1, 0.1 * cm))

fc_rows = [
    ["Model (14-Day Out-of-Sample Backtest)", "MAPE %", "RMSE (ord/day)", "Selection Rationale"],
    ["<b>ETS (Damped Trend, Additive Seasonal)</b>", "<b>3.12%</b>", "<b>20.3</b>", "<b>Champion:</b> Captures weekly seasonality without over-extrapolating novelty decay"],
    ["ETS (No Trend, Additive Seasonal)", "3.14%", "21.7", "Very close steady-state benchmark"],
    ["Seasonal Naive (Lag 7)", "3.91%", "27.3", "Simple same-day-last-week baseline"],
    ["Holt-Winters (Linear Trend, Additive)", "4.61%", "26.7", "Rejected: Week 1–2 novelty spike creates artificial downward slope"],
]
story.append(make_table([[Paragraph(str(c), s_th if r == 0 else s_td) for c in row] for r, row in enumerate(fc_rows)],
                        [6.2 * cm, 2.0 * cm, 2.5 * cm, 6.7 * cm], header_bg=NAVY, font_size=7.0))
story.append(Paragraph(
    "<b>Forecast Summary:</b> Next 28 days projected at <b>14,157 night orders</b> (95% PI: 12,684–15,630; avg <b>505.6/day</b>). "
    "Top-down city split (last 14-day share): Bengaluru ~4,800 (42.9 ord/store-night), Mumbai ~4,430 (39.6), Gurugram ~2,560 (22.9), Hyderabad ~2,370 (21.2). "
    "Bonus #3 (<b>Ask the Data Chat</b>) is live in the Streamlit dashboard with zero API key required.", s_small))
story.append(Spacer(1, 0.2 * cm))

story.append(Paragraph("6. AI Judgment &amp; Verification Log (M7)", s_h1))
ai_rows = [
    ["Category", "Specific Example from This Project"],
    ["<b>Where AI Helped Most</b>", "Accelerated DuckDB SQL scaffolding (store-night spine cross-join for fixed costs), statistical test harness (SRM χ², Welch t-test with CIs, DiD halo check), interactive Streamlit/Plotly dashboard, and publication-grade PDF layout."],
    ["<b>How I Verified AI Output</b>", "1) Cross-checked DuckDB Q1–Q12 outputs against independent Pandas scripts (100% match: 316,981 delivered, 3,702 duplicates).<br/>2) Audited `store_night_spine` sum: 16 stores × 56 nights × INR 2,300 = INR 20,60,800 exact match.<br/>3) Validated all forecasting models via 14-day out-of-sample backtest rather than accepting the first model."],
    ["<b>Where AI Was Wrong (Caught &amp; Fixed!)</b>", "<b>1) Cross-system duplicate trap:</b> AI's standard `drop_duplicates()` catches only 1,133 exact duplicates and misses <b>2,569 cross-system `app`/`legacy_pos` duplicates</b> (different TZ format + city casing). Fixed by deduplicating on `order_id` after normalization and proving 0 field conflicts.<br/><b>2) Timestamp auto-casting:</b> DuckDB `read_csv_auto` inferred `TIMESTAMPTZ` and broke string stripping; fixed by enforcing `VARCHAR` on ingest.<br/><b>3) Zero-variance Welch t-test &amp; over-fitted forecast:</b> Fixed division-by-zero when 100% of control paid INR 25 and 100% of free_delivery paid INR 0; rejected Linear Holt-Winters (4.61% MAPE) after backtest showed Seasonal Naive (3.91%) and Damped ETS (3.12%) beat it."],
]
story.append(make_table([[Paragraph(str(c), s_th if r == 0 else s_td) for c in row] for r, row in enumerate(ai_rows)],
                        [3.8 * cm, 13.6 * cm], header_bg=AMBER, font_size=7.4))

story.append(Spacer(1, 0.25 * cm))
story.append(callout(
    "<b>Live Links &amp; Reproducibility:</b> "
    "Dashboard: <b>https://zippto-night-owl-f822hczdzng5w2mhqckgzc.streamlit.app/</b> &nbsp;|&nbsp; "
    "Repo: <b>https://github.com/muhammadshazia18-cpu/zippto-night-owl</b><br/>"
    "Pipeline: Raw v1.1 → scripts/build_pipeline.py (DuckDB SQL + Python) → data/processed/ → app.py (Streamlit + Ask the Data) &amp; reports/Zippto_Night_Owl_Report.pdf.",
    bg=LIGHT_BG, border_color=NAVY, width=W
))

# ==========================================================
# PAGE 5: APPENDIX — COMPLETE SQL QUERIES (Q1–Q12)
# ==========================================================
story.append(PageBreak())
story.append(Paragraph("Appendix: Verified DuckDB SQL Queries (Q1–Q12, Matching Answer Table)", s_h1))
story.append(Paragraph(
    "Every answer in Section 3 (M3) is produced directly from these reproducible queries executed against the cleaned `fact_orders`, "
    "`store_night_spine`, `orders_dedup`, `raw_orders`, and `experiment_assignment` tables (`sql/02_answer_12_questions.sql`).", s_small))

sql_q12_path = os.path.join(BASE_DIR, "sql", "02_answer_12_questions.sql")
with open(sql_q12_path, encoding="utf-8") as _f:
    raw_sql_text = _f.read()

# Split into two balanced columns (Q1-Q7 left, Q8-Q12 right)
sql_blocks = [b.strip() for b in raw_sql_text.split("-- ====================") if b.strip()]
def clean_block(b):
    parts = b.split("====================")
    title = parts[0].strip()
    body = parts[1].strip() if len(parts) > 1 else ""
    return f"-- {title}\n{body}"

left_sql = "\n\n".join(clean_block(b) for b in sql_blocks[:7])
right_sql = "\n\n".join(clean_block(b) for b in sql_blocks[7:])

sql_tbl = Table(
    [[Preformatted(left_sql, s_code), Preformatted(right_sql, s_code)]],
    colWidths=[W * 0.495, W * 0.505]
)
sql_tbl.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
    ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
    ("LINEBEFORE", (1, 0), (1, -1), 0.6, BORDER),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ("TOPPADDING", (0, 0), (-1, -1), 5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
]))
story.append(sql_tbl)

doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
print("PDF report generated successfully:", PDF_PATH)
