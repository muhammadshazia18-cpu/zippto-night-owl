# 🦉 Zippto Night Owl — Are Late-Night Orders Making or Losing Money?

> **India AI Open · Round 2 · Data Analyst (Gen AI) Build**
>
> **Bottom Line:** Night orders lose **−₹21.52/order (−₹6.32L over 8 weeks)** — *not* because variable economics fail (**+₹48.71/order before fixed store cost**), but because low-density dark stores in **Hyderabad (−₹52.14)** and **Gurugram (−₹50.65)** drive **83.8% of losses**, while the **free-delivery lift collapsed from +36.6% (Wk 1) to −0.02% (Wk 8, p = 0.994)**.
>
> **Recommendation:** End the ₹25 free-delivery waiver immediately · Keep Bengaluru & Mumbai (all 8 stores turn profitable) · Consolidate Gurugram & Hyderabad (4 → 2 night stores each) → **+₹6.69L to +₹9.09L 8-week swing**.

---

## Links & Deliverables
- **Live Interactive Dashboard (Streamlit, no login):** [https://zippto-night-owl-f822hczdzng5w2mhqckgzc.streamlit.app/](https://zippto-night-owl-f822hczdzng5w2mhqckgzc.streamlit.app/)
- **Report & 1-Page CFO Memo (PDF):** [reports/Zippto_Night_Owl_Report.pdf](https://github.com/muhammadshazia18-cpu/zippto-night-owl/blob/main/reports/Zippto_Night_Owl_Report.pdf)
- **SQL Queries (DuckDB):**
  - [`sql/01_clean_tables.sql`](sql/01_clean_tables.sql) — full cleaning, UTC→IST normalization, dedup & store-night spine
  - [`sql/02_answer_12_questions.sql`](sql/02_answer_12_questions.sql) — exact SQL for Q1–Q12
  - [`sql/03_unit_economics.sql`](sql/03_unit_economics.sql) — unit economics by city & hour band

---

## The 12 Business Questions — Verified Answers

| # | Business Question | Answer |
|---|---|---|
| Q1 | Delivered orders after cleaning (all 16 weeks) | **316,981** |
| Q2 | Net GMV (GMV − refunds) by city since launch, ranked | #1 Bengaluru **₹3,21,23,771.74** · #2 Mumbai **₹2,91,64,027.49** · #3 Gurugram **₹1,70,17,372.66** · #4 Hyderabad **₹1,68,15,852.52** |
| Q3 | Share of orders since launch that are night (%) | **16.89%** (29,343 / 173,726) |
| Q4 | AOV (GMV) — Night vs Day since launch | Night: **₹475.08** · Day: **₹575.30** |
| Q5 | On-time % (within promised SLA) — Night vs Day | Night: **80.31%** (15-min SLA) · Day: **66.58%** (10-min SLA) |
| Q6 | Contribution margin / order — Night vs Day (incl. all store-nights) | Night: **−₹21.52** · Day: **+₹97.17** |
| Q7 | City with most negative CM per night order | **Hyderabad (−₹52.14/order)** |
| Q8 | Night repeat rate (% night customers with ≥2 orders) | **85.72%** (7,687 / 8,968) |
| Q9 | Refund rate (refunded GMV % of GMV) — Night vs Day | Night: **2.72%** · Day: **1.81%** |
| Q10 | Duplicate order rows removed | **3,702** (1,133 exact + 2,569 cross-system `app`/`legacy_pos`) |
| Q11 | Raw rows stamped in UTC | **102,224** (`source_system = 'legacy_pos'`) |
| Q12 | Experiment night orders/user (Free Del vs Ctrl) & % lift | Free Del: **0.7467** · Ctrl: **0.6501** · Lift: **+14.85%** *(novelty decayed to −0.02% by Wk 8!)* |

---

## Key Charts

### Unit Economics Bridge (Night vs Day)
![Margin Waterfall](reports/figures/fig1_margin_waterfall.png)

### Fixing Night Profitability by City (Ending Free Delivery)
![City Night Margin](reports/figures/fig2_city_night_margin.png)

### Experiment Novelty Decay (Week 1 → Week 8)
![Novelty Effect](reports/figures/fig3_novelty_effect.png)

### 4-Week Night Demand Forecast (ETS Damped, 3.12% Backtest MAPE)
![4-Week Forecast](reports/figures/fig4_forecast_4w.png)

---

## How to Run Locally
```bash
pip install -r requirements.txt
# 1. Place raw dataset CSVs in data/raw/
# 2. Rebuild DuckDB warehouse, SQL answers & processed artifacts:
python scripts/build_pipeline.py
python scripts/supplement_and_charts.py
python scripts/generate_pdf_report.py
# 3. Launch interactive dashboard + Ask the Data chat:
streamlit run app.py
```

## Project Structure
```text
zippto-night-owl/
├── app.py                              # Streamlit dashboard + Ask the Data chat (no API key needed)
├── requirements.txt                    # Minimal dependencies for Streamlit Cloud
├── sql/
│   ├── 01_clean_tables.sql             # Normalization, UTC->IST, dedup, refund join, store-night spine
│   ├── 02_answer_12_questions.sql      # Q1–Q12 exact DuckDB SQL
│   └── 03_unit_economics.sql           # Unit economics by city & hour band
├── scripts/
│   ├── explore_data.py                 # Deep data audit
│   ├── build_pipeline.py               # Reproducible DuckDB + Python analytics pipeline
│   ├── supplement_and_charts.py        # Forecast model comparison, scenarios & matplotlib charts
│   └── generate_pdf_report.py          # ReportLab PDF builder (Page 1 = CFO Memo)
├── data/processed/                     # Compact parquet cube + verified CSV/JSON outputs
└── reports/
    ├── Zippto_Night_Owl_Report.pdf     # Full report + 1-page CFO Memo + AI Judgment
    └── figures/                        # High-res charts
```
