"""
Zippto Night Owl — End-to-End Reproducible Analytics Pipeline
Builds DuckDB warehouse, executes SQL cleaning & 12 business questions,
runs unit economics, A/B experiment readout, halo analysis, and 4-week forecast.
"""

import json
import os
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.tsa.holtwinters import ExponentialSmoothing

BASE_DIR = r"C:\Users\Muhammad Shazia\.gemini\antigravity\scratch\zippto-night-owl"
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")
SQL_DIR = os.path.join(BASE_DIR, "sql")
DB_PATH = os.path.join(BASE_DIR, "data", "zippto.duckdb")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SQL_DIR, exist_ok=True)

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

with open(os.path.join(RAW_DIR, "cost_sheet.json")) as f:
    cost_sheet = json.load(f)

GM_RATE = cost_sheet["gross_margin_on_goods"]          # 0.22
PKG_COST = cost_sheet["packaging_cost_per_order"]      # 7.0
NIGHT_STORE_COST = cost_sheet["night_store_cost_per_store_per_night_inr"]  # 2300.0

print("1. Initializing DuckDB and loading raw CSVs...")
con = duckdb.connect(DB_PATH)

raw_orders_path = os.path.join(RAW_DIR, "orders.csv").replace("\\", "/")
customers_path = os.path.join(RAW_DIR, "customers.csv").replace("\\", "/")
stores_path = os.path.join(RAW_DIR, "stores.csv").replace("\\", "/")
riders_path = os.path.join(RAW_DIR, "riders.csv").replace("\\", "/")
exp_path = os.path.join(RAW_DIR, "experiment_assignment.csv").replace("\\", "/")
cost_rider_path = os.path.join(RAW_DIR, "cost_rider_by_hour.csv").replace("\\", "/")

con.execute(f"CREATE TABLE raw_orders AS SELECT * FROM read_csv_auto('{raw_orders_path}', types={{'order_id': 'VARCHAR', 'promo_code': 'VARCHAR', 'created_at': 'VARCHAR'}});")
con.execute(f"CREATE TABLE customers AS SELECT * FROM read_csv_auto('{customers_path}');")
con.execute(f"CREATE TABLE stores AS SELECT * FROM read_csv_auto('{stores_path}');")
con.execute(f"CREATE TABLE riders AS SELECT * FROM read_csv_auto('{riders_path}');")
con.execute(f"CREATE TABLE experiment_assignment AS SELECT * FROM read_csv_auto('{exp_path}');")
con.execute(f"CREATE TABLE cost_rider_by_hour AS SELECT * FROM read_csv_auto('{cost_rider_path}');")

# Clean SQL transformation (also saved to sql/01_clean_tables.sql)
CLEAN_SQL = f"""
-- Zippto Night Owl: Data Cleaning & Enrichment Pipeline (DuckDB SQL)
-- 1. Normalize city spellings (13 raw variants -> 4 canonical cities)
-- 2. Normalize timestamps: legacy_pos (UTC, trailing 'Z') -> IST (+05:30)
-- 3. Deduplicate on order_id (catches both exact & cross-system app/legacy_pos dupes)
-- 4. Separate refunds (negative rows ending '-R') and link to original order_id
-- 5. Remove test orders (is_test = TRUE) and keep delivered orders for analytics
-- 6. Build store-night spine so fixed night store cost (INR 2,300/store-night)
--    covers ALL night-enabled store-nights since launch, including zero-order nights.

CREATE OR REPLACE TABLE orders_normalized AS
SELECT
    order_id,
    customer_id,
    store_id,
    rider_id,
    city AS city_raw,
    CASE LOWER(TRIM(city))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr'       THEN 'Bengaluru'
        WHEN 'mumbai'    THEN 'Mumbai'
        WHEN 'bombay'    THEN 'Mumbai'
        WHEN 'gurugram'  THEN 'Gurugram'
        WHEN 'gurgaon'   THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd'       THEN 'Hyderabad'
        ELSE TRIM(city)
    END AS city,
    created_at AS created_at_raw,
    source_system,
    (source_system = 'legacy_pos') AS is_utc_raw,
    CASE
        WHEN source_system = 'legacy_pos'
            THEN CAST(TRY_CAST(created_at AS TIMESTAMPTZ) AT TIME ZONE 'Asia/Kolkata' AS TIMESTAMP)
        ELSE TRY_CAST(created_at AS TIMESTAMP)
    END AS created_at_ist,
    status,
    gmv,
    discount,
    delivery_fee,
    COALESCE(promo_code, 'NONE') AS promo_code,
    promised_minutes,
    delivered_minutes,
    is_test
FROM raw_orders;

CREATE OR REPLACE TABLE orders_dedup AS
SELECT * EXCLUDE (rn)
FROM (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY CASE WHEN source_system = 'app' THEN 0 ELSE 1 END, created_at_ist
        ) AS rn
    FROM orders_normalized
)
WHERE rn = 1;

CREATE OR REPLACE TABLE refunds_clean AS
SELECT
    order_id AS refund_order_id,
    REGEXP_REPLACE(order_id, '-R$', '') AS base_order_id,
    ABS(gmv) AS refund_amount,
    created_at_ist AS refund_created_at_ist
FROM orders_dedup
WHERE status = 'REFUNDED' AND is_test = FALSE;

CREATE OR REPLACE TABLE store_night_spine AS
WITH night_stores AS (
    SELECT store_id, city
    FROM stores
    WHERE night_enabled = TRUE
),
launch_nights AS (
    SELECT CAST(d AS DATE) AS night_date
    FROM generate_series(DATE '2026-09-28', DATE '2026-11-22', INTERVAL 1 DAY) AS t(d)
),
delivered_night_counts AS (
    SELECT
        store_id,
        CAST(created_at_ist AS DATE) AS night_date,
        COUNT(*) AS orders_in_store_night
    FROM orders_dedup
    WHERE status = 'DELIVERED'
      AND is_test = FALSE
      AND created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
      AND EXTRACT(HOUR FROM created_at_ist) BETWEEN 0 AND 3
    GROUP BY 1, 2
)
SELECT
    ns.store_id,
    ns.city,
    ln.night_date,
    COALESCE(dnc.orders_in_store_night, 0) AS orders_in_store_night,
    {NIGHT_STORE_COST} AS store_night_cost_inr,
    CASE
        WHEN COALESCE(dnc.orders_in_store_night, 0) > 0
            THEN {NIGHT_STORE_COST} / dnc.orders_in_store_night
        ELSE 0.0
    END AS allocated_cost_per_order
FROM night_stores ns
CROSS JOIN launch_nights ln
LEFT JOIN delivered_night_counts dnc
    ON ns.store_id = dnc.store_id AND ln.night_date = dnc.night_date;

CREATE OR REPLACE TABLE fact_orders AS
SELECT
    o.order_id,
    o.customer_id,
    o.store_id,
    o.rider_id,
    o.city,
    o.city_raw,
    o.source_system,
    o.is_utc_raw,
    o.created_at_ist,
    CAST(o.created_at_ist AS DATE) AS order_date,
    EXTRACT(HOUR FROM o.created_at_ist)::INT AS hour_ist,
    CASE
        WHEN EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3 THEN 'Night'
        ELSE 'Day'
    END AS daypart,
    CASE
        WHEN EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3 THEN '00-03 (Night)'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 6 AND 11 THEN '06-11 (Morning)'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 12 AND 16 THEN '12-16 (Afternoon)'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 17 AND 21 THEN '17-21 (Evening Peak)'
        ELSE '22-23 (Late Evening)'
    END AS hour_band,
    (o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') AS is_post_launch,
    (FLOOR(DATEDIFF('day', DATE '2026-08-03', CAST(o.created_at_ist AS DATE)) / 7) + 1)::INT AS week_num,
    CASE
        WHEN o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
            THEN (FLOOR(DATEDIFF('day', DATE '2026-09-28', CAST(o.created_at_ist AS DATE)) / 7) + 1)::INT
        ELSE NULL
    END AS post_launch_week,
    o.gmv,
    o.discount,
    o.delivery_fee,
    o.promo_code,
    o.promised_minutes,
    o.delivered_minutes,
    (o.delivered_minutes <= o.promised_minutes) AS is_on_time,
    COALESCE(r.refund_amount, 0.0) AS refund_amount,
    (r.refund_amount IS NOT NULL) AS is_refunded,
    (o.gmv - COALESCE(r.refund_amount, 0.0)) AS net_gmv,
    s.night_enabled,
    c.signup_date,
    e.experiment_group,
    cr.rider_cost_per_order AS rider_cost,
    {PKG_COST} AS packaging_cost,
    CASE
        WHEN o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
         AND EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3
         AND s.night_enabled = TRUE
            THEN COALESCE(sns.allocated_cost_per_order, 0.0)
        ELSE 0.0
    END AS night_store_cost_alloc,
    ({GM_RATE} * (o.gmv - o.discount) + o.delivery_fee) AS net_revenue,
    ({GM_RATE} * (o.gmv - o.discount) + o.delivery_fee)
        - cr.rider_cost_per_order
        - {PKG_COST}
        - CASE
            WHEN o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
             AND EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3
             AND s.night_enabled = TRUE
                THEN COALESCE(sns.allocated_cost_per_order, 0.0)
            ELSE 0.0
          END AS contribution_margin,
    ({GM_RATE} * (o.gmv - COALESCE(r.refund_amount, 0.0) - o.discount) + o.delivery_fee)
        - cr.rider_cost_per_order
        - {PKG_COST}
        - CASE
            WHEN o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
             AND EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3
             AND s.night_enabled = TRUE
                THEN COALESCE(sns.allocated_cost_per_order, 0.0)
            ELSE 0.0
          END AS contribution_margin_net_refunds
FROM orders_dedup o
LEFT JOIN refunds_clean r
    ON o.order_id = r.base_order_id
LEFT JOIN stores s
    ON o.store_id = s.store_id
LEFT JOIN customers c
    ON o.customer_id = c.customer_id
LEFT JOIN experiment_assignment e
    ON o.customer_id = e.customer_id
LEFT JOIN cost_rider_by_hour cr
    ON EXTRACT(HOUR FROM o.created_at_ist)::INT = cr.hour
LEFT JOIN store_night_spine sns
    ON o.store_id = sns.store_id
   AND CAST(o.created_at_ist AS DATE) = sns.night_date
   AND EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3
WHERE o.status = 'DELIVERED'
  AND o.is_test = FALSE;
"""

with open(os.path.join(SQL_DIR, "01_clean_tables.sql"), "w", encoding="utf-8") as f:
    f.write(CLEAN_SQL)

con.execute(CLEAN_SQL)
print("2. Clean DuckDB tables built successfully!")

# Verify timezone conversion directly in SQL
tz_check = con.execute("""
    SELECT
        COUNT(*) AS total_raw,
        SUM(CASE WHEN is_utc_raw THEN 1 ELSE 0 END) AS utc_raw,
        MIN(created_at_ist) AS min_ist,
        MAX(created_at_ist) AS max_ist
    FROM orders_normalized
""").fetchdf()
print("TZ check:", tz_check.to_dict(orient="records")[0])

# ============================================================
# M1: DATA QUALITY SUMMARY
# ============================================================
raw_df = con.execute("SELECT * FROM orders_normalized").fetchdf()
dq_city_fix = con.execute("""
    SELECT city_raw, city AS city_clean, COUNT(*) AS raw_rows
    FROM orders_normalized
    GROUP BY 1, 2
    ORDER BY 2, 3 DESC
""").fetchdf()
dq_city_fix.to_csv(os.path.join(OUT_DIR, "dq_city_mapping.csv"), index=False)

dq_tz_flips = con.execute("""
    SELECT
        CASE WHEN EXTRACT(HOUR FROM TRY_CAST(REPLACE(created_at_raw, 'Z', '') AS TIMESTAMP)) BETWEEN 0 AND 3
             THEN 'Night (Naive)' ELSE 'Day (Naive)' END AS naive_daypart,
        daypart AS ist_daypart,
        COUNT(*) AS orders_post_launch
    FROM orders_dedup o
    JOIN fact_orders f USING (order_id)
    WHERE f.is_post_launch = TRUE
    GROUP BY 1, 2
    ORDER BY 1, 2
""").fetchdf()
dq_tz_flips.to_csv(os.path.join(OUT_DIR, "dq_tz_flips.csv"), index=False)

dq_refund_timing = con.execute("""
    SELECT
        f.daypart AS order_daypart,
        CASE WHEN EXTRACT(HOUR FROM r.refund_created_at_ist) BETWEEN 0 AND 3 THEN 'Night' ELSE 'Day' END AS refund_ts_daypart,
        COUNT(*) AS refund_rows,
        ROUND(SUM(r.refund_amount), 2) AS refund_gmv
    FROM refunds_clean r
    JOIN fact_orders f ON r.base_order_id = f.order_id
    WHERE f.is_post_launch = TRUE
    GROUP BY 1, 2
    ORDER BY 1, 2
""").fetchdf()
dq_refund_timing.to_csv(os.path.join(OUT_DIR, "dq_refund_timing.csv"), index=False)

dq_counts = con.execute("""
    SELECT
        (SELECT COUNT(*) FROM raw_orders) AS raw_rows,
        (SELECT COUNT(*) FROM orders_dedup) AS unique_order_ids,
        (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS duplicate_rows_removed,
        (SELECT COUNT(*) FROM orders_normalized WHERE is_utc_raw) AS utc_raw_rows,
        (SELECT COUNT(*) FROM orders_dedup WHERE is_utc_raw) AS utc_dedup_rows,
        (SELECT COUNT(*) FROM orders_normalized WHERE city_raw != city) AS city_nonstandard_raw_rows,
        (SELECT COUNT(*) FROM orders_dedup WHERE is_test = TRUE) AS test_orders_unique,
        (SELECT COUNT(*) FROM orders_normalized WHERE is_test = TRUE) AS test_orders_raw,
        (SELECT COUNT(*) FROM orders_dedup WHERE status = 'REFUNDED' AND is_test = FALSE) AS refund_rows_unique,
        (SELECT COUNT(*) FROM orders_normalized WHERE status = 'REFUNDED') AS refund_rows_raw,
        (SELECT COUNT(*) FROM orders_dedup WHERE status = 'CANCELLED' AND is_test = FALSE) AS cancelled_orders_unique,
        (SELECT COUNT(*) FROM orders_normalized WHERE status = 'CANCELLED') AS cancelled_orders_raw,
        (SELECT COUNT(*) FROM fact_orders) AS clean_delivered_all_16w,
        (SELECT COUNT(*) FROM fact_orders WHERE is_post_launch) AS clean_delivered_post_launch,
        (SELECT COUNT(*) FROM fact_orders WHERE is_post_launch AND daypart = 'Night') AS clean_night_orders,
        (SELECT COUNT(*) FROM fact_orders WHERE is_post_launch AND daypart = 'Day') AS clean_day_orders
""").fetchdf().to_dict(orient="records")[0]

# Exact vs cross-system dupes
exact_dupes = int(con.execute("""
    SELECT COUNT(*) - COUNT(DISTINCT (order_id, customer_id, store_id, rider_id, city, created_at, source_system, status, gmv, discount, delivery_fee, promo_code, promised_minutes, delivered_minutes, is_test))
    FROM raw_orders
""").fetchone()[0])
dq_counts["exact_full_row_duplicates"] = exact_dupes
dq_counts["cross_system_duplicates"] = dq_counts["duplicate_rows_removed"] - exact_dupes

with open(os.path.join(OUT_DIR, "dq_summary.json"), "w") as f:
    json.dump(dq_counts, f, indent=2, default=str)

# Check night store spine integrity
spine_check = con.execute("""
    SELECT
        COUNT(*) AS total_store_nights,
        SUM(CASE WHEN orders_in_store_night = 0 THEN 1 ELSE 0 END) AS zero_order_store_nights,
        SUM(store_night_cost_inr) AS total_fixed_night_cost,
        SUM(CASE WHEN orders_in_store_night > 0 THEN store_night_cost_inr ELSE 0 END) AS allocated_fixed_night_cost
    FROM store_night_spine
""").fetchdf().to_dict(orient="records")[0]
print("Store-night spine check:", spine_check)

# ============================================================
# M3: THE 12 BUSINESS QUESTIONS (EXACT SQL)
# ============================================================
print("3. Answering all 12 business questions via SQL...")

q_sql = {
    "Q1": """
-- Q1: Delivered orders after cleaning (all 16 weeks)
SELECT COUNT(*) AS delivered_orders_all_16w
FROM fact_orders;""",

    "Q2": """
-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked
SELECT
    city,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS refunds,
    ROUND(SUM(net_gmv), 2) AS net_gmv,
    RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank
FROM fact_orders
WHERE is_post_launch = TRUE
GROUP BY city
ORDER BY net_gmv DESC;""",

    "Q3": """
-- Q3: Share of orders since launch that are night orders (%)
SELECT
    COUNT(*) AS total_orders_post_launch,
    SUM(CASE WHEN daypart = 'Night' THEN 1 ELSE 0 END) AS night_orders,
    ROUND(100.0 * SUM(CASE WHEN daypart = 'Night' THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_share_pct
FROM fact_orders
WHERE is_post_launch = TRUE;""",

    "Q4": """
-- Q4: Average order value (GMV) of night and day orders since launch
SELECT
    daypart,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv,
    ROUND(AVG(gmv - discount), 2) AS aov_after_discount,
    ROUND(AVG(net_gmv), 2) AS avg_net_gmv
FROM fact_orders
WHERE is_post_launch = TRUE
GROUP BY daypart
ORDER BY daypart DESC;""",

    "Q5": """
-- Q5: On-time % (delivered within promised minutes) for night and day since launch
SELECT
    daypart,
    COUNT(*) AS orders,
    SUM(CASE WHEN is_on_time THEN 1 ELSE 0 END) AS on_time_orders,
    ROUND(100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct,
    ROUND(AVG(delivered_minutes), 2) AS avg_delivered_min,
    ROUND(AVG(promised_minutes), 2) AS avg_promised_min
FROM fact_orders
WHERE is_post_launch = TRUE
GROUP BY daypart
ORDER BY daypart DESC;""",

    "Q6": """
-- Q6: Contribution margin per order for night and day since launch
-- Includes all night-enabled store-nights (2,300 INR/store-night), even zero-order nights
WITH store_night_totals AS (
    SELECT SUM(store_night_cost_inr) AS total_fixed_night_cost
    FROM store_night_spine
),
agg AS (
    SELECT
        daypart,
        COUNT(*) AS orders,
        SUM(gmv) AS gmv,
        SUM(discount) AS discount,
        SUM(delivery_fee) AS delivery_fee,
        SUM(net_revenue) AS net_revenue,
        SUM(rider_cost) AS rider_cost,
        SUM(packaging_cost) AS packaging_cost,
        SUM(night_store_cost_alloc) AS night_store_cost,
        SUM(contribution_margin) AS total_cm,
        SUM(contribution_margin_net_refunds) AS total_cm_net_ref
    FROM fact_orders
    WHERE is_post_launch = TRUE
    GROUP BY daypart
)
SELECT
    a.daypart,
    a.orders,
    ROUND(a.gmv / a.orders, 2) AS gmv_per_order,
    ROUND(a.discount / a.orders, 2) AS discount_per_order,
    ROUND(a.delivery_fee / a.orders, 2) AS delivery_fee_per_order,
    ROUND(a.net_revenue / a.orders, 2) AS net_rev_per_order,
    ROUND(a.rider_cost / a.orders, 2) AS rider_cost_per_order,
    ROUND(a.packaging_cost / a.orders, 2) AS pkg_cost_per_order,
    ROUND(CASE WHEN a.daypart = 'Night' THEN s.total_fixed_night_cost / a.orders ELSE 0.0 END, 2) AS night_store_cost_per_order,
    ROUND((a.net_revenue - a.rider_cost - a.packaging_cost - CASE WHEN a.daypart = 'Night' THEN s.total_fixed_night_cost ELSE 0.0 END) / a.orders, 2) AS cm_per_order,
    ROUND(a.total_cm_net_ref / a.orders, 2) AS cm_per_order_net_refunds,
    ROUND(a.net_revenue - a.rider_cost - a.packaging_cost - CASE WHEN a.daypart = 'Night' THEN s.total_fixed_night_cost ELSE 0.0 END, 2) AS total_cm
FROM agg a
CROSS JOIN store_night_totals s
ORDER BY a.daypart DESC;""",

    "Q7": """
-- Q7: Which city has the most negative contribution margin per night order?
WITH city_night_fixed AS (
    SELECT city, SUM(store_night_cost_inr) AS fixed_night_cost
    FROM store_night_spine
    GROUP BY city
),
city_night_orders AS (
    SELECT
        city,
        COUNT(*) AS night_orders,
        SUM(net_revenue) AS net_revenue,
        SUM(rider_cost) AS rider_cost,
        SUM(packaging_cost) AS packaging_cost,
        SUM(refund_amount) AS refund_amount
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
    GROUP BY city
)
SELECT
    o.city,
    o.night_orders,
    ROUND(o.net_revenue / o.night_orders, 2) AS net_rev_per_order,
    ROUND(o.rider_cost / o.night_orders, 2) AS rider_cost_per_order,
    ROUND(o.packaging_cost / o.night_orders, 2) AS pkg_cost_per_order,
    ROUND(f.fixed_night_cost / o.night_orders, 2) AS night_store_cost_per_order,
    ROUND((o.net_revenue - o.rider_cost - o.packaging_cost - f.fixed_night_cost) / o.night_orders, 2) AS cm_per_night_order,
    ROUND(o.net_revenue - o.rider_cost - o.packaging_cost - f.fixed_night_cost, 2) AS total_night_cm
FROM city_night_orders o
JOIN city_night_fixed f USING (city)
ORDER BY cm_per_night_order ASC;""",

    "Q8": """
-- Q8: Night repeat rate (% of night customers since launch with >= 2 night orders)
WITH cust_night AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS unique_night_customers,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_night;""",

    "Q9": """
-- Q9: Refund rate (refunded GMV as % of GMV) for night and day since launch
-- Refunds are linked by base order_id to attribute to original order's daypart
SELECT
    daypart,
    COUNT(*) AS orders,
    SUM(CASE WHEN is_refunded THEN 1 ELSE 0 END) AS refunded_orders,
    ROUND(100.0 * SUM(CASE WHEN is_refunded THEN 1 ELSE 0 END) / COUNT(*), 2) AS order_refund_rate_pct,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS gmv_refund_rate_pct
FROM fact_orders
WHERE is_post_launch = TRUE
GROUP BY daypart
ORDER BY daypart DESC;""",

    "Q10": """
-- Q10: Duplicate order rows removed (deduplicated on order_id)
SELECT
    (SELECT COUNT(*) FROM raw_orders) AS raw_rows,
    (SELECT COUNT(*) FROM orders_dedup) AS unique_order_ids,
    (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS duplicate_rows_removed;""",

    "Q11": """
-- Q11: Raw rows with timestamps stamped in UTC
SELECT
    COUNT(*) AS utc_raw_rows
FROM raw_orders
WHERE source_system = 'legacy_pos';""",

    "Q12": """
-- Q12: Experiment night orders per assigned user (free_delivery vs control) & % lift
WITH assigned AS (
    SELECT experiment_group, COUNT(*) AS assigned_users
    FROM experiment_assignment
    GROUP BY experiment_group
),
night_orders AS (
    SELECT
        e.experiment_group,
        COUNT(f.order_id) AS night_orders
    FROM experiment_assignment e
    LEFT JOIN fact_orders f
        ON e.customer_id = f.customer_id
       AND f.is_post_launch = TRUE
       AND f.daypart = 'Night'
    GROUP BY e.experiment_group
),
rates AS (
    SELECT
        a.experiment_group,
        a.assigned_users,
        n.night_orders,
        1.0 * n.night_orders / a.assigned_users AS orders_per_user
    FROM assigned a
    JOIN night_orders n USING (experiment_group)
)
SELECT
    r.experiment_group,
    r.assigned_users,
    r.night_orders,
    ROUND(r.orders_per_user, 4) AS night_orders_per_user,
    ROUND(100.0 * (
        (SELECT orders_per_user FROM rates WHERE experiment_group = 'free_delivery') /
        (SELECT orders_per_user FROM rates WHERE experiment_group = 'control') - 1.0
    ), 2) AS lift_pct_overall
FROM rates r
ORDER BY r.experiment_group DESC;"""
}

# Save combined SQL file
with open(os.path.join(SQL_DIR, "02_answer_12_questions.sql"), "w", encoding="utf-8") as f:
    for k, q in q_sql.items():
        f.write(f"-- ==================== {k} ====================\n{q.strip()}\n\n")

# Run all 12 queries and store results
q_results = {}
for k, q in q_sql.items():
    df_res = con.execute(q).fetchdf()
    q_results[k] = df_res.to_dict(orient="records")
    print(f"\n[{k}]")
    print(df_res.to_string(index=False))

# Fix lift_pct_overall properly (group by made it null/per-row)
fd_row = [r for r in q_results["Q12"] if r["experiment_group"] == "free_delivery"][0]
ct_row = [r for r in q_results["Q12"] if r["experiment_group"] == "control"][0]
q12_lift = (fd_row["night_orders"] / fd_row["assigned_users"]) / (ct_row["night_orders"] / ct_row["assigned_users"]) - 1
q_results["Q12_summary"] = {
    "free_delivery_users": fd_row["assigned_users"],
    "free_delivery_night_orders": fd_row["night_orders"],
    "free_delivery_orders_per_user": round(fd_row["night_orders"] / fd_row["assigned_users"], 4),
    "control_users": ct_row["assigned_users"],
    "control_night_orders": ct_row["night_orders"],
    "control_orders_per_user": round(ct_row["night_orders"] / ct_row["assigned_users"], 4),
    "pct_lift": round(q12_lift * 100, 2)
}
print("\n[Q12 EXACT LIFT]:", q_results["Q12_summary"])

with open(os.path.join(OUT_DIR, "q12_answers.json"), "w") as f:
    json.dump(q_results, f, indent=2, default=str)

# ============================================================
# M2: UNIT ECONOMICS BY HOUR BAND & CITY (+ BY HOUR)
# ============================================================
print("\n4. Computing M2 Unit Economics...")
ue_city_hourband = con.execute("""
    SELECT
        city,
        hour_band,
        daypart,
        COUNT(*) AS orders,
        ROUND(AVG(gmv), 2) AS aov_gmv,
        ROUND(AVG(discount), 2) AS avg_discount,
        ROUND(AVG(delivery_fee), 2) AS avg_delivery_fee,
        ROUND(AVG(net_revenue), 2) AS avg_net_rev,
        ROUND(AVG(rider_cost), 2) AS avg_rider_cost,
        ROUND(AVG(packaging_cost), 2) AS avg_pkg_cost,
        ROUND(AVG(night_store_cost_alloc), 2) AS avg_night_store_cost,
        ROUND(AVG(contribution_margin), 2) AS cm_per_order,
        ROUND(AVG(contribution_margin_net_refunds), 2) AS cm_per_order_net_ref,
        ROUND(SUM(contribution_margin), 2) AS total_cm,
        ROUND(100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct,
        ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
    FROM fact_orders
    WHERE is_post_launch = TRUE
    GROUP BY city, hour_band, daypart
    ORDER BY city, hour_band;
""").fetchdf()
ue_city_hourband.to_csv(os.path.join(OUT_DIR, "unit_economics_city_hourband.csv"), index=False)

ue_city_daypart = con.execute("""
    SELECT
        city,
        daypart,
        COUNT(*) AS orders,
        ROUND(SUM(gmv), 2) AS gross_gmv,
        ROUND(SUM(net_gmv), 2) AS net_gmv,
        ROUND(AVG(gmv), 2) AS aov_gmv,
        ROUND(AVG(discount), 2) AS avg_discount,
        ROUND(AVG(delivery_fee), 2) AS avg_delivery_fee,
        ROUND(AVG(net_revenue), 2) AS avg_net_rev,
        ROUND(AVG(rider_cost), 2) AS avg_rider_cost,
        ROUND(AVG(packaging_cost), 2) AS avg_pkg_cost,
        ROUND(AVG(night_store_cost_alloc), 2) AS avg_night_store_cost,
        ROUND(AVG(contribution_margin), 2) AS cm_per_order,
        ROUND(AVG(contribution_margin_net_refunds), 2) AS cm_per_order_net_ref,
        ROUND(SUM(contribution_margin), 2) AS total_cm,
        ROUND(100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct,
        ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
    FROM fact_orders
    WHERE is_post_launch = TRUE
    GROUP BY city, daypart
    ORDER BY daypart DESC, cm_per_order ASC;
""").fetchdf()
ue_city_daypart.to_csv(os.path.join(OUT_DIR, "unit_economics_city_daypart.csv"), index=False)

ue_by_hour = con.execute("""
    SELECT
        hour_ist,
        daypart,
        COUNT(*) AS orders,
        ROUND(AVG(gmv), 2) AS aov_gmv,
        ROUND(AVG(net_revenue), 2) AS avg_net_rev,
        ROUND(AVG(rider_cost), 2) AS avg_rider_cost,
        ROUND(AVG(packaging_cost), 2) AS avg_pkg_cost,
        ROUND(AVG(night_store_cost_alloc), 2) AS avg_night_store_cost,
        ROUND(AVG(contribution_margin), 2) AS cm_per_order,
        ROUND(SUM(contribution_margin), 2) AS total_cm,
        ROUND(100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
    FROM fact_orders
    WHERE is_post_launch = TRUE
    GROUP BY hour_ist, daypart
    ORDER BY hour_ist;
""").fetchdf()
ue_by_hour.to_csv(os.path.join(OUT_DIR, "unit_economics_by_hour.csv"), index=False)

# Pre-launch vs post-launch city comparison (did night launch hurt or help?)
ue_pre_post = con.execute("""
    SELECT
        is_post_launch,
        daypart,
        COUNT(*) AS orders,
        ROUND(SUM(gmv), 2) AS gross_gmv,
        ROUND(AVG(gmv), 2) AS aov_gmv,
        ROUND(AVG(contribution_margin), 2) AS cm_per_order,
        ROUND(SUM(contribution_margin), 2) AS total_cm
    FROM fact_orders
    GROUP BY 1, 2
    ORDER BY 1, 2;
""").fetchdf()
ue_pre_post.to_csv(os.path.join(OUT_DIR, "unit_economics_pre_post.csv"), index=False)

# Break-even analysis for Night orders
night_be = con.execute("""
    SELECT
        city,
        COUNT(*) AS night_orders,
        COUNT(DISTINCT store_id) AS night_stores,
        AVG(gmv) AS aov,
        AVG(discount) AS avg_disc,
        AVG(delivery_fee) AS avg_fee,
        AVG(rider_cost) AS avg_rider,
        AVG(packaging_cost) AS avg_pkg,
        AVG(night_store_cost_alloc) AS avg_fixed,
        AVG(net_revenue - rider_cost - packaging_cost) AS cm_before_fixed
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
    GROUP BY city
    ORDER BY city;
""").fetchdf()
night_be["min_orders_per_store_night_breakeven"] = np.where(
    night_be["cm_before_fixed"] > 0,
    (NIGHT_STORE_COST / night_be["cm_before_fixed"]).round(1),
    np.inf
)
night_be["actual_orders_per_store_night"] = (night_be["night_orders"] / (night_be["night_stores"] * 56)).round(1)
night_be["breakeven_aov_at_current_vol"] = (
    (night_be["avg_rider"] + night_be["avg_pkg"] + night_be["avg_fixed"] - night_be["avg_fee"]) / GM_RATE + night_be["avg_disc"]
).round(2)
night_be.to_csv(os.path.join(OUT_DIR, "night_breakeven_by_city.csv"), index=False)

# Promo code breakdown at night
promo_night = con.execute("""
    SELECT
        daypart,
        promo_code,
        COUNT(*) AS orders,
        ROUND(AVG(gmv), 2) AS aov,
        ROUND(AVG(discount), 2) AS avg_discount,
        ROUND(AVG(delivery_fee), 2) AS avg_fee,
        ROUND(AVG(contribution_margin), 2) AS cm_per_order,
        ROUND(SUM(contribution_margin), 2) AS total_cm
    FROM fact_orders
    WHERE is_post_launch = TRUE
    GROUP BY 1, 2
    ORDER BY 1 DESC, 3 DESC;
""").fetchdf()
promo_night.to_csv(os.path.join(OUT_DIR, "promo_breakdown.csv"), index=False)

# Store-level night economics
store_night_econ = con.execute("""
    WITH sn_fixed AS (
        SELECT store_id, city, SUM(store_night_cost_inr) AS fixed_cost
        FROM store_night_spine
        GROUP BY store_id, city
    )
    SELECT
        f.store_id,
        f.city,
        COUNT(*) AS night_orders,
        ROUND(COUNT(*) / 56.0, 1) AS avg_orders_per_night,
        ROUND(AVG(f.gmv), 2) AS aov,
        ROUND(AVG(f.net_revenue), 2) AS avg_net_rev,
        ROUND(AVG(f.rider_cost + f.packaging_cost), 2) AS avg_var_cost,
        ROUND(sf.fixed_cost / COUNT(*), 2) AS avg_fixed_cost,
        ROUND((SUM(f.net_revenue - f.rider_cost - f.packaging_cost) - sf.fixed_cost) / COUNT(*), 2) AS cm_per_night_order,
        ROUND(SUM(f.net_revenue - f.rider_cost - f.packaging_cost) - sf.fixed_cost, 2) AS total_night_cm,
        ROUND(100.0 * AVG(CASE WHEN f.is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
    FROM fact_orders f
    JOIN sn_fixed sf ON f.store_id = sf.store_id
    WHERE f.is_post_launch = TRUE AND f.daypart = 'Night'
    GROUP BY f.store_id, f.city, sf.fixed_cost
    ORDER BY cm_per_night_order ASC;
""").fetchdf()
store_night_econ.to_csv(os.path.join(OUT_DIR, "store_night_economics.csv"), index=False)

with open(os.path.join(SQL_DIR, "03_unit_economics.sql"), "w", encoding="utf-8") as f:
    f.write("""-- Unit Economics by City & Hour Band (Post-Launch)
SELECT
    city,
    hour_band,
    daypart,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv,
    ROUND(AVG(discount), 2) AS avg_discount,
    ROUND(AVG(delivery_fee), 2) AS avg_delivery_fee,
    ROUND(AVG(net_revenue), 2) AS avg_net_rev,
    ROUND(AVG(rider_cost), 2) AS avg_rider_cost,
    ROUND(AVG(packaging_cost), 2) AS avg_pkg_cost,
    ROUND(AVG(night_store_cost_alloc), 2) AS avg_night_store_cost,
    ROUND(AVG(contribution_margin), 2) AS cm_per_order,
    ROUND(SUM(contribution_margin), 2) AS total_cm
FROM fact_orders
WHERE is_post_launch = TRUE
GROUP BY city, hour_band, daypart
ORDER BY city, hour_band;
""")

# ============================================================
# M4: EXPERIMENT READOUT (RIGOROUS STATISTICAL ANALYSIS)
# ============================================================
print("5. Running M4 Experiment Readout...")

user_exp = con.execute("""
    WITH pre AS (
        SELECT
            customer_id,
            COUNT(*) AS pre_orders,
            SUM(gmv) AS pre_gmv,
            AVG(gmv) AS pre_aov,
            SUM(contribution_margin) AS pre_cm
        FROM fact_orders
        WHERE is_post_launch = FALSE
        GROUP BY customer_id
    ),
    post_night AS (
        SELECT
            customer_id,
            COUNT(*) AS post_night_orders,
            SUM(gmv) AS post_night_gmv,
            SUM(delivery_fee) AS post_night_fee,
            SUM(discount) AS post_night_disc,
            SUM(contribution_margin) AS post_night_cm,
            SUM(net_revenue - rider_cost - packaging_cost) AS post_night_cm_var
        FROM fact_orders
        WHERE is_post_launch = TRUE AND daypart = 'Night'
        GROUP BY customer_id
    ),
    post_day AS (
        SELECT
            customer_id,
            COUNT(*) AS post_day_orders,
            SUM(gmv) AS post_day_gmv,
            SUM(contribution_margin) AS post_day_cm
        FROM fact_orders
        WHERE is_post_launch = TRUE AND daypart = 'Day'
        GROUP BY customer_id
    )
    SELECT
        e.customer_id,
        e.experiment_group,
        c.city,
        c.signup_date,
        DATEDIFF('day', c.signup_date, DATE '2026-09-28') AS tenure_days,
        COALESCE(pr.pre_orders, 0) AS pre_orders,
        COALESCE(pr.pre_gmv, 0.0) AS pre_gmv,
        COALESCE(pr.pre_cm, 0.0) AS pre_cm,
        COALESCE(pn.post_night_orders, 0) AS post_night_orders,
        (COALESCE(pn.post_night_orders, 0) > 0)::INT AS night_converted,
        COALESCE(pn.post_night_gmv, 0.0) AS post_night_gmv,
        COALESCE(pn.post_night_fee, 0.0) AS post_night_fee,
        COALESCE(pn.post_night_disc, 0.0) AS post_night_disc,
        COALESCE(pn.post_night_cm, 0.0) AS post_night_cm,
        COALESCE(pn.post_night_cm_var, 0.0) AS post_night_cm_var,
        COALESCE(pd.post_day_orders, 0) AS post_day_orders,
        (COALESCE(pd.post_day_orders, 0) > 0)::INT AS day_converted,
        COALESCE(pd.post_day_gmv, 0.0) AS post_day_gmv,
        COALESCE(pd.post_day_cm, 0.0) AS post_day_cm,
        COALESCE(pn.post_night_orders, 0) + COALESCE(pd.post_day_orders, 0) AS post_total_orders,
        COALESCE(pn.post_night_gmv, 0.0) + COALESCE(pd.post_day_gmv, 0.0) AS post_total_gmv,
        COALESCE(pn.post_night_cm, 0.0) + COALESCE(pd.post_day_cm, 0.0) AS post_total_cm
    FROM experiment_assignment e
    JOIN customers c USING (customer_id)
    LEFT JOIN pre pr USING (customer_id)
    LEFT JOIN post_night pn USING (customer_id)
    LEFT JOIN post_day pd USING (customer_id);
""").fetchdf()

fd = user_exp[user_exp["experiment_group"] == "free_delivery"]
ct = user_exp[user_exp["experiment_group"] == "control"]

# 1. Sample Ratio Mismatch (SRM) check (50/50 split)
n_fd, n_ct = len(fd), len(ct)
srm_chi2, srm_p = stats.chisquare([n_fd, n_ct], [len(user_exp) / 2, len(user_exp) / 2])

# 2. Pre-period balance checks (Randomisation check)
balance_rows = []
for col, label in [
    ("tenure_days", "Account Tenure (days)"),
    ("pre_orders", "Pre-Launch Orders / User"),
    ("pre_gmv", "Pre-Launch GMV / User (INR)"),
    ("pre_cm", "Pre-Launch CM / User (INR)")
]:
    m_fd, m_ct = fd[col].mean(), ct[col].mean()
    t_stat, p_val = stats.ttest_ind(fd[col], ct[col], equal_var=False)
    diff = m_fd - m_ct
    balance_rows.append({
        "metric": label, "free_delivery": round(m_fd, 4), "control": round(m_ct, 4),
        "diff": round(diff, 4), "pct_diff": round(100 * diff / m_ct, 2) if m_ct != 0 else 0,
        "p_value": round(p_val, 4), "balanced": bool(p_val > 0.05)
    })

# City distribution chi-square balance check
ct_city = pd.crosstab(user_exp["experiment_group"], user_exp["city"])
city_chi2, city_p, _, _ = stats.chi2_contingency(ct_city)

# 3. Core Experiment Metrics (Order-level AOV & CM + User-level conversion, freq, CM/user)
def welch_summary(a, b, label):
    ma, mb = float(np.mean(a)), float(np.mean(b))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    na, nb = len(a), len(b)
    diff = ma - mb
    se = np.sqrt(va / na + vb / nb)
    if se == 0:
        return {
            "metric": label,
            "free_delivery": round(ma, 4),
            "control": round(mb, 4),
            "abs_lift": round(diff, 4),
            "pct_lift": round(100 * diff / mb, 2) if mb != 0 else None,
            "ci_low": round(diff, 4),
            "ci_high": round(diff, 4),
            "t_stat": float("inf") if diff > 0 else (float("-inf") if diff < 0 else 0.0),
            "p_value": 0.0 if diff != 0 else 1.0,
            "significant_95": bool(diff != 0)
        }
    # Welch-Satterthwaite df
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tcrit = stats.t.ppf(0.975, df)
    tstat, pval = stats.ttest_ind(a, b, equal_var=False)
    return {
        "metric": label,
        "free_delivery": round(ma, 4),
        "control": round(mb, 4),
        "abs_lift": round(diff, 4),
        "pct_lift": round(100 * diff / mb, 2) if mb != 0 else None,
        "ci_low": round(diff - tcrit * se, 4),
        "ci_high": round(diff + tcrit * se, 4),
        "t_stat": round(float(tstat), 3),
        "p_value": float(pval),
        "significant_95": bool(pval < 0.05)
    }

# Proportion z-test for conversion rate
conv_fd, conv_ct = int(fd["night_converted"].sum()), int(ct["night_converted"].sum())
p_fd, p_ct = conv_fd / n_fd, conv_ct / n_ct
z_conv, pval_conv = proportions_ztest([conv_fd, conv_ct], [n_fd, n_ct])
se_conv = np.sqrt(p_fd * (1 - p_fd) / n_fd + p_ct * (1 - p_ct) / n_ct)

exp_metrics = [
    {
        "metric": "Night Conversion Rate (% users with >=1 night order)",
        "free_delivery": round(p_fd * 100, 3),
        "control": round(p_ct * 100, 3),
        "abs_lift": round((p_fd - p_ct) * 100, 3),
        "pct_lift": round(100 * (p_fd / p_ct - 1), 2),
        "ci_low": round(((p_fd - p_ct) - 1.96 * se_conv) * 100, 3),
        "ci_high": round(((p_fd - p_ct) + 1.96 * se_conv) * 100, 3),
        "t_stat": round(float(z_conv), 3),
        "p_value": float(pval_conv),
        "significant_95": bool(pval_conv < 0.05)
    },
    welch_summary(fd["post_night_orders"], ct["post_night_orders"], "Night Orders per Assigned User (All Users)"),
    welch_summary(fd.loc[fd["night_converted"] == 1, "post_night_orders"],
                  ct.loc[ct["night_converted"] == 1, "post_night_orders"],
                  "Night Frequency (Orders per Night Buyer)"),
    welch_summary(fd["post_night_gmv"], ct["post_night_gmv"], "Night GMV per Assigned User (INR)"),
    welch_summary(fd["post_night_cm"], ct["post_night_cm"], "Night Contribution Margin per Assigned User (INR)"),
    welch_summary(fd["post_night_cm_var"], ct["post_night_cm_var"], "Night Variable CM (excl. fixed store cost) / User (INR)"),
    welch_summary(fd["post_day_orders"], ct["post_day_orders"], "Day Orders per Assigned User (Halo / Cannibalization)"),
    welch_summary(fd["post_day_gmv"], ct["post_day_gmv"], "Day GMV per Assigned User (INR)"),
    welch_summary(fd["post_total_orders"], ct["post_total_orders"], "Total Orders per Assigned User (Night + Day)"),
    welch_summary(fd["post_total_cm"], ct["post_total_cm"], "Total CM per Assigned User (Night + Day, INR)"),
]

# Order-level AOV and CM (caveat: post-treatment conditioning / selection!)
night_orders_df = con.execute("""
    SELECT experiment_group, gmv, discount, delivery_fee, contribution_margin, (net_revenue - rider_cost - packaging_cost) AS cm_var, is_on_time::INT AS is_on_time
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
""").fetchdf()
no_fd = night_orders_df[night_orders_df["experiment_group"] == "free_delivery"]
no_ct = night_orders_df[night_orders_df["experiment_group"] == "control"]

exp_order_metrics = [
    welch_summary(no_fd["gmv"], no_ct["gmv"], "Night Order AOV (GMV, INR)*"),
    welch_summary(no_fd["delivery_fee"], no_ct["delivery_fee"], "Night Order Delivery Fee (INR)*"),
    welch_summary(no_fd["contribution_margin"], no_ct["contribution_margin"], "Night Order CM (INR, incl. store cost)*"),
    welch_summary(no_fd["cm_var"], no_ct["cm_var"], "Night Order Variable CM (INR, excl. store cost)*"),
    welch_summary(no_fd["is_on_time"], no_ct["is_on_time"], "Night Order On-Time Rate*"),
]

# Night buyer repeat rate by group
rep_fd = (fd.loc[fd["night_converted"] == 1, "post_night_orders"] >= 2).mean()
rep_ct = (ct.loc[ct["night_converted"] == 1, "post_night_orders"] >= 2).mean()
rep_fd_n = int((fd.loc[fd["night_converted"] == 1, "post_night_orders"] >= 2).sum())
rep_ct_n = int((ct.loc[ct["night_converted"] == 1, "post_night_orders"] >= 2).sum())
nb_fd, nb_ct = int(fd["night_converted"].sum()), int(ct["night_converted"].sum())
z_rep, p_rep = proportions_ztest([rep_fd_n, rep_ct_n], [nb_fd, nb_ct])

# 4. Novelty Effect Check (Week-by-Week since launch)
weekly_exp = con.execute("""
    WITH weekly_orders AS (
        SELECT
            post_launch_week,
            experiment_group,
            COUNT(*) AS night_orders,
            COUNT(DISTINCT customer_id) AS night_buyers,
            SUM(gmv) AS night_gmv,
            AVG(gmv) AS night_aov,
            AVG(delivery_fee) AS avg_fee,
            AVG(contribution_margin) AS cm_per_order,
            SUM(contribution_margin) AS total_cm
        FROM fact_orders
        WHERE is_post_launch = TRUE AND daypart = 'Night'
        GROUP BY 1, 2
    ),
    grp_users AS (
        SELECT experiment_group, COUNT(*) AS assigned_users
        FROM experiment_assignment
        GROUP BY 1
    )
    SELECT
        w.post_launch_week,
        w.experiment_group,
        g.assigned_users,
        w.night_orders,
        w.night_buyers,
        ROUND(1.0 * w.night_orders / g.assigned_users, 5) AS orders_per_user,
        ROUND(100.0 * w.night_buyers / g.assigned_users, 3) AS conv_pct,
        ROUND(w.night_aov, 2) AS aov,
        ROUND(w.avg_fee, 2) AS avg_fee,
        ROUND(w.cm_per_order, 2) AS cm_per_order,
        ROUND(w.total_cm, 2) AS total_cm
    FROM weekly_orders w
    JOIN grp_users g USING (experiment_group)
    ORDER BY w.post_launch_week, w.experiment_group DESC;
""").fetchdf()

# Compute weekly lift % & p-values using user-week matrix
user_week_orders = con.execute("""
    SELECT
        post_launch_week,
        customer_id,
        experiment_group,
        COUNT(*) AS orders
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
    GROUP BY 1, 2, 3
""").fetchdf()

novelty_lift = []
for wk in sorted(weekly_exp["post_launch_week"].unique()):
    sub_fd = weekly_exp[(weekly_exp["post_launch_week"] == wk) & (weekly_exp["experiment_group"] == "free_delivery")].iloc[0]
    sub_ct = weekly_exp[(weekly_exp["post_launch_week"] == wk) & (weekly_exp["experiment_group"] == "control")].iloc[0]
    # Reconstruct user-level counts for Welch test
    uw = user_week_orders[user_week_orders["post_launch_week"] == wk]
    arr_fd = np.zeros(n_fd)
    fd_vals = uw[uw["experiment_group"] == "free_delivery"]["orders"].values
    arr_fd[:len(fd_vals)] = fd_vals
    arr_ct = np.zeros(n_ct)
    ct_vals = uw[uw["experiment_group"] == "control"]["orders"].values
    arr_ct[:len(ct_vals)] = ct_vals
    res = welch_summary(arr_fd, arr_ct, f"Week {wk}")
    novelty_lift.append({
        "week": int(wk),
        "week_label": f"Launch Wk {int(wk)}",
        "fd_orders_per_user": float(sub_fd["orders_per_user"]),
        "ct_orders_per_user": float(sub_ct["orders_per_user"]),
        "lift_pct": round(100 * (sub_fd["orders_per_user"] / sub_ct["orders_per_user"] - 1), 2),
        "abs_lift": round(res["abs_lift"], 5),
        "ci_low_pct": round(100 * res["ci_low"] / sub_ct["orders_per_user"], 2),
        "ci_high_pct": round(100 * res["ci_high"] / sub_ct["orders_per_user"], 2),
        "p_value": round(res["p_value"], 6),
        "fd_conv_pct": float(sub_fd["conv_pct"]),
        "ct_conv_pct": float(sub_ct["conv_pct"]),
        "fd_cm_per_order": float(sub_fd["cm_per_order"]),
        "ct_cm_per_order": float(sub_ct["cm_per_order"]),
    })
novelty_df = pd.DataFrame(novelty_lift)
novelty_df.to_csv(os.path.join(OUT_DIR, "experiment_novelty_weekly.csv"), index=False)
weekly_exp.to_csv(os.path.join(OUT_DIR, "experiment_weekly_raw.csv"), index=False)

# Experiment by city
exp_by_city = con.execute("""
    WITH gu AS (
        SELECT c.city, e.experiment_group, COUNT(*) AS users
        FROM experiment_assignment e
        JOIN customers c USING (customer_id)
        GROUP BY 1, 2
    ),
    no AS (
        SELECT city, experiment_group, COUNT(*) AS night_orders, COUNT(DISTINCT customer_id) AS buyers,
               AVG(gmv) AS aov, AVG(contribution_margin) AS cm_per_order
        FROM fact_orders
        WHERE is_post_launch = TRUE AND daypart = 'Night'
        GROUP BY 1, 2
    )
    SELECT
        gu.city, gu.experiment_group, gu.users, no.night_orders, no.buyers,
        ROUND(1.0 * no.night_orders / gu.users, 4) AS orders_per_user,
        ROUND(100.0 * no.buyers / gu.users, 2) AS conv_pct,
        ROUND(no.aov, 2) AS aov,
        ROUND(no.cm_per_order, 2) AS cm_per_order
    FROM gu JOIN no USING (city, experiment_group)
    ORDER BY gu.city, gu.experiment_group DESC;
""").fetchdf()
exp_by_city.to_csv(os.path.join(OUT_DIR, "experiment_by_city.csv"), index=False)

# Pre-launch vs post-launch night user fee anomaly check!
fee_check = con.execute("""
    SELECT
        experiment_group,
        delivery_fee,
        COUNT(*) AS orders
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
    GROUP BY 1, 2
    ORDER BY 1, 2;
""").fetchdf()
print("\nDelivery fee check in experiment (Night post-launch):")
print(fee_check.to_string(index=False))

exp_summary = {
    "sample_sizes": {"free_delivery": n_fd, "control": n_ct, "total": len(user_exp)},
    "srm_check": {"chi2": round(float(srm_chi2), 4), "p_value": round(float(srm_p), 4), "passed": bool(srm_p > 0.05)},
    "city_balance": {"chi2": round(float(city_chi2), 4), "p_value": round(float(city_p), 4), "passed": bool(city_p > 0.05)},
    "pre_period_balance": balance_rows,
    "user_level_metrics": exp_metrics,
    "order_level_metrics": exp_order_metrics,
    "night_repeat_by_group": {
        "free_delivery_pct": round(rep_fd * 100, 2),
        "control_pct": round(rep_ct * 100, 2),
        "diff_pp": round((rep_fd - rep_ct) * 100, 2),
        "z_stat": round(float(z_rep), 3),
        "p_value": float(p_rep)
    },
    "fee_compliance": fee_check.to_dict(orient="records")
}
with open(os.path.join(OUT_DIR, "experiment_summary.json"), "w") as f:
    json.dump(exp_summary, f, indent=2, default=str)

# ============================================================
# BONUS 1: DO NIGHT USERS ORDER MORE DURING THE DAY? (HALO EFFECT)
# ============================================================
print("6. Running Bonus 1: Halo / Cross-Period Day Order Analysis...")
# Difference-in-Differences (DiD) controlling for pre-launch baseline activity!
user_exp["is_night_user"] = (user_exp["post_night_orders"] > 0).astype(int)
user_exp["pre_day_orders"] = user_exp["pre_orders"]  # All pre-launch orders are day orders!
user_exp["day_orders_delta"] = user_exp["post_day_orders"] - user_exp["pre_day_orders"]
user_exp["day_gmv_delta"] = user_exp["post_day_gmv"] - user_exp["pre_gmv"]

nu = user_exp[user_exp["is_night_user"] == 1]
non_nu = user_exp[user_exp["is_night_user"] == 0]

halo_naive = welch_summary(nu["post_day_orders"], non_nu["post_day_orders"], "Post-Launch Day Orders (Naive)")
halo_pre = welch_summary(nu["pre_day_orders"], non_nu["pre_day_orders"], "Pre-Launch Day Orders (Selection Bias Check)")
halo_did = welch_summary(nu["day_orders_delta"], non_nu["day_orders_delta"], "DiD: Change in Day Orders (Post - Pre)")
halo_gmv_did = welch_summary(nu["day_gmv_delta"], non_nu["day_gmv_delta"], "DiD: Change in Day GMV (Post - Pre, INR)")

# Causal check using randomized free_delivery treatment on DAY orders (zero selection bias!)
fd_h = user_exp[user_exp["experiment_group"] == "free_delivery"]
ct_h = user_exp[user_exp["experiment_group"] == "control"]
halo_causal_day = welch_summary(fd_h["post_day_orders"], ct_h["post_day_orders"], "Causal ITT: Day Orders (Free Del vs Control)")
halo_causal_did = welch_summary(fd_h["day_orders_delta"], ct_h["day_orders_delta"], "Causal ITT DiD: Day Order Change (Free Del vs Control)")

halo_summary = {
    "night_users_count": int(len(nu)),
    "non_night_users_count": int(len(non_nu)),
    "naive_comparison": halo_naive,
    "pre_period_baseline": halo_pre,
    "did_day_orders": halo_did,
    "did_day_gmv": halo_gmv_did,
    "causal_itt_day_orders": halo_causal_day,
    "causal_itt_did_day_orders": halo_causal_did,
    "pre_post_day_summary": [
        {"group": "Night Users", "pre_day_orders": round(nu["pre_day_orders"].mean(), 3), "post_day_orders": round(nu["post_day_orders"].mean(), 3), "delta": round(nu["day_orders_delta"].mean(), 3), "pre_day_gmv": round(nu["pre_gmv"].mean(), 2), "post_day_gmv": round(nu["post_day_gmv"].mean(), 2)},
        {"group": "Non-Night Users", "pre_day_orders": round(non_nu["pre_day_orders"].mean(), 3), "post_day_orders": round(non_nu["post_day_orders"].mean(), 3), "delta": round(non_nu["day_orders_delta"].mean(), 3), "pre_day_gmv": round(non_nu["pre_gmv"].mean(), 2), "post_day_gmv": round(non_nu["post_day_gmv"].mean(), 2)},
    ]
}
# Day orders by frequency bucket
user_exp["night_bucket"] = pd.cut(user_exp["post_night_orders"], bins=[-1, 0, 1, 2, 100], labels=["0 night orders", "1 night order", "2 night orders", "3+ night orders"])
halo_buckets = user_exp.groupby("night_bucket", observed=False).agg(
    users=("customer_id", "count"),
    pre_day_orders=("pre_day_orders", "mean"),
    post_day_orders=("post_day_orders", "mean"),
    day_order_delta=("day_orders_delta", "mean"),
    pre_day_gmv=("pre_gmv", "mean"),
    post_day_gmv=("post_day_gmv", "mean"),
).reset_index()
halo_buckets.to_csv(os.path.join(OUT_DIR, "halo_buckets.csv"), index=False)

with open(os.path.join(OUT_DIR, "halo_summary.json"), "w") as f:
    json.dump(halo_summary, f, indent=2, default=str)

# ============================================================
# BONUS 2: 4-WEEK NIGHT DEMAND FORECAST (28 DAYS)
# ============================================================
print("7. Running Bonus 2: 4-Week Night Demand Forecast...")
daily_night = con.execute("""
    SELECT
        order_date,
        COUNT(*) AS night_orders,
        SUM(gmv) AS night_gmv,
        SUM(contribution_margin) AS night_cm
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
    GROUP BY order_date
    ORDER BY order_date;
""").fetchdf()
daily_night["order_date"] = pd.to_datetime(daily_night["order_date"])
daily_night = daily_night.set_index("order_date").asfreq("D")

y = daily_night["night_orders"].astype(float)
# Backtest on last 14 days (weeks 7-8)
train_bt = y.iloc[:-14]
test_bt = y.iloc[-14:]

model_bt = ExponentialSmoothing(train_bt, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
pred_bt = model_bt.forecast(14)
mape_bt = float(np.mean(np.abs((test_bt - pred_bt) / test_bt)) * 100)
rmse_bt = float(np.sqrt(np.mean((test_bt - pred_bt) ** 2)))
mae_bt = float(np.mean(np.abs(test_bt - pred_bt)))

# Naive seasonal baseline (same day last week) for comparison
pred_snaive = np.tile(train_bt.iloc[-7:].values, 2)
mape_snaive = float(np.mean(np.abs((test_bt.values - pred_snaive) / test_bt.values)) * 100)

# Fit final model on all 56 days and forecast next 28 days (4 weeks: Nov 23 – Dec 20, 2026)
model_full = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
fc_28 = model_full.forecast(28)
resid_std = float(np.std(model_full.resid, ddof=2))
# Horizon-adjusted uncertainty band (80% & 95%)
h = np.arange(1, 29)
se_h = resid_std * np.sqrt(1 + 0.04 * (h - 1))

fc_df = pd.DataFrame({
    "date": fc_28.index.strftime("%Y-%m-%d"),
    "forecast_orders": np.round(fc_28.values, 1),
    "lower_80": np.round(np.maximum(0, fc_28.values - 1.2816 * se_h), 1),
    "upper_80": np.round(fc_28.values + 1.2816 * se_h, 1),
    "lower_95": np.round(np.maximum(0, fc_28.values - 1.96 * se_h), 1),
    "upper_95": np.round(fc_28.values + 1.96 * se_h, 1),
    "week_ahead": np.repeat([1, 2, 3, 4], 7),
    "dow": fc_28.index.day_name()
})
fc_df.to_csv(os.path.join(OUT_DIR, "forecast_4w_daily.csv"), index=False)

# Weekly aggregation of historical + forecast
hist_weekly = daily_night.reset_index()
hist_weekly["week_label"] = "Wk " + ((np.arange(len(hist_weekly)) // 7) + 1).astype(str)
hist_wk_agg = hist_weekly.groupby("week_label", sort=False).agg(
    orders=("night_orders", "sum"),
    start_date=("order_date", "min"),
    end_date=("order_date", "max")
).reset_index()
hist_wk_agg["start_date"] = hist_wk_agg["start_date"].dt.strftime("%Y-%m-%d")
hist_wk_agg["end_date"] = hist_wk_agg["end_date"].dt.strftime("%Y-%m-%d")
hist_wk_agg["type"] = "Actual"
hist_wk_agg["lower_95"] = hist_wk_agg["orders"]
hist_wk_agg["upper_95"] = hist_wk_agg["orders"]

fc_wk_agg = fc_df.groupby("week_ahead").agg(
    orders=("forecast_orders", "sum"),
    lower_95=("lower_95", "sum"),
    upper_95=("upper_95", "sum"),
    start_date=("date", "min"),
    end_date=("date", "max")
).reset_index()
fc_wk_agg["week_label"] = "Fcst Wk +" + fc_wk_agg["week_ahead"].astype(str)
fc_wk_agg["type"] = "Forecast"
fc_wk_agg = fc_wk_agg[["week_label", "orders", "start_date", "end_date", "type", "lower_95", "upper_95"]]
pd.concat([hist_wk_agg, fc_wk_agg], ignore_index=True).to_csv(os.path.join(OUT_DIR, "forecast_weekly.csv"), index=False)

# City-level 4-week forecast (top-down proportional using last 14 days share)
recent_city_share = con.execute("""
    SELECT city, COUNT(*) AS orders
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night' AND order_date >= DATE '2026-11-09'
    GROUP BY city
""").fetchdf()
recent_city_share["share"] = recent_city_share["orders"] / recent_city_share["orders"].sum()
total_4w_fc = float(fc_df["forecast_orders"].sum())
recent_city_share["forecast_4w_orders"] = (recent_city_share["share"] * total_4w_fc).round(0).astype(int)
recent_city_share["forecast_avg_per_store_night"] = (recent_city_share["forecast_4w_orders"] / (4 * 28)).round(1)
recent_city_share.to_csv(os.path.join(OUT_DIR, "forecast_city_4w.csv"), index=False)

daily_night_export = daily_night.reset_index()
daily_night_export["date"] = daily_night_export["order_date"].dt.strftime("%Y-%m-%d")
daily_night_export[["date", "night_orders", "night_gmv", "night_cm"]].to_csv(os.path.join(OUT_DIR, "daily_night_history.csv"), index=False)

forecast_meta = {
    "model": "Holt-Winters Additive Exponential Smoothing (trend=add, seasonal=add, period=7)",
    "train_days": 56,
    "backtest_window": "Last 14 days (2026-11-09 to 2026-11-22)",
    "backtest_mape_pct": round(mape_bt, 2),
    "backtest_mae_orders": round(mae_bt, 1),
    "backtest_rmse_orders": round(rmse_bt, 1),
    "seasonal_naive_mape_pct": round(mape_snaive, 2),
    "total_4w_forecast_orders": int(round(total_4w_fc)),
    "total_4w_ci95_low": int(round(fc_df["lower_95"].sum())),
    "total_4w_ci95_high": int(round(fc_df["upper_95"].sum())),
    "avg_daily_last_week": round(float(y.iloc[-7:].mean()), 1),
    "avg_daily_forecast_w4": round(float(fc_df[fc_df["week_ahead"] == 4]["forecast_orders"].mean()), 1),
    "trend_slope_per_day": round(float(model_full.params["beta"]), 4) if "beta" in model_full.params else None,
}
with open(os.path.join(OUT_DIR, "forecast_summary.json"), "w") as f:
    json.dump(forecast_meta, f, indent=2, default=str)

# ============================================================
# EXPORT COMPACT AGGREGATED PARQUET FOR STREAMLIT DASHBOARD
# ============================================================
print("8. Exporting compact dashboard cube (instant loading on Streamlit Cloud)...")
dash_cube = con.execute("""
    SELECT
        order_date,
        CASE WHEN is_post_launch THEN 'Post-Launch (Wks 9-16)' ELSE 'Pre-Launch (Wks 1-8)' END AS period,
        is_post_launch,
        week_num,
        post_launch_week,
        city,
        store_id,
        daypart,
        hour_band,
        hour_ist,
        experiment_group,
        promo_code,
        COUNT(*) AS orders,
        COUNT(DISTINCT customer_id) AS unique_customers,
        SUM(gmv) AS gross_gmv,
        SUM(refund_amount) AS refund_gmv,
        SUM(net_gmv) AS net_gmv,
        SUM(discount) AS discount,
        SUM(delivery_fee) AS delivery_fee,
        SUM(net_revenue) AS net_revenue,
        SUM(rider_cost) AS rider_cost,
        SUM(packaging_cost) AS packaging_cost,
        SUM(night_store_cost_alloc) AS night_store_cost,
        SUM(contribution_margin) AS contribution_margin,
        SUM(contribution_margin_net_refunds) AS contribution_margin_net_refunds,
        SUM(CASE WHEN is_on_time THEN 1 ELSE 0 END) AS on_time_orders,
        SUM(CASE WHEN is_refunded THEN 1 ELSE 0 END) AS refunded_orders,
        SUM(delivered_minutes) AS sum_delivered_min,
        SUM(promised_minutes) AS sum_promised_min
    FROM fact_orders
    GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12
""").fetchdf()
dash_cube["order_date"] = pd.to_datetime(dash_cube["order_date"]).dt.strftime("%Y-%m-%d")
dash_cube.to_parquet(os.path.join(OUT_DIR, "dashboard_cube.parquet"), index=False)

# Customer-level repeat table for dynamic repeat rate under filters!
cust_repeat_cube = con.execute("""
    SELECT
        city,
        daypart,
        experiment_group,
        is_post_launch,
        customer_id,
        COUNT(*) AS orders
    FROM fact_orders
    WHERE is_post_launch = TRUE
    GROUP BY 1,2,3,4,5
""").fetchdf()
cust_repeat_cube.to_parquet(os.path.join(OUT_DIR, "customer_repeat_cube.parquet"), index=False)

# Weekly repeat rate for trends
weekly_overall = con.execute("""
    SELECT
        week_num,
        daypart,
        MIN(order_date) AS week_start,
        COUNT(*) AS orders,
        SUM(gmv) AS gross_gmv,
        SUM(net_gmv) AS net_gmv,
        AVG(gmv) AS aov,
        AVG(contribution_margin) AS cm_per_order,
        SUM(contribution_margin) AS total_cm,
        100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END) AS on_time_pct,
        100.0 * SUM(refund_amount) / SUM(gmv) AS refund_rate_pct
    FROM fact_orders
    GROUP BY 1, 2
    ORDER BY 1, 2
""").fetchdf()
weekly_overall.to_csv(os.path.join(OUT_DIR, "weekly_overall.csv"), index=False)

con.close()
print("\nALL DONE! Pipeline outputs saved to:", OUT_DIR)
print("Dashboard cube rows:", len(dash_cube))
