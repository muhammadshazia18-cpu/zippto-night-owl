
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
    2300.0 AS store_night_cost_inr,
    CASE
        WHEN COALESCE(dnc.orders_in_store_night, 0) > 0
            THEN 2300.0 / dnc.orders_in_store_night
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
    7.0 AS packaging_cost,
    CASE
        WHEN o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
         AND EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3
         AND s.night_enabled = TRUE
            THEN COALESCE(sns.allocated_cost_per_order, 0.0)
        ELSE 0.0
    END AS night_store_cost_alloc,
    (0.22 * (o.gmv - o.discount) + o.delivery_fee) AS net_revenue,
    (0.22 * (o.gmv - o.discount) + o.delivery_fee)
        - cr.rider_cost_per_order
        - 7.0
        - CASE
            WHEN o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
             AND EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3
             AND s.night_enabled = TRUE
                THEN COALESCE(sns.allocated_cost_per_order, 0.0)
            ELSE 0.0
          END AS contribution_margin,
    (0.22 * (o.gmv - COALESCE(r.refund_amount, 0.0) - o.discount) + o.delivery_fee)
        - cr.rider_cost_per_order
        - 7.0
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
