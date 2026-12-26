-- ==================== Q1 ====================
-- Q1: Delivered orders after cleaning (all 16 weeks)
SELECT COUNT(*) AS delivered_orders_all_16w
FROM fact_orders;

-- ==================== Q2 ====================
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
ORDER BY net_gmv DESC;

-- ==================== Q3 ====================
-- Q3: Share of orders since launch that are night orders (%)
SELECT
    COUNT(*) AS total_orders_post_launch,
    SUM(CASE WHEN daypart = 'Night' THEN 1 ELSE 0 END) AS night_orders,
    ROUND(100.0 * SUM(CASE WHEN daypart = 'Night' THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_share_pct
FROM fact_orders
WHERE is_post_launch = TRUE;

-- ==================== Q4 ====================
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
ORDER BY daypart DESC;

-- ==================== Q5 ====================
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
ORDER BY daypart DESC;

-- ==================== Q6 ====================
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
ORDER BY a.daypart DESC;

-- ==================== Q7 ====================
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
ORDER BY cm_per_night_order ASC;

-- ==================== Q8 ====================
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
FROM cust_night;

-- ==================== Q9 ====================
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
ORDER BY daypart DESC;

-- ==================== Q10 ====================
-- Q10: Duplicate order rows removed (deduplicated on order_id)
SELECT
    (SELECT COUNT(*) FROM raw_orders) AS raw_rows,
    (SELECT COUNT(*) FROM orders_dedup) AS unique_order_ids,
    (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS duplicate_rows_removed;

-- ==================== Q11 ====================
-- Q11: Raw rows with timestamps stamped in UTC
SELECT
    COUNT(*) AS utc_raw_rows
FROM raw_orders
WHERE source_system = 'legacy_pos';

-- ==================== Q12 ====================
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
ORDER BY r.experiment_group DESC;

