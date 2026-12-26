-- Unit Economics by City & Hour Band (Post-Launch)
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
