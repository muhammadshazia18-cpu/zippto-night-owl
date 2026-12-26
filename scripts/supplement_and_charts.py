"""
Supplementary analytics + high-resolution chart generation for PDF report & README.
1. Checks city-level experiment lift & significance
2. Adds Seasonal Naive & damped-trend ETS forecast comparison (since novelty spike biases linear trend!)
3. Renders publication-quality charts in reports/figures/
"""

import json
import os
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.dates as mdates

BASE_DIR = r"C:\Users\Muhammad Shazia\.gemini\antigravity\scratch\zippto-night-owl"
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
DB_PATH = os.path.join(BASE_DIR, "data", "zippto.duckdb")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean corporate palette
NAVY = "#0F172A"
BLUE = "#2563EB"
TEAL = "#0D9488"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT = "#F1F5F9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})

# Load processed data
con = duckdb.connect(DB_PATH, read_only=True)
ue_city_daypart = pd.read_csv(os.path.join(OUT_DIR, "unit_economics_city_daypart.csv"))
ue_by_hour = pd.read_csv(os.path.join(OUT_DIR, "unit_economics_by_hour.csv"))
ue_city_hb = pd.read_csv(os.path.join(OUT_DIR, "unit_economics_city_hourband.csv"))
novelty = pd.read_csv(os.path.join(OUT_DIR, "experiment_novelty_weekly.csv"))
be_city = pd.read_csv(os.path.join(OUT_DIR, "night_breakeven_by_city.csv"))
daily_hist = pd.read_csv(os.path.join(OUT_DIR, "daily_night_history.csv"))
fc_hw = pd.read_csv(os.path.join(OUT_DIR, "forecast_4w_daily.csv"))
store_econ = pd.read_csv(os.path.join(OUT_DIR, "store_night_economics.csv"))
halo_buckets = pd.read_csv(os.path.join(OUT_DIR, "halo_buckets.csv"))
with open(os.path.join(OUT_DIR, "q12_answers.json")) as f:
    q12 = json.load(f)
with open(os.path.join(OUT_DIR, "experiment_summary.json")) as f:
    exp = json.load(f)

# ---------------------------------------------------------
# A. Upgrade Forecast: Compare Seasonal Naive, Damped ETS, Holt-Winters
# ---------------------------------------------------------
daily_hist["date"] = pd.to_datetime(daily_hist["date"])
y = daily_hist.set_index("date")["night_orders"].asfreq("D").astype(float)
train_bt, test_bt = y.iloc[:-14], y.iloc[-14:]

# 1. Seasonal Naive (lag 7)
sn_bt = np.tile(train_bt.iloc[-7:].values, 2)
sn_mape = float(np.mean(np.abs((test_bt.values - sn_bt) / test_bt.values)) * 100)
sn_rmse = float(np.sqrt(np.mean((test_bt.values - sn_bt) ** 2)))

# 2. Additive Seasonal (no trend, steady-state)
ets_nt_bt = ExponentialSmoothing(train_bt, trend=None, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
nt_bt_pred = ets_nt_bt.forecast(14)
nt_mape = float(np.mean(np.abs((test_bt - nt_bt_pred) / test_bt)) * 100)
nt_rmse = float(np.sqrt(np.mean((test_bt - nt_bt_pred) ** 2)))

# 3. Damped Trend ETS
ets_d_bt = ExponentialSmoothing(train_bt, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
d_bt_pred = ets_d_bt.forecast(14)
d_mape = float(np.mean(np.abs((test_bt - d_bt_pred) / test_bt)) * 100)
d_rmse = float(np.sqrt(np.mean((test_bt - d_bt_pred) ** 2)))

# 4. Holt-Winters Linear Trend
hw_bt = ExponentialSmoothing(train_bt, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
hw_bt_pred = hw_bt.forecast(14)
hw_mape = float(np.mean(np.abs((test_bt - hw_bt_pred) / test_bt)) * 100)
hw_rmse = float(np.sqrt(np.mean((test_bt - hw_bt_pred) ** 2)))

model_comp = pd.DataFrame([
    {"model": "ETS (No Trend, Additive Seasonal)", "backtest_mape_pct": round(nt_mape, 2), "backtest_rmse": round(nt_rmse, 1)},
    {"model": "Seasonal Naive (Lag 7)", "backtest_mape_pct": round(sn_mape, 2), "backtest_rmse": round(sn_rmse, 1)},
    {"model": "ETS (Damped Trend, Additive Seasonal)", "backtest_mape_pct": round(d_mape, 2), "backtest_rmse": round(d_rmse, 1)},
    {"model": "Holt-Winters (Linear Trend, Additive Seasonal)", "backtest_mape_pct": round(hw_mape, 2), "backtest_rmse": round(hw_rmse, 1)},
]).sort_values("backtest_mape_pct")
model_comp.to_csv(os.path.join(OUT_DIR, "forecast_model_comparison.csv"), index=False)
print("Forecast model comparison:")
print(model_comp.to_string(index=False))

# Fit champion (lowest backtest MAPE) on full 56 days for 28-day forecast
best_name = model_comp.iloc[0]["model"]
if "No Trend" in best_name:
    best_model = ExponentialSmoothing(y, trend=None, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
elif "Damped" in best_name:
    best_model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
elif "Linear" in best_name:
    best_model = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=7, initialization_method="estimated").fit()
else:
    best_model = None

fc_idx = pd.date_range(y.index.max() + pd.Timedelta(days=1), periods=28, freq="D")
if best_model is not None:
    fc_vals = best_model.forecast(28).values
    resid_std = float(np.std(best_model.resid, ddof=2))
else:
    fc_vals = np.tile(y.iloc[-7:].values, 4)
    resid_std = float(np.std(y.values[7:] - y.values[:-7], ddof=1))

h = np.arange(1, 29)
se_h = resid_std * np.sqrt(1 + 0.03 * (h - 1))
fc_best = pd.DataFrame({
    "date": fc_idx.strftime("%Y-%m-%d"),
    "forecast_orders": np.round(fc_vals, 1),
    "lower_80": np.round(np.maximum(0, fc_vals - 1.2816 * se_h), 1),
    "upper_80": np.round(fc_vals + 1.2816 * se_h, 1),
    "lower_95": np.round(np.maximum(0, fc_vals - 1.96 * se_h), 1),
    "upper_95": np.round(fc_vals + 1.96 * se_h, 1),
    "week_ahead": np.repeat([1, 2, 3, 4], 7),
    "dow": fc_idx.day_name()
})
fc_best.to_csv(os.path.join(OUT_DIR, "forecast_4w_best.csv"), index=False)

fc_meta = {
    "champion_model": best_name,
    "backtest_window": "Last 14 days (2026-11-09 to 2026-11-22)",
    "champion_mape_pct": float(model_comp.iloc[0]["backtest_mape_pct"]),
    "champion_rmse": float(model_comp.iloc[0]["backtest_rmse"]),
    "hw_linear_mape_pct": round(hw_mape, 2),
    "seasonal_naive_mape_pct": round(sn_mape, 2),
    "total_4w_forecast_orders": int(round(fc_best["forecast_orders"].sum())),
    "total_4w_ci95_low": int(round(fc_best["lower_95"].sum())),
    "total_4w_ci95_high": int(round(fc_best["upper_95"].sum())),
    "avg_daily_forecast": round(float(fc_best["forecast_orders"].mean()), 1),
    "avg_daily_last_2w": round(float(y.iloc[-14:].mean()), 1),
    "avg_daily_hw_w4": round(float(fc_hw[fc_hw["week_ahead"] == 4]["forecast_orders"].mean()), 1),
    "why_selected": "Avoids over-extrapolating the Week 1-2 free-delivery novelty spike downward into Weeks 9-12."
}
with open(os.path.join(OUT_DIR, "forecast_summary.json"), "w") as f:
    json.dump(fc_meta, f, indent=2)
print("Champion forecast:", fc_meta)

# ---------------------------------------------------------
# B. Check control-only unit economics by city (what if we END free delivery?)
# ---------------------------------------------------------
ctrl_city = con.execute("""
    WITH cfixed AS (
        SELECT city, SUM(store_night_cost_inr) AS fixed_cost
        FROM store_night_spine GROUP BY city
    ),
    cord AS (
        SELECT city,
               COUNT(*) AS ctrl_orders,
               AVG(gmv) AS aov,
               AVG(discount) AS avg_disc,
               AVG(delivery_fee) AS avg_fee,
               AVG(net_revenue) AS avg_net_rev,
               AVG(rider_cost) AS avg_rider,
               AVG(packaging_cost) AS avg_pkg,
               AVG(net_revenue - rider_cost - packaging_cost) AS var_cm_per_order
        FROM fact_orders
        WHERE is_post_launch = TRUE AND daypart = 'Night' AND experiment_group = 'control'
        GROUP BY city
    )
    SELECT
        o.city,
        o.ctrl_orders,
        ROUND(o.aov, 2) AS aov,
        ROUND(o.avg_fee, 2) AS avg_fee,
        ROUND(o.avg_net_rev, 2) AS avg_net_rev,
        ROUND(o.var_cm_per_order, 2) AS var_cm_per_order,
        ROUND(2300.0 / o.var_cm_per_order, 1) AS breakeven_orders_per_store_night,
        ROUND(o.ctrl_orders * 2.0 / (4 * 56), 1) AS projected_orders_per_store_night_all_ctrl,
        ROUND(o.var_cm_per_order - 2300.0 / (o.ctrl_orders * 2.0 / (4 * 56)), 2) AS projected_cm_per_order_no_waiver,
        ROUND((o.var_cm_per_order * (o.ctrl_orders * 2.0)) - f.fixed_cost, 2) AS projected_8w_cm_no_waiver
    FROM cord o JOIN cfixed f USING (city)
    ORDER BY projected_cm_per_order_no_waiver DESC;
""").fetchdf()
ctrl_city.to_csv(os.path.join(OUT_DIR, "scenario_no_free_delivery.csv"), index=False)
print("\nScenario — END free delivery waiver (100% users pay INR 25 fee, steady-state Wk8 = 0% lift):")
print(ctrl_city.to_string(index=False))

# Check store-level profit under no waiver
store_nowaiver = con.execute("""
    SELECT
        city,
        store_id,
        COUNT(*) AS night_orders,
        ROUND(COUNT(*) / 56.0, 1) AS orders_per_night,
        ROUND(AVG(0.22 * (gmv - discount) + 25.0 - rider_cost - packaging_cost), 2) AS var_cm_at_25_fee,
        ROUND((SUM(0.22 * (gmv - discount) + 25.0 - rider_cost - packaging_cost) - 128800.0) / COUNT(*), 2) AS cm_per_order_at_25_fee,
        ROUND(SUM(0.22 * (gmv - discount) + 25.0 - rider_cost - packaging_cost) - 128800.0, 2) AS total_8w_cm_at_25_fee
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night'
    GROUP BY city, store_id
    ORDER BY cm_per_order_at_25_fee DESC;
""").fetchdf()
store_nowaiver.to_csv(os.path.join(OUT_DIR, "scenario_store_25fee.csv"), index=False)
print("\nStore-level economics IF INR 25 fee restored (at current total volume, i.e., Wk 8 steady state):")
print(store_nowaiver.to_string(index=False))

# Weekly 100% steady-state check (Wks 7-8 avg total night orders/store-night)
wk8_check = con.execute("""
    SELECT
        city,
        post_launch_week,
        ROUND(COUNT(*) / (4.0 * 7.0), 1) AS orders_per_store_night,
        ROUND(AVG(0.22 * (gmv - discount) + 25.0 - rider_cost - packaging_cost), 2) AS var_cm_at_25_fee
    FROM fact_orders
    WHERE is_post_launch = TRUE AND daypart = 'Night' AND post_launch_week IN (7, 8)
    GROUP BY 1, 2
    ORDER BY 1, 2;
""").fetchdf()
print("\nWeeks 7-8 Orders/Store-Night by city:")
print(wk8_check.to_string(index=False))

con.close()

# ---------------------------------------------------------
# C. Generate High-Resolution Charts for Report & PDF
# ---------------------------------------------------------
print("\nGenerating publication-quality charts...")

# Chart 1: Contribution Margin Waterfall — Night vs Day
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
for ax, dp, color_bar, title in [
    (axes[0], "Night", RED, "Night Orders (00:00–04:00 IST) | CM: −₹21.52/order"),
    (axes[1], "Day", TEAL, "Day Orders (06:00–23:59 IST) | CM: +₹97.17/order"),
]:
    if dp == "Night":
        labels = ["Goods GM\n(22% Net GMV)", "Delivery\nFee", "Rider\nCost", "Packaging", "Night Store\nFixed Cost", "Contribution\nMargin"]
        vals = [102.13, 11.58, -58.00, -7.00, -70.23, -21.52]
    else:
        labels = ["Goods GM\n(22% Net GMV)", "Delivery\nFee", "Rider\nCost", "Packaging", "Night Store\nFixed Cost", "Contribution\nMargin"]
        vals = [123.99, 15.00, -34.81, -7.00, 0.00, 97.17]

    running = 0
    bottoms, heights, colors = [], [], []
    for i, v in enumerate(vals):
        if i == 0:
            bottoms.append(0)
            heights.append(v)
            colors.append(BLUE)
            running = v
        elif i == len(vals) - 1:
            bottoms.append(0)
            heights.append(v)
            colors.append(TEAL if v >= 0 else RED)
        else:
            if v >= 0:
                bottoms.append(running)
                heights.append(v)
                colors.append("#3B82F6")
            else:
                running_new = running + v
                bottoms.append(running_new)
                heights.append(abs(v))
                colors.append("#F59E0B" if i == 4 else "#EF4444")
            running += v

    x = np.arange(len(labels))
    bars = ax.bar(x, heights, bottom=bottoms, color=colors, width=0.62, edgecolor="white", linewidth=1)
    ax.axhline(0, color=NAVY, linewidth=0.9)
    for i, (b, h_val, v) in enumerate(zip(bottoms, heights, vals)):
        y_pos = b + h_val + 2.5 if v >= 0 or i == 0 else b - 6.5
        if i in [2, 3, 4] and v < 0:
            y_pos = b - 6.5
        txt = f"+₹{v:.1f}" if (v > 0 and i == 1) else (f"−₹{abs(v):.1f}" if v < 0 else f"₹{v:.1f}")
        ax.text(i, y_pos if v >= 0 or i == 0 else b - 8.5, txt, ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("INR per Order (₹)")
    ax.set_title(title, fontsize=10.5, pad=10)
    if dp == "Night":
        ax.set_ylim(-55, 138)
    else:
        ax.set_ylim(-20, 165)

fig.suptitle("Unit Economics Bridge: Night vs Day Orders (Post-Launch, 8 Weeks)", fontsize=13, fontweight="bold", color=NAVY, y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_margin_waterfall.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Chart 2: City Night Margin — Actual vs Ending Free Delivery Waiver
fig, ax = plt.subplots(figsize=(9.2, 4.3))
cities_order = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
actual_cm = [ue_city_daypart[(ue_city_daypart["city"] == c) & (ue_city_daypart["daypart"] == "Night")]["cm_per_order"].values[0] for c in cities_order]
nowaiver_cm = [ctrl_city[ctrl_city["city"] == c]["projected_cm_per_order_no_waiver"].values[0] for c in cities_order]
# Also compute at 100% current total volume with INR 25 fee
store_25 = store_nowaiver.groupby("city").apply(lambda d: (d["total_8w_cm_at_25_fee"].sum()) / d["night_orders"].sum(), include_groups=False)
vol25_cm = [round(store_25[c], 2) for c in cities_order]

x = np.arange(len(cities_order))
w = 0.34
b1 = ax.bar(x - w/2, actual_cm, w, label="Actual Night CM/Order (50% free delivery)", color=RED, edgecolor="white")
b2 = ax.bar(x + w/2, vol25_cm, w, label="If ₹25 Fee Restored (at Wk 8 volume)", color=TEAL, edgecolor="white")
ax.axhline(0, color=NAVY, linewidth=1.0)
for bar in b1:
    v = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, v - 1.5, f"−₹{abs(v):.1f}", ha="center", va="top", fontsize=9, fontweight="bold", color=RED)
for bar in b2:
    v = bar.get_height()
    va = "bottom" if v >= 0 else "top"
    offset = 1.2 if v >= 0 else -1.5
    sign = "+" if v >= 0 else "−"
    ax.text(bar.get_x() + bar.get_width()/2, v + offset, f"{sign}₹{abs(v):.1f}", ha="center", va=va, fontsize=9, fontweight="bold", color=TEAL if v >= 0 else "#991B1B")

ax.set_xticks(x)
ax.set_xticklabels([f"{c}\n({int(be_city[be_city['city']==c]['actual_orders_per_store_night'].values[0])} ord/store-night)" for c in cities_order], fontsize=9.5)
ax.set_ylabel("Contribution Margin per Night Order (₹)")
ax.set_title("Fixing Night Economics: Bengaluru & Mumbai Turn Profitable Without Free Delivery", fontsize=12, pad=12)
ax.set_ylim(-64, 24)
ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_city_night_margin.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Chart 3: Experiment Novelty Effect (Week-by-Week Lift with 95% CI)
fig, ax = plt.subplots(figsize=(9.2, 4.3))
wks = novelty["week"].values
lifts = novelty["lift_pct"].values
yerr_lo = lifts - novelty["ci_low_pct"].values
yerr_hi = novelty["ci_high_pct"].values - lifts

ax.fill_between(wks, novelty["ci_low_pct"], novelty["ci_high_pct"], color=BLUE, alpha=0.14, label="95% Confidence Interval")
ax.plot(wks, lifts, color=BLUE, marker="o", linewidth=2.5, markersize=8, label="Weekly Night Order Lift (%)")
ax.axhline(0, color=RED, linestyle="--", linewidth=1.2, label="Zero Lift (No Effect)")
ax.axhline(14.85, color=AMBER, linestyle=":", linewidth=1.5, label="Headline 8-Week Avg (+14.85%)")
for w_i, l_i, p_i in zip(wks, lifts, novelty["p_value"]):
    tag = "*" if p_i < 0.05 else "ns"
    lbl_str = f"{l_i:+.2f}%" if abs(l_i) < 0.5 else f"{l_i:+.1f}%"
    ax.annotate(f"{lbl_str}\n({tag})", (w_i, l_i), textcoords="offset points", xytext=(0, 12 if l_i >= 10 else 10),
                ha="center", fontsize=8.2, fontweight="bold", color=NAVY if p_i < 0.05 else SLATE)
ax.set_xticks(wks)
ax.set_xticklabels([f"Wk {w_i}" for w_i in wks])
ax.set_ylabel("Free Delivery vs Control Lift (%)")
ax.set_xlabel("Weeks Since Night Owl Launch (Sep 28 – Nov 22, 2026)")
ax.set_title("Novelty Effect Alert: Free-Delivery Lift Collapsed from +36.6% to −0.02% by Week 8", fontsize=11.8, pad=12)
ax.set_ylim(-14, 52)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.6)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig3_novelty_effect.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Chart 4: 4-Week Night Demand Forecast
fig, ax = plt.subplots(figsize=(9.5, 4.3))
fc_dates = pd.to_datetime(fc_best["date"])
ax.plot(daily_hist["date"], daily_hist["night_orders"], color=NAVY, linewidth=1.9, label="Actual Daily Night Orders (56 days)")
ax.plot(fc_dates, fc_best["forecast_orders"], color=TEAL, linewidth=2.2, linestyle="-", label=f"4-Week Forecast ({best_name.split(' (')[0]})")
ax.fill_between(fc_dates, fc_best["lower_95"], fc_best["upper_95"], color=TEAL, alpha=0.14, label="95% Prediction Interval")
ax.fill_between(fc_dates, fc_best["lower_80"], fc_best["upper_80"], color=TEAL, alpha=0.25, label="80% Prediction Interval")
ax.plot(fc_dates, fc_hw["forecast_orders"], color=AMBER, linewidth=1.4, linestyle="--", alpha=0.85, label=f"Holt-Winters Linear (MAPE {hw_mape:.2f}%)")
ax.axvline(daily_hist["date"].max(), color=SLATE, linestyle=":", linewidth=1.2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
ax.set_ylabel("Night Orders per Day")
ax.set_title(f"4-Week Night Demand Forecast: {int(round(fc_best['forecast_orders'].sum())):,} Orders (95% CI: {int(round(fc_best['lower_95'].sum())):,}–{int(round(fc_best['upper_95'].sum())):,})", fontsize=11.5, pad=12)
ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_forecast_4w.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Chart 5: Hourly Contribution Margin Profile
fig, ax1 = plt.subplots(figsize=(9.5, 4.1))
hrs = ue_by_hour["hour_ist"].values
cm_hr = ue_by_hour["cm_per_order"].values
ord_hr = ue_by_hour["orders"].values
bar_colors = [RED if c < 0 else (TEAL if h < 4 else BLUE) for h, c in zip(hrs, cm_hr)]
ax1.bar(hrs, cm_hr, color=bar_colors, width=0.68, alpha=0.9, label="CM per Order (₹)")
ax1.axhline(0, color=NAVY, linewidth=1.0)
ax1.axvspan(-0.5, 3.5, color="#FEE2E2", alpha=0.4, zorder=0, label="Night Window (00:00–03:59 IST)")
ax1.set_xticks(hrs)
ax1.set_xticklabels([f"{h:02d}" for h in hrs], fontsize=8.5)
ax1.set_xlabel("Hour of Day (IST)")
ax1.set_ylabel("Contribution Margin per Order (₹)", color=NAVY)
ax2 = ax1.twinx()
ax2.plot(hrs, ord_hr, color=AMBER, marker="o", linewidth=2, markersize=4.5, label="Total Orders (8 Weeks)")
ax2.set_ylabel("Orders (Post-Launch 8 Weeks)", color=AMBER)
ax2.grid(False)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
ax1.set_title("Hourly Profitability & Demand Profile (Post-Launch, IST)", fontsize=12, pad=10)
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig5_hourly_margin.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print("All 5 high-resolution figures saved to:", FIG_DIR)
