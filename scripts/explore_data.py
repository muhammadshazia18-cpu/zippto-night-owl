import os
import json
import pandas as pd
import numpy as np

RAW_DIR = r"C:\Users\Muhammad Shazia\.gemini\antigravity\scratch\zippto-night-owl\data\raw"

print("=" * 70)
print("1. LOADING RAW TABLES")
print("=" * 70)
orders = pd.read_csv(os.path.join(RAW_DIR, "orders.csv"), dtype={"order_id": str, "promo_code": str})
customers = pd.read_csv(os.path.join(RAW_DIR, "customers.csv"))
stores = pd.read_csv(os.path.join(RAW_DIR, "stores.csv"))
riders = pd.read_csv(os.path.join(RAW_DIR, "riders.csv"))
exp = pd.read_csv(os.path.join(RAW_DIR, "experiment_assignment.csv"))
cost_rider = pd.read_csv(os.path.join(RAW_DIR, "cost_rider_by_hour.csv"))
with open(os.path.join(RAW_DIR, "cost_sheet.json")) as f:
    cost_sheet = json.load(f)

print(f"orders raw shape: {orders.shape}")
print(f"customers shape: {customers.shape}")
print(f"stores shape: {stores.shape}")
print(f"riders shape: {riders.shape}")
print(f"experiment_assignment shape: {exp.shape}")
print(f"cost_rider_by_hour shape: {cost_rider.shape}")
print(f"cost_sheet: {cost_sheet}")

print("\n" + "=" * 70)
print("2. RAW ORDERS OVERVIEW & NULLS")
print("=" * 70)
print(orders.dtypes)
print("\nNull counts:")
print(orders.isna().sum())

print("\n" + "=" * 70)
print("3. STATUS, IS_TEST, SOURCE_SYSTEM, CITY")
print("=" * 70)
print("\nstatus value counts:")
print(orders["status"].value_counts(dropna=False))

print("\nis_test value counts:")
print(orders["is_test"].value_counts(dropna=False))

print("\nis_test x status crosstab:")
print(pd.crosstab(orders["is_test"], orders["status"], margins=True))

print("\nsource_system value counts:")
print(orders["source_system"].value_counts(dropna=False))

print("\nsource_system x has_Z_in_created_at:")
has_z = orders["created_at"].astype(str).str.endswith("Z")
has_t = orders["created_at"].astype(str).str.contains("T")
print(pd.crosstab(orders["source_system"], [has_z, has_t], margins=True, rownames=["source_system"], colnames=["ends_Z", "has_T"]))

print("\ncity raw value counts (repr):")
for city_val, cnt in orders["city"].value_counts(dropna=False).items():
    print(f"  {repr(city_val)}: {cnt}")

print("\npromo_code value counts:")
print(orders["promo_code"].value_counts(dropna=False))

print("\n" + "=" * 70)
print("4. DUPLICATES ANALYSIS")
print("=" * 70)
print(f"Total raw rows: {len(orders)}")
print(f"Exact full-row duplicates (keep='first'): {orders.duplicated(keep='first').sum()}")
print(f"Duplicate order_id rows (keep='first'): {orders.duplicated(subset=['order_id'], keep='first').sum()}")
print(f"Unique order_id count: {orders['order_id'].nunique()}")

# Compare exact row dupes vs order_id dupes
dup_id_mask = orders.duplicated(subset=["order_id"], keep=False)
dup_exact_mask = orders.duplicated(keep=False)
diff_dupes = orders[dup_id_mask & ~dup_exact_mask]
print(f"Rows with duplicate order_id but NOT exact full-row duplicate: {len(diff_dupes)}")
if len(diff_dupes) > 0:
    print(diff_dupes.sort_values("order_id").head(20).to_string())

# Check dupes by status and is_test
dup_first = orders[orders.duplicated(subset=["order_id"], keep="first")]
print("\nDuplicate order_id rows (removed) by status:")
print(dup_first["status"].value_counts(dropna=False))
print("\nDuplicate order_id rows (removed) by is_test:")
print(dup_first["is_test"].value_counts(dropna=False))
print("\nDuplicate order_id rows (removed) by source_system:")
print(dup_first["source_system"].value_counts(dropna=False))

# Check if exact dupes have same row count if we drop test/refunded first vs before
print("\nTest order duplicates:")
print(orders[orders["is_test"] == True].duplicated(subset=["order_id"], keep="first").sum())
print("Refund row duplicates:")
print(orders[orders["status"] == "REFUNDED"].duplicated(subset=["order_id"], keep="first").sum())
print("Delivered non-test duplicates:")
print(orders[(orders["status"] == "DELIVERED") & (orders["is_test"] == False)].duplicated(subset=["order_id"], keep="first").sum())

print("\n" + "=" * 70)
print("5. TEST ORDERS & REFUND ROWS CHECK")
print("=" * 70)
print("\nSample test orders:")
print(orders[orders["is_test"] == True].head(10).to_string())
print("\nTest order_id patterns:")
print("Starts with TEST:", orders[orders["is_test"] == True]["order_id"].str.startswith("TEST").sum())
print("Any order_id containing TEST where is_test==False:", orders[(orders["is_test"] == False) & (orders["order_id"].str.contains("TEST", case=False, na=False))].shape[0])
print("Any customer_id starting with TEST/C_TEST:", orders[orders["customer_id"].astype(str).str.contains("TEST|999999|000000", case=False, na=False)]["customer_id"].value_counts().head(10))

# Check negative GMV or zero GMV or weird values
print("\nGMV summary by status:")
print(orders.groupby("status")["gmv"].describe())
print("\nNegative GMV rows NOT REFUNDED:", orders[(orders["gmv"] < 0) & (orders["status"] != "REFUNDED")].shape[0])
print("Positive GMV rows that ARE REFUNDED:", orders[(orders["gmv"] > 0) & (orders["status"] == "REFUNDED")].shape[0])
print("Zero GMV rows:", (orders["gmv"] == 0).sum())

# Check discount, delivery_fee, promised_minutes, delivered_minutes
print("\nDiscount summary by status:")
print(orders.groupby("status")["discount"].describe())
print("\nDelivery fee value counts by status:")
print(pd.crosstab(orders["status"], orders["delivery_fee"], margins=True))
print("\nPromised minutes value counts by status:")
print(pd.crosstab(orders["status"], orders["promised_minutes"], margins=True))
print("\nDelivered minutes summary by status:")
print(orders.groupby("status")["delivered_minutes"].describe())
print("Negative/zero delivered_minutes:", (orders["delivered_minutes"] <= 0).sum())
print("Outlier delivered_minutes > 120:", (orders["delivered_minutes"] > 120).sum())

print("\n" + "=" * 70)
print("6. REFUND LINKING CHECK")
print("=" * 70)
dedup = orders.drop_duplicates(subset=["order_id"], keep="first").copy()
refs = dedup[dedup["status"] == "REFUNDED"].copy()
refs["base_order_id"] = refs["order_id"].str.replace(r"-R$", "", regex=True)
print(f"Total unique refund rows: {len(refs)}")
print(f"Refund order_ids ending with '-R': {refs['order_id'].str.endswith('-R').sum()}")
print(f"Unique base_order_ids among refunds: {refs['base_order_id'].nunique()}")
base_orders = dedup[dedup["status"] != "REFUNDED"]
merged_ref = refs.merge(base_orders[["order_id", "status", "is_test", "gmv", "city", "created_at"]], left_on="base_order_id", right_on="order_id", how="left", suffixes=("_ref", "_orig"))
print("Refund linked original status:")
print(merged_ref["status_orig"].value_counts(dropna=False))
print("Refund linked original is_test:")
print(merged_ref["is_test_orig"].value_counts(dropna=False))
print("Refund where abs(ref_gmv) == orig_gmv:", (np.isclose(merged_ref["gmv_ref"].abs(), merged_ref["gmv_orig"], atol=0.02)).sum())
print("Refund where abs(ref_gmv) < orig_gmv:", (merged_ref["gmv_ref"].abs() < merged_ref["gmv_orig"] - 0.02).sum())
print("Refund where abs(ref_gmv) > orig_gmv:", (merged_ref["gmv_ref"].abs() > merged_ref["gmv_orig"] + 0.02).sum())
print("Refund where orig is_test != ref is_test:", (merged_ref["is_test_orig"] != merged_ref["is_test_ref"]).sum())
print("Refund where ref timestamp != orig timestamp:", (merged_ref["created_at_ref"] != merged_ref["created_at_orig"]).sum())
print("\nSample refund vs original:")
print(merged_ref[["order_id_ref", "base_order_id", "gmv_ref", "gmv_orig", "created_at_ref", "created_at_orig", "status_orig", "is_test_ref", "is_test_orig"]].head(10).to_string())

print("\n" + "=" * 70)
print("7. REFERENTIAL INTEGRITY & DIMENSION TABLES")
print("=" * 70)
print("Orders customer_id not in customers:", (~dedup["customer_id"].isin(customers["customer_id"])).sum())
print("Orders customer_id not in experiment_assignment:", (~dedup["customer_id"].isin(exp["customer_id"])).sum())
print("Orders store_id not in stores:", (~dedup["store_id"].isin(stores["store_id"])).sum())
print("Orders rider_id not in riders:", (~dedup["rider_id"].isin(riders["rider_id"])).sum())
print("Customers duplicate IDs:", customers.duplicated(subset=["customer_id"]).sum())
print("Experiment duplicate customer_ids:", exp.duplicated(subset=["customer_id"]).sum())
print("Experiment group value counts:")
print(exp["experiment_group"].value_counts(dropna=False))
print("Experiment assigned_at value counts:")
print(exp["assigned_at"].value_counts(dropna=False))
print("Customers city value counts:")
print(customers["city"].value_counts(dropna=False))
print("Customers signup_date min/max:", customers["signup_date"].min(), customers["signup_date"].max())
print("Stores night_enabled counts:")
print(pd.crosstab(stores["city"], stores["night_enabled"], margins=True))
print("Riders city counts:")
print(riders["city"].value_counts(dropna=False))

print("\n" + "=" * 70)
print("8. TIMESTAMPS & TIMEZONE CONVERSION CHECK")
print("=" * 70)
# Parse UTC and IST carefully
is_utc = dedup["source_system"] == "legacy_pos"
print("Among dedup rows, is_utc:", is_utc.sum())
print("Among raw rows, source_system=='legacy_pos':", (orders["source_system"] == "legacy_pos").sum())
print("Among raw rows, created_at contains 'Z':", orders["created_at"].astype(str).str.endswith("Z").sum())
print("Among raw rows, check mismatch between source_system=='legacy_pos' and endsWith('Z'):",
      ((orders["source_system"] == "legacy_pos") != orders["created_at"].astype(str).str.endswith("Z")).sum())

ts_raw = dedup["created_at"].astype(str)
ts_utc = pd.to_datetime(ts_raw[is_utc], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
ts_ist = pd.to_datetime(ts_raw[~is_utc], format="ISO8601")
dedup["created_at_ist"] = pd.NaT
dedup.loc[is_utc, "created_at_ist"] = ts_utc
dedup.loc[~is_utc, "created_at_ist"] = ts_ist

print("IST timestamp min:", dedup["created_at_ist"].min())
print("IST timestamp max:", dedup["created_at_ist"].max())
print("Any null created_at_ist:", dedup["created_at_ist"].isna().sum())

# Check UTC vs IST shift impact on night classification
dedup_deliv = dedup[(dedup["status"] == "DELIVERED") & (dedup["is_test"] == False)].copy()
dedup_deliv["hour_ist"] = dedup_deliv["created_at_ist"].dt.hour
dedup_deliv["hour_naive_raw"] = pd.to_datetime(dedup_deliv["created_at"].str.replace("Z", "", regex=False), format="ISO8601").dt.hour
dedup_deliv["is_night_ist"] = dedup_deliv["hour_ist"].isin([0, 1, 2, 3])
dedup_deliv["is_night_naive"] = dedup_deliv["hour_naive_raw"].isin([0, 1, 2, 3])
print("\nDelivered non-test rows where night classification FLIPS between naive raw vs true IST:")
print(pd.crosstab(dedup_deliv["is_night_naive"], dedup_deliv["is_night_ist"], margins=True))
print("\nSince launch (2026-09-28 00:00 IST) night flips:")
sl = dedup_deliv[dedup_deliv["created_at_ist"] >= "2026-09-28"]
print(pd.crosstab(sl["is_night_naive"], sl["is_night_ist"], margins=True))

print("\nCheck night orders BEFORE launch (2026-09-28):")
pre = dedup_deliv[dedup_deliv["created_at_ist"] < "2026-09-28"]
print(pre["hour_ist"].value_counts().sort_index())

print("\nCheck night orders SINCE launch (2026-09-28) by hour:")
print(sl["hour_ist"].value_counts().sort_index())

print("\nCheck night orders by store night_enabled:")
sl_s = sl.merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
print(pd.crosstab(sl_s["is_night_ist"], sl_s["night_enabled"], margins=True))

print("\nCheck total days since launch:")
print("Min date since launch:", sl["created_at_ist"].dt.date.min())
print("Max date since launch:", sl["created_at_ist"].dt.date.max())
print("Unique dates since launch:", sl["created_at_ist"].dt.date.nunique())
print("Unique dates with night orders:", sl[sl["is_night_ist"]]["created_at_ist"].dt.date.nunique())
print("Total night-enabled stores:", stores["night_enabled"].sum())
print("Total unique (store, date) pairs with night orders:", sl[sl["is_night_ist"]].groupby(["store_id", sl[sl["is_night_ist"]]["created_at_ist"].dt.date]).ngroups)

print("\nCheck city mismatch between order city (cleaned) and store city / customer city:")
dedup_deliv["city_clean"] = dedup_deliv["city"].str.strip().str.title()
# handle any non-standard spellings
print("Cleaned city values:")
print(dedup_deliv["city_clean"].value_counts(dropna=False))
dd_s = dedup_deliv.merge(stores[["store_id", "city"]], on="store_id", suffixes=("", "_store"))
print("Order city != store city:", (dd_s["city_clean"] != dd_s["city_store"]).sum())
dd_c = dedup_deliv.merge(customers[["customer_id", "city"]], on="customer_id", suffixes=("", "_cust"))
print("Order city != customer city:", (dd_c["city_clean"] != dd_c["city_cust"]).sum())
dd_r = dedup_deliv.merge(riders[["rider_id", "city"]], on="rider_id", suffixes=("", "_rider"))
print("Order city != rider city:", (dd_r["city_clean"] != dd_r["city_rider"]).sum())

print("\nCheck store-night zero-order cases:")
night_stores = stores[stores["night_enabled"]]["store_id"].tolist()
all_dates = pd.date_range("2026-09-28", sl["created_at_ist"].dt.date.max(), freq="D").date
print(f"Expected store-nights: {len(night_stores)} stores x {len(all_dates)} nights = {len(night_stores) * len(all_dates)}")
actual_sn = sl[sl["is_night_ist"]].groupby(["store_id", sl[sl["is_night_ist"]]["created_at_ist"].dt.date]).size()
print(f"Store-nights WITH orders: {len(actual_sn)}")
print(f"Store-nights with ZERO orders: {len(night_stores)*len(all_dates) - len(actual_sn)}")
print("Done!")
