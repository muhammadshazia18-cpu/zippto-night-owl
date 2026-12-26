# 🎯 AI Walkthrough Prep Guide (50% of Your Round 2 Score!)

> **Remember:** Round 2 is scored **50% project + 50% 20-minute AI walkthrough**!
> The screenshot explicitly tells you:
> **"Walkthrough will ask about: a cleaning decision, how you computed margin, and whether the experiment result could be wrong."**
>
> Read this sheet twice before your AI interview so you sound like a sharp, confident Senior Data Analyst who owns EVERY line of code!

---

## 1. Your Submission Form — Ready to Paste!

### "What you built, in 3 lines" (under 600 chars — AI interview starts from this!):
```text
Built an end-to-end DuckDB + Python pipeline, 1-page CFO memo, and live Streamlit dashboard (with DuckDB-backed "Ask the Data" chat) analyzing 340,249 raw Zippto rows into 316,981 clean delivered orders.
Resolved cross-system app/legacy_pos duplicates (3,702), UTC→IST shifts (12,164 night/day flips), city spellings (13→4), +6h refund timestamp lags, and fixed night store costs via a full store-night spine.
Discovered free delivery is a novelty spike (+36.6% Wk 1 → −0.02% Wk 8) with no daytime halo; recommended ending the ₹25 waiver and consolidating HYD/GUR stores (4→2) for a +₹6.7–9.1L 8-week swing.
```
*(Character count: ~590 chars — right under the 600-char limit!)*

---

## 2. Q&A Cheat Sheet for the 20-Minute AI Walkthrough

### Q: "Walk me through a cleaning decision you made and why it mattered."
**Answer concisely:**
- *"Two critical traps mattered most for the midnight window:"*
  1. **Cross-system duplicates (`3,702` removed, NOT `1,133`):** `df.drop_duplicates()` only catches `1,133` exact rows. I checked `order_id` uniqueness and found **`2,569` extra duplicates** where the *same* `order_id` appeared once in `app` (IST + messy city) and once in `legacy_pos` (UTC + clean city). After normalizing city and timezone, I verified **0 conflicting fields** across duplicate `order_id`s.
  2. **UTC → IST conversion (`102,224` raw `legacy_pos` rows):** Every `legacy_pos` timestamp ends in `Z` (UTC). Converting UTC→IST (+05:30) flipped **12,164 post-launch orders** between Day and Night (**8,835** night orders wrongly appeared as day, **3,329** day orders wrongly appeared as night!).
  3. **Bonus flex — Refund timestamp trap:** Negative refund rows (`-R` suffix) are stamped **+6 hours after** the original order! So I joined them back by `base_order_id` to attribute refunds to the original order's daypart instead of the refund's timestamp.

### Q: "How did you compute contribution margin per order?"
**Answer concisely:**
- *"Using `cost_sheet.json` and `cost_rider_by_hour.csv`:"*
  - `Net Revenue = 0.22 × (GMV − discount) + delivery_fee`
  - `Variable Costs = rider_cost_by_hour (₹58 at 00–03, ₹42 at 04–05/22–23, ₹34 day) + ₹7 packaging`
  - `Fixed Night Store Cost = ₹2,300 × (16 night-enabled stores × 56 post-launch nights = 896 store-nights = ₹20,60,800)`
- *"I used a **CROSS JOIN store-night spine** (`store_night_spine` in `sql/01_clean_tables.sql`) so even zero-order store-nights would be included. Every store-night had ≥1 order (0 empty nights), so allocating `₹2,300 / orders_in_store_night` sums exactly to `₹20,60,800`."*
- *"Result: Night variable CM is **+₹48.71/order** (`₹113.71 − ₹65.00`). After fixed store cost (`−₹70.23/order`), Night CM is **−₹21.52/order** (`−₹6.32L` total), vs Day **+₹97.17/order**."*
- *"Sensitivity check: if you also deduct 22% gross margin on refunded GMV, Night CM moves slightly to **−₹24.36/order** — exact same conclusion."*

### Q: "Could the A/B experiment result be wrong? What checks did you run?"
**Answer concisely:**
- *"YES — if you read only the 8-week headline (`+14.85%` lift, `p = 1.66e-10`), you reach the **exact wrong business decision!**"*
  1. **Novelty Effect (the killer finding):** Week-by-week lift collapsed monotonically: **Wk 1 `+36.6%` → Wk 2 `+27.2%` → Wk 3 `+12.0%` → Wk 7 `+7.5%` (p=0.062, ns) → Wk 8 `−0.02%` (p=0.994)!**
  2. **Conversion vs Frequency:** Overall conversion (`≥1` night order) was NOT statistically significant (`21.53%` vs `21.18%`, `+0.35 pp`, `p = 0.377`). The lift came from temporary extra frequency among existing night buyers.
  3. **Randomisation & Integrity Checks:** SRM passed (`21,098` vs `20,902`, `p = 0.339`), city balance passed (`p = 0.493`), pre-orders/GMV/CM balanced (`p > 0.48`), and delivery fee compliance was 100% (`₹0` vs `₹25`). *Honest caveat:* account tenure showed a small `−1.15%` (`−2.95` days, `p = 0.0088`) imbalance — flagged transparently, though unlikely to drive a `+37%` → `0%` decay pattern.
  4. **Unit economics destruction:** Waiving ₹25/order lost **`−₹19.17` CM per assigned user** (`p < 1e-170`) and **total CM/user (night + day) dropped `−₹14.16` (`−4.34%`)**.
  5. **Order-level caveat:** AOV (`p = 0.707`) and on-time (`p = 0.822`) condition on purchase (potential selection bias), so I rely primarily on **user-level ITT metrics**.

### Q: "Why did Night have better On-Time % (80.3%) than Day (66.6%)?"
**Answer:**
- *"Because the promised SLA is different! Night orders have a **15-minute SLA** (avg delivered `12.51` min), whereas Day orders have a **10-minute SLA** (avg delivered `9.12` min). So Day is actually 3.4 minutes faster in absolute time!"*

### Q: "What about your 4-week forecast and Halo check?"
**Answer:**
- **Halo check:** *"I ran three tests — naive comparison (`+0.002`, `p=0.960`), Diff-in-Differences controlling for pre-launch baseline (`−0.053`, `p=0.089`), and causal ITT on the randomized group (`+0.033`, `p=0.275`). None are significant — Growth's daytime halo story isn't supported."*
- **Forecast:** *"I backtested 4 models on the last 14 days. Linear Holt-Winters got `4.61%` MAPE — worse than Seasonal Naive (`3.91%`) — because it extrapolated the Week 1–2 novelty spike downward! **ETS with Damped Trend + Additive Weekly Seasonality** won with **`3.12%` MAPE** (RMSE `20.3` orders/day), projecting **`14,157` night orders** (95% CI: `12,684–15,630`)."*

### Q: "Where was AI wrong during your build?"
**Answer (be specific and honest — judges LOVE this!):**
1. Naive `drop_duplicates()` missed **2,569 cross-system `app`/`legacy_pos` duplicates**.
2. DuckDB `read_csv_auto` auto-cast `created_at` to `TIMESTAMPTZ`, breaking `REPLACE(..., 'Z', '')` — fixed by enforcing `VARCHAR` on ingest.
3. Welch t-test crashed with division-by-zero on `delivery_fee` because compliance was 100% (zero variance in both arms).
4. Initial Linear Holt-Winters forecast had worse MAPE (4.61%) than Seasonal Naive (3.91%) — caught via backtesting!
