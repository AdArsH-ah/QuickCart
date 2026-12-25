"""Stage 1: Seeded synthetic dataset generator for QuickCart-PySpark.

Generates realistic multi-channel e-commerce CSV datasets with:
- Batch 1 (>= 120,000 order-line records) in data/raw/
- Batch 2 (20,000 incremental order-line records + SCD2 customer changes) in data/raw_batch2/
- Sample CSVs (200 rows) in data/sample/
- Reference ground-truth manifest in data/reference/generation_manifest.json

Intentionally injects realistic data quality issues:
null values, exact & key duplicates, invalid quantities, negative prices,
invalid discounts, malformed dates, missing/orphan customer & product IDs,
unexpected categories, unmatched/duplicate payments, missing deliveries,
and skewed city/category distributions.
"""

from __future__ import annotations

import csv
import json
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.utils.logger import get_logger, load_config, resolve_path

logger = get_logger("quickcart.data_generator")

# Skewed weights to simulate real metropolitan & category concentration (drives T01 skew analysis)
CITIES = [
    "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune",
    "Chennai", "Kolkata", "Ahmedabad", "Jaipur", "Surat",
]
CITY_WEIGHTS = [0.34, 0.24, 0.13, 0.08, 0.06, 0.05, 0.04, 0.025, 0.02, 0.015]

CATEGORIES = [
    "Electronics", "Fashion", "Home & Kitchen", "Grocery",
    "Beauty", "Sports", "Books", "Toys",
]
CATEGORY_WEIGHTS = [0.32, 0.24, 0.14, 0.10, 0.07, 0.05, 0.05, 0.03]

CHANNELS = ["Web", "Mobile App", "Marketplace"]
CHANNEL_WEIGHTS = [0.42, 0.45, 0.13]

SEGMENTS = ["Consumer", "Corporate", "VIP", "SMB"]
SEGMENT_WEIGHTS = [0.62, 0.12, 0.10, 0.16]

PAYMENT_METHODS = ["Credit Card", "Debit Card", "UPI", "Net Banking", "Wallet", "COD"]
PAYMENT_METHOD_WEIGHTS = [0.24, 0.16, 0.34, 0.09, 0.09, 0.08]

PAYMENT_STATUSES = ["SUCCESS", "FAILED", "PENDING", "REFUNDED"]
PAYMENT_STATUS_WEIGHTS = [0.84, 0.06, 0.05, 0.05]

DELIVERY_STATUSES = ["DELIVERED", "IN_TRANSIT", "RETURNED", "CANCELLED", "DELAYED"]
DELIVERY_STATUS_WEIGHTS = [0.78, 0.08, 0.05, 0.03, 0.06]

COURIERS = ["QuickExpress", "SwiftShip", "BlueLine", "MetroCargo", "PrimeParcel"]

BRANDS_BY_CATEGORY = {
    "Electronics": ["VoltEdge", "NovaTech", "ApexAudio", "LumixCore", "PulseGear"],
    "Fashion": ["UrbanThread", "VelvetMode", "CrestWear", "ModaLine", "AeroStitch"],
    "Home & Kitchen": ["HearthPro", "CasaPure", "ChefNest", "EcoHome", "SteelCraft"],
    "Grocery": ["FreshFarm", "HarvestCo", "PureGrain", "GreenLeaf", "DailyRoot"],
    "Beauty": ["GlowAura", "PureMist", "LuxeDrop", "SilkTone", "BioBloom"],
    "Sports": ["TitanFit", "StrideMax", "PeakMotion", "AeroPlay", "FlexCore"],
    "Books": ["PageTurner", "InkHouse", "InsightPress", "OrbitBooks", "SagaPub"],
    "Toys": ["FunSpark", "WonderBlock", "PlayGrid", "BrightKid", "MiniCraft"],
}

PRICE_RANGES = {
    "Electronics": (899.0, 48000.0),
    "Fashion": (399.0, 6500.0),
    "Home & Kitchen": (299.0, 12000.0),
    "Grocery": (45.0, 1500.0),
    "Beauty": (199.0, 4200.0),
    "Sports": (350.0, 14000.0),
    "Books": (150.0, 1600.0),
    "Toys": (250.0, 4800.0),
}

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Neha", "Karthik", "Sneha",
    "Arjun", "Divya", "Siddharth", "Pooja", "Rahul", "Meera", "Aditya", "Kavya",
    "Nikhil", "Riya", "Varun", "Isha", "Manish", "Shreya", "Gaurav", "Nandini",
]
LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Nair", "Reddy", "Iyer", "Gupta", "Mehta",
    "Kulkarni", "Joshi", "Rao", "Das", "Singh", "Kapoor", "Bhat", "Desai",
]


def _rand_date(rng: random.Random, start: date, end: date) -> date:
    delta = (end - start).days
    return start + timedelta(days=rng.randint(0, delta))


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_customers(
    num_customers: int, rng: random.Random, start_date: date
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Generate customer master table with intentional DQ issues."""
    rows: List[Dict[str, Any]] = []
    issues = {"null_email": 0, "null_city": 0, "malformed_date": 0, "duplicate_keys": 0}

    for i in range(1, num_customers + 1):
        cid = f"CUST{i:06d}"
        fname = rng.choice(FIRST_NAMES)
        lname = rng.choice(LAST_NAMES)
        name = f"{fname} {lname}"
        email = f"{fname.lower()}.{lname.lower()}{i}@example.com"
        city = rng.choices(CITIES, weights=CITY_WEIGHTS, k=1)[0]
        segment = rng.choices(SEGMENTS, weights=SEGMENT_WEIGHTS, k=1)[0]
        reg_date = _rand_date(rng, start_date - timedelta(days=900), start_date - timedelta(days=1)).isoformat()

        r = rng.random()
        if r < 0.015:
            email = ""
            issues["null_email"] += 1
        elif r < 0.025:
            city = ""
            issues["null_city"] += 1
        elif r < 0.032:
            reg_date = "2024/13/40"
            issues["malformed_date"] += 1

        rows.append({
            "customer_id": cid,
            "customer_name": name,
            "email": email,
            "city": city,
            "customer_segment": segment,
            "registration_date": reg_date,
        })

    # Inject duplicate customer_id records (different email/segment to avoid blind dedup)
    dup_count = max(20, int(num_customers * 0.004))
    for j in range(dup_count):
        base = dict(rows[j * 7 % len(rows)])
        base["email"] = f"updated.{j}.{base['customer_id'].lower()}@example.com"
        base["customer_segment"] = rng.choice(SEGMENTS)
        rows.append(base)
        issues["duplicate_keys"] += 1

    return rows, issues


def generate_products(num_products: int, rng: random.Random) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Generate product catalog table with intentional DQ issues."""
    rows: List[Dict[str, Any]] = []
    issues = {"unexpected_category": 0, "negative_price": 0, "duplicate_keys": 0}

    for i in range(1, num_products + 1):
        pid = f"PROD{i:05d}"
        category = rng.choices(CATEGORIES, weights=CATEGORY_WEIGHTS, k=1)[0]
        brand = rng.choice(BRANDS_BY_CATEGORY[category])
        lo, hi = PRICE_RANGES[category]
        list_price = round(rng.uniform(lo, hi), 2)
        active = "Y" if rng.random() > 0.06 else "N"
        product_name = f"{brand} {category.split()[0]} Series-{i % 40 + 1}"

        if i <= 6:
            category = rng.choice(["MysteryItem", "UNKNOWN_CAT"])
            issues["unexpected_category"] += 1
        elif 6 < i <= 10:
            list_price = -abs(list_price)
            issues["negative_price"] += 1

        rows.append({
            "product_id": pid,
            "product_name": product_name,
            "category": category,
            "brand": brand,
            "list_price": list_price,
            "active_flag": active,
        })

    # Inject a few duplicate product records
    for j in range(5):
        dup = dict(rows[20 + j * 10])
        dup["list_price"] = round(float(dup["list_price"]) * 1.05, 2)
        rows.append(dup)
        issues["duplicate_keys"] += 1

    return rows, issues


def generate_order_batch(
    num_orders: int,
    start_order_num: int,
    start_date: date,
    end_date: date,
    customers: List[Dict[str, Any]],
    products: List[Dict[str, Any]],
    rng: random.Random,
    np_rng: np.random.Generator,
    payment_seq_start: int = 1,
    delivery_seq_start: int = 1,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
]:
    """Generate orders, payments, and deliveries for one batch with realistic DQ anomalies."""
    valid_customer_ids = [c["customer_id"] for c in customers]
    # Build product lookup preferring clean products for most orders
    clean_products = [p for p in products if p["category"] in CATEGORIES and float(p["list_price"]) > 0]
    product_price_map = {p["product_id"]: float(p["list_price"]) for p in clean_products}
    clean_product_ids = list(product_price_map.keys())

    # Skew customer sampling slightly to create VIP/repeat buyers
    cust_count = len(valid_customer_ids)
    cust_indices = np.clip((np_rng.pareto(1.8, size=num_orders) * 600).astype(int), 0, cust_count - 1)
    city_choices = np_rng.choice(CITIES, size=num_orders, p=CITY_WEIGHTS)
    channel_choices = np_rng.choice(CHANNELS, size=num_orders, p=CHANNEL_WEIGHTS)
    prod_indices = np_rng.choice(len(clean_product_ids), size=num_orders)

    total_days = (end_date - start_date).days + 1
    day_offsets = np_rng.integers(0, total_days, size=num_orders)

    orders: List[Dict[str, Any]] = []
    payments: List[Dict[str, Any]] = []
    deliveries: List[Dict[str, Any]] = []

    issues = {
        "order_null_price": 0,
        "order_negative_price": 0,
        "order_invalid_quantity": 0,
        "order_invalid_discount": 0,
        "order_malformed_date": 0,
        "order_missing_customer_id": 0,
        "order_orphan_customer_id": 0,
        "order_missing_product_id": 0,
        "order_orphan_product_id": 0,
        "order_null_city": 0,
        "order_exact_duplicates": 0,
        "order_key_duplicates": 0,
        "order_price_anomaly": 0,
        "payment_missing_for_order": 0,
        "payment_multi_per_order": 0,
        "payment_orphan_records": 0,
        "payment_invalid_amount": 0,
        "payment_malformed_date": 0,
        "payment_duplicates": 0,
        "delivery_missing_for_order": 0,
        "delivery_invalid_dates": 0,
        "delivery_multi_per_order": 0,
        "delivery_duplicates": 0,
    }

    clean_reference_orders = 0
    clean_reference_net_sales = 0.0

    pay_seq = payment_seq_start
    del_seq = delivery_seq_start

    for idx in range(num_orders):
        oid = f"ORD{start_order_num + idx:07d}"
        odate_obj = start_date + timedelta(days=int(day_offsets[idx]))
        odate = odate_obj.isoformat()
        cid = valid_customer_ids[int(cust_indices[idx])]
        pid = clean_product_ids[int(prod_indices[idx])]
        list_price = product_price_map[pid]
        qty = int(rng.choices([1, 2, 3, 4, 5, 6], weights=[0.46, 0.25, 0.13, 0.08, 0.05, 0.03], k=1)[0])
        unit_price = round(list_price * rng.uniform(0.92, 1.04), 2)
        gross = round(qty * unit_price, 2)
        discount_pct = rng.choices([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], weights=[0.35, 0.20, 0.20, 0.12, 0.08, 0.05], k=1)[0]
        discount = round(gross * discount_pct, 2)
        channel = str(channel_choices[idx])
        city = str(city_choices[idx])

        # Inject controlled data quality anomalies (~4.5% of orders)
        is_clean = True
        roll = rng.random()
        if roll < 0.004:
            unit_price = ""
            issues["order_null_price"] += 1
            is_clean = False
        elif roll < 0.008:
            unit_price = round(-abs(unit_price), 2)
            issues["order_negative_price"] += 1
            is_clean = False
        elif roll < 0.014:
            qty = rng.choice([0, -1, -3, 9999])
            issues["order_invalid_quantity"] += 1
            is_clean = False
        elif roll < 0.019:
            discount = round(gross * 1.25, 2) if rng.random() > 0.4 else -50.0
            issues["order_invalid_discount"] += 1
            is_clean = False
        elif roll < 0.025:
            odate = rng.choice(["2025/13/45", "not-a-date", "31-02-2025", "INVALID_DATE"])
            issues["order_malformed_date"] += 1
            is_clean = False
        elif roll < 0.030:
            cid = ""
            issues["order_missing_customer_id"] += 1
            is_clean = False
        elif roll < 0.033:
            cid = "CUST999999"
            issues["order_orphan_customer_id"] += 1
            is_clean = False
        elif roll < 0.037:
            pid = ""
            issues["order_missing_product_id"] += 1
            is_clean = False
        elif roll < 0.040:
            pid = "PROD999999"
            issues["order_orphan_product_id"] += 1
            is_clean = False
        elif roll < 0.045:
            city = ""
            issues["order_null_city"] += 1
            is_clean = False
        elif roll < 0.047:
            # Soft anomaly for Extension 6 (price way above list price)
            unit_price = round(list_price * 3.5, 2)
            gross = round(qty * unit_price, 2)
            discount = round(gross * discount_pct, 2)
            issues["order_price_anomaly"] += 1

        if is_clean:
            clean_reference_orders += 1
            clean_reference_net_sales += round(qty * float(unit_price) - float(discount), 2)

        order_row = {
            "order_id": oid,
            "order_date": odate,
            "customer_id": cid,
            "product_id": pid,
            "quantity": qty,
            "unit_price": unit_price,
            "discount": discount,
            "channel": channel,
            "city": city,
        }
        orders.append(order_row)

        # Generate payments (mostly 1 per order; some missing, some split into 2 to test T03!)
        net_est = round(max(1.0, gross - (discount if isinstance(discount, float) else 0.0)), 2)
        p_roll = rng.random()
        if p_roll < 0.03:
            issues["payment_missing_for_order"] += 1
        elif p_roll < 0.065:
            # Split payment (2 payment rows for 1 order_id -> causes row multiplication if joined naively!)
            part1 = round(net_est * 0.6, 2)
            part2 = round(net_est - part1, 2)
            for p_amt, p_status in [(part1, "SUCCESS"), (part2, rng.choice(["SUCCESS", "PENDING"]))]:
                payments.append({
                    "payment_id": f"PAY{pay_seq:08d}",
                    "order_id": oid,
                    "payment_date": (odate_obj + timedelta(days=rng.randint(0, 1))).isoformat(),
                    "payment_method": rng.choices(PAYMENT_METHODS, weights=PAYMENT_METHOD_WEIGHTS, k=1)[0],
                    "payment_amount": p_amt,
                    "payment_status": p_status,
                })
                pay_seq += 1
            issues["payment_multi_per_order"] += 1
        else:
            p_date = (odate_obj + timedelta(days=rng.randint(0, 2))).isoformat()
            p_amt: Any = net_est
            if rng.random() < 0.008:
                p_amt = -abs(net_est)
                issues["payment_invalid_amount"] += 1
            elif rng.random() < 0.005:
                p_date = "2025-99-99"
                issues["payment_malformed_date"] += 1
            payments.append({
                "payment_id": f"PAY{pay_seq:08d}",
                "order_id": oid,
                "payment_date": p_date,
                "payment_method": rng.choices(PAYMENT_METHODS, weights=PAYMENT_METHOD_WEIGHTS, k=1)[0],
                "payment_amount": p_amt,
                "payment_status": rng.choices(PAYMENT_STATUSES, weights=PAYMENT_STATUS_WEIGHTS, k=1)[0],
            })
            pay_seq += 1

        # Generate deliveries (mostly 1 per order; some missing, some invalid dispatch>delivery, some redelivery)
        d_roll = rng.random()
        if d_roll < 0.04:
            issues["delivery_missing_for_order"] += 1
        else:
            dispatch_dt = odate_obj + timedelta(days=rng.randint(0, 2))
            delivery_status = rng.choices(DELIVERY_STATUSES, weights=DELIVERY_STATUS_WEIGHTS, k=1)[0]
            if delivery_status in ("DELIVERED", "RETURNED", "DELAYED"):
                transit = rng.randint(1, 5) if delivery_status == "DELIVERED" else rng.randint(6, 14)
                delivery_dt = (dispatch_dt + timedelta(days=transit)).isoformat()
            else:
                delivery_dt = ""

            if rng.random() < 0.008 and delivery_dt:
                # Impossible date order: delivered before dispatched
                delivery_dt = (dispatch_dt - timedelta(days=rng.randint(1, 4))).isoformat()
                issues["delivery_invalid_dates"] += 1

            deliveries.append({
                "delivery_id": f"DEL{del_seq:08d}",
                "order_id": oid,
                "dispatch_date": dispatch_dt.isoformat(),
                "delivery_date": delivery_dt,
                "delivery_status": delivery_status,
                "courier_partner": rng.choice(COURIERS) if rng.random() > 0.01 else "",
            })
            del_seq += 1

            if d_roll > 0.985:
                # Second delivery attempt for same order_id (row multiplication test!)
                deliveries.append({
                    "delivery_id": f"DEL{del_seq:08d}",
                    "order_id": oid,
                    "dispatch_date": (dispatch_dt + timedelta(days=3)).isoformat(),
                    "delivery_date": (dispatch_dt + timedelta(days=6)).isoformat(),
                    "delivery_status": "DELIVERED",
                    "courier_partner": rng.choice(COURIERS),
                })
                del_seq += 1
                issues["delivery_multi_per_order"] += 1

    # Inject exact duplicate order rows (~0.8%)
    exact_dup_n = max(10, int(num_orders * 0.008))
    for i in range(exact_dup_n):
        orders.append(dict(orders[(i * 13) % num_orders]))
        issues["order_exact_duplicates"] += 1

    # Inject business-key duplicate orders with conflicting values (~0.4%)
    key_dup_n = max(10, int(num_orders * 0.004))
    for i in range(key_dup_n):
        dup = dict(orders[(i * 19 + 5) % num_orders])
        if isinstance(dup["quantity"], int) and dup["quantity"] > 0:
            dup["quantity"] = dup["quantity"] + 1
        orders.append(dup)
        issues["order_key_duplicates"] += 1

    # Inject orphan payment records referencing nonexistent orders
    orphan_pay_n = max(10, int(num_orders * 0.003))
    for i in range(orphan_pay_n):
        payments.append({
            "payment_id": f"PAY{pay_seq:08d}",
            "order_id": f"ORD_ORPHAN_{i:05d}",
            "payment_date": _rand_date(rng, start_date, end_date).isoformat(),
            "payment_method": rng.choice(PAYMENT_METHODS),
            "payment_amount": round(rng.uniform(250.0, 5000.0), 2),
            "payment_status": rng.choice(["SUCCESS", "FAILED"]),
        })
        pay_seq += 1
        issues["payment_orphan_records"] += 1

    # Inject exact duplicate payments (~0.4%)
    dup_pay_n = max(5, int(len(payments) * 0.004))
    for i in range(dup_pay_n):
        payments.append(dict(payments[(i * 17) % len(payments)]))
        issues["payment_duplicates"] += 1

    # Inject exact duplicate deliveries (~0.3%)
    dup_del_n = max(5, int(len(deliveries) * 0.003))
    for i in range(dup_del_n):
        deliveries.append(dict(deliveries[(i * 11) % len(deliveries)]))
        issues["delivery_duplicates"] += 1

    stats = {
        "base_orders": num_orders,
        "total_order_rows": len(orders),
        "total_payment_rows": len(payments),
        "total_delivery_rows": len(deliveries),
        "clean_reference_orders_approx": clean_reference_orders,
        "clean_reference_net_sales_approx": round(clean_reference_net_sales, 2),
        "issues": issues,
    }
    return orders, payments, deliveries, stats


def generate_all_datasets(config_path: str | Path | None = None, base_dir: str | Path | None = None) -> Dict[str, Any]:
    """Generate Batch 1, Batch 2 (with SCD2 customer updates), samples, and reference manifest."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    gen_cfg = cfg["data_generation"]
    num_orders = int(gen_cfg["num_orders"])
    num_batch2 = int(gen_cfg["num_batch2_orders"])
    num_customers = int(gen_cfg["num_customers"])
    num_products = int(gen_cfg["num_products"])

    b1_start = datetime.strptime(gen_cfg["batch1_start_date"], "%Y-%m-%d").date()
    b1_end = datetime.strptime(gen_cfg["batch1_end_date"], "%Y-%m-%d").date()
    b2_start = datetime.strptime(gen_cfg["batch2_start_date"], "%Y-%m-%d").date()
    b2_end = datetime.strptime(gen_cfg["batch2_end_date"], "%Y-%m-%d").date()

    raw_dir = resolve_path(cfg["paths"]["raw_dir"], base_dir)
    raw_b2_dir = resolve_path(cfg["paths"]["raw_batch2_dir"], base_dir)
    ref_dir = resolve_path(cfg["paths"]["reference_dir"], base_dir)
    sample_dir = resolve_path(cfg["paths"]["sample_dir"], base_dir)

    logger.info("Generating customers (%d) and products (%d) with seed=%d", num_customers, num_products, seed)
    customers, cust_issues = generate_customers(num_customers, rng, b1_start)
    products, prod_issues = generate_products(num_products, rng)

    logger.info("Generating Batch 1 orders (%d base lines, %s to %s)...", num_orders, b1_start, b1_end)
    b1_orders, b1_payments, b1_deliveries, b1_stats = generate_order_batch(
        num_orders=num_orders,
        start_order_num=1,
        start_date=b1_start,
        end_date=b1_end,
        customers=customers,
        products=products,
        rng=rng,
        np_rng=np_rng,
        payment_seq_start=1,
        delivery_seq_start=1,
    )

    # Write Batch 1 raw CSVs
    order_fields = ["order_id", "order_date", "customer_id", "product_id", "quantity", "unit_price", "discount", "channel", "city"]
    customer_fields = ["customer_id", "customer_name", "email", "city", "customer_segment", "registration_date"]
    product_fields = ["product_id", "product_name", "category", "brand", "list_price", "active_flag"]
    payment_fields = ["payment_id", "order_id", "payment_date", "payment_method", "payment_amount", "payment_status"]
    delivery_fields = ["delivery_id", "order_id", "dispatch_date", "delivery_date", "delivery_status", "courier_partner"]

    _write_csv(raw_dir / "orders.csv", order_fields, b1_orders)
    _write_csv(raw_dir / "customers.csv", customer_fields, customers)
    _write_csv(raw_dir / "products.csv", product_fields, products)
    _write_csv(raw_dir / "payments.csv", payment_fields, b1_payments)
    _write_csv(raw_dir / "deliveries.csv", delivery_fields, b1_deliveries)

    # Prepare Batch 2 customers (simulate SCD Type 2 updates: ~120 customers moved city / upgraded segment)
    b2_customers = [dict(c) for c in customers[:num_customers]]
    for i in range(0, min(120, len(b2_customers))):
        old_city = b2_customers[i]["city"]
        new_city = rng.choice([c for c in CITIES if c != old_city])
        b2_customers[i]["city"] = new_city
        b2_customers[i]["customer_segment"] = "VIP" if i % 2 == 0 else "Corporate"

    # Also add 50 new customers in Batch 2
    for i in range(num_customers + 1, num_customers + 51):
        fname = rng.choice(FIRST_NAMES)
        lname = rng.choice(LAST_NAMES)
        b2_customers.append({
            "customer_id": f"CUST{i:06d}",
            "customer_name": f"{fname} {lname}",
            "email": f"{fname.lower()}.{lname.lower()}{i}@example.com",
            "city": rng.choices(CITIES, weights=CITY_WEIGHTS, k=1)[0],
            "customer_segment": rng.choices(SEGMENTS, weights=SEGMENT_WEIGHTS, k=1)[0],
            "registration_date": _rand_date(rng, b2_start, b2_end).isoformat(),
        })

    logger.info("Generating Batch 2 orders (%d base lines, %s to %s)...", num_batch2, b2_start, b2_end)
    b2_orders, b2_payments, b2_deliveries, b2_stats = generate_order_batch(
        num_orders=num_batch2,
        start_order_num=num_orders + 1,
        start_date=b2_start,
        end_date=b2_end,
        customers=b2_customers,
        products=products,
        rng=rng,
        np_rng=np_rng,
        payment_seq_start=500000,
        delivery_seq_start=500000,
    )

    _write_csv(raw_b2_dir / "orders.csv", order_fields, b2_orders)
    _write_csv(raw_b2_dir / "customers.csv", customer_fields, b2_customers)
    _write_csv(raw_b2_dir / "products.csv", product_fields, products)
    _write_csv(raw_b2_dir / "payments.csv", payment_fields, b2_payments)
    _write_csv(raw_b2_dir / "deliveries.csv", delivery_fields, b2_deliveries)

    # Write 200-row sample CSVs for quick inspection & unit testing
    _write_csv(sample_dir / "orders.csv", order_fields, b1_orders[:200])
    _write_csv(sample_dir / "customers.csv", customer_fields, customers[:200])
    _write_csv(sample_dir / "products.csv", product_fields, products[:200])
    _write_csv(sample_dir / "payments.csv", payment_fields, b1_payments[:200])
    _write_csv(sample_dir / "deliveries.csv", delivery_fields, b1_deliveries[:200])

    manifest = {
        "seed": seed,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "batch1": {
            "date_range": [b1_start.isoformat(), b1_end.isoformat()],
            "customers_rows": len(customers),
            "customers_issues": cust_issues,
            "products_rows": len(products),
            "products_issues": prod_issues,
            **b1_stats,
        },
        "batch2": {
            "date_range": [b2_start.isoformat(), b2_end.isoformat()],
            "customers_rows": len(b2_customers),
            "scd2_modified_customers": min(120, num_customers),
            "scd2_new_customers": 50,
            "products_rows": len(products),
            **b2_stats,
        },
    }
    ref_dir.mkdir(parents=True, exist_ok=True)
    with (ref_dir / "generation_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    logger.info(
        "Data generation complete. Batch 1 orders=%d, payments=%d, deliveries=%d | Batch 2 orders=%d",
        len(b1_orders), len(b1_payments), len(b1_deliveries), len(b2_orders),
    )
    return manifest


if __name__ == "__main__":
    generate_all_datasets()
