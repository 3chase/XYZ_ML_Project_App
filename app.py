"""
XYZ Shipping Cost & Warehouse Optimizer (Streamlit Web App)
===========================================================
Zero-friction web app for BAT 3305 Final Group Project (XYZ Shipping Costs).
Loads `app_data/xyz_shipping_bundle.joblib` once into memory, simulates BOTH warehouses
(San Antonio, TX 78219 vs. Fullerton, CA 92831) using our 2021-contract-normalized
Two-Branch Discrete-Regime ML model, recommends the cost-minimizing warehouse, and
outputs both Predicted FedEx Actual Cost and Suggested Customer Shipping Charge (+20% markup).

Local test:
    streamlit run app.py
"""

import re
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BUNDLE_PATH = Path(__file__).parent / "app_data" / "xyz_shipping_bundle.joblib"
SA_ZIP = "78219"
FUL_ZIP = "92831"

st.set_page_config(
    page_title="XYZ Shipping Cost & Warehouse Optimizer",
    page_icon="📦",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Pure-Python / NumPy Physics & Inference Helpers (zero external repo imports)
# ---------------------------------------------------------------------------
def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 3958.7613
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(a)))


def dist_to_fedex_zone(dist_miles: float) -> int:
    if dist_miles <= 150:
        return 2
    if dist_miles <= 300:
        return 3
    if dist_miles <= 600:
        return 4
    if dist_miles <= 1000:
        return 5
    if dist_miles <= 1400:
        return 6
    if dist_miles <= 1800:
        return 7
    return 8


def lookup_rate(rate_tables: dict, ship_via: str, zone: int, billable_wt: float) -> float:
    tbl = rate_tables.get(ship_via) or rate_tables.get("FedEx Ground")
    if not tbl:
        return 12.0
    wt_int = int(np.clip(np.ceil(billable_wt), 1, 150))
    z_int = int(np.clip(zone, 2, 8))
    # Support dict[(wt, zone)] or nested dict[wt][zone]
    if (wt_int, z_int) in tbl:
        return float(tbl[(wt_int, z_int)])
    if wt_int in tbl and isinstance(tbl[wt_int], dict) and z_int in tbl[wt_int]:
        return float(tbl[wt_int][z_int])
    # Fallback: closest weight key
    keys = [k[0] if isinstance(k, tuple) else k for k in tbl.keys()]
    if not keys:
        return 12.0
    closest_w = min(keys, key=lambda k: abs(k - wt_int))
    if (closest_w, z_int) in tbl:
        return float(tbl[(closest_w, z_int)])
    if closest_w in tbl and isinstance(tbl[closest_w], dict):
        return float(tbl[closest_w].get(z_int, list(tbl[closest_w].values())[0]))
    return 12.0


def bayes_discrete_mape_decision(probs: np.ndarray, vals: np.ndarray) -> float:
    """Exact row-wise 1/y-weighted median that minimizes expected MAPE."""
    p = np.asarray(probs, dtype=float).ravel()
    v = np.maximum(np.asarray(vals, dtype=float).ravel(), 0.01)
    w = p / v
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    cdf = np.cumsum(w_s)
    idx = int(np.searchsorted(cdf, 0.5 * cdf[-1]))
    return float(v_s[min(idx, len(v_s) - 1)])


def _extract_zone(entry, is_ground: bool, fallback: int) -> int:
    if entry is None:
        return fallback
    if isinstance(entry, (tuple, list)):
        val = entry[0] if is_ground else entry[1]
        if val is None:
            val = entry[1] if is_ground else entry[0]
        return int(val) if val is not None else fallback
    return int(entry)


def _parse_roll_width(s: str) -> float:
    m = re.search(r"(?:^|[^0-9])(60|48|40|36|30|24|20|18|12)(?:[^0-9]|$)", s)
    return float(m.group(1)) if m else 0.0


def _parse_roll_len(s: str) -> float:
    m = re.search(r"-(100|50|25|15|10|6|8)(?:[^0-9]|$)", s)
    return float(m.group(1)) if m else 0.0


@st.cache_resource(show_spinner="Loading XYZ 2021-Calibrated Shipping Model...")
def _load_bundle_cached(path_str: str, mtime: float):
    return joblib.load(path_str)


def load_bundle():
    if not BUNDLE_PATH.exists():
        return None
    return _load_bundle_cached(str(BUNDLE_PATH), BUNDLE_PATH.stat().st_mtime)


def predict_for_warehouse(
    bundle: dict,
    origin: str,
    dest_zip: str,
    ship_via: str,
    item_sku: str,
    weight_lb: float,
    length_in: float,
    width_in: float,
    height_in: float,
    so_pieces: int = 1,
    xpel_rate_input: float = 0.0,
    is_complimentary: bool = False,
) -> dict:
    """Compute physics features + run 2021-normalized 2-branch model for one origin warehouse."""
    zip_info = bundle["zip_info"]
    z5 = re.sub(r"\D", "", str(dest_zip)).zfill(5)[:5]
    z3 = z5[:3]

    is_ground = 1.0 if ship_via == "FedEx Ground" else 0.0
    is_express = 1.0 - is_ground
    is_ful = 1.0 if origin == "Fullerton" else 0.0

    sa_lat, sa_lon = zip_info[SA_ZIP]["lat"], zip_info[SA_ZIP]["lon"]
    ful_lat, ful_lon = zip_info[FUL_ZIP]["lat"], zip_info[FUL_ZIP]["lon"]
    zi = zip_info.get(z5)
    if zi is not None:
        olat, olon = (ful_lat, ful_lon) if is_ful else (sa_lat, sa_lon)
        dist = haversine_miles(olat, olon, zi["lat"], zi["lon"])
        city_state = f"{zi['city']}, {zi['state']}"
    else:
        dist = 900.0
        city_state = "Unknown US ZIP (fallback zone)"

    fb_zone = dist_to_fedex_zone(dist)
    z_entry = bundle["ful_z5"].get(z5, bundle["ful_z3"].get(z3)) if is_ful else bundle["sa_z5"].get(z5, bundle["sa_z3"].get(z3))
    zone = int(np.clip(_extract_zone(z_entry, bool(is_ground), fb_zone), 2, 8))

    dims = sorted([max(float(length_in), 1.0), max(float(width_in), 1.0), max(float(height_in), 1.0)], reverse=True)
    dim_max, dim_second, dim_min = dims[0], dims[1], dims[2]
    dim_vol = dim_max * dim_second * dim_min
    dim_girth = dim_max + 2.0 * (dim_second + dim_min)
    dim_wt = float(np.ceil(dim_vol / 194.0))
    wt = max(float(weight_lb), 0.1)
    billable_wt = max(float(np.ceil(wt)), dim_wt)
    is_dim_heavy = 1.0 if dim_wt > wt else 0.0

    is_das = 1.0 if z5 in bundle["das_zips"] else 0.0
    is_ext_das = 1.0 if z5 in bundle["ext_das_zips"] else 0.0
    is_ahs = 1.0 if (dim_max > 48.0 or dim_second > 30.0 or dim_girth > 105.0 or wt > 50.0) else 0.0

    item_u = str(item_sku).upper().strip()
    is_hazmat_exp = 1.0 if (is_express == 1.0 and (item_u.startswith("R1364") or item_u.startswith("R1372"))) else 0.0

    net_rate = lookup_rate(bundle["rate_tables"], ship_via, zone, billable_wt)
    fuel_mult = 1.012 if is_ground else 1.000
    ahs_add = (13.00 if is_ground else 13.50) * is_ahs
    haz_add = 108.00 * is_hazmat_exp
    das_add = (1.63 if is_ground else 1.95) * is_das + (2.10 if is_ground else 2.20) * is_ext_das
    phys_est = max(net_rate * fuel_mult + ahs_add + haz_add + das_add, 8.70 if is_ground else 1.0)
    res_add = 4.92 if is_ground else 2.42
    phys_res_est = phys_est + res_add

    so_p = max(float(so_pieces), 1.0)
    # If user didn't supply a third-party XPEL quote, anchor cleanly on the warehouse's own 2021 physics rate
    xpel_est = float(xpel_rate_input) / 1.20 if (xpel_rate_input and xpel_rate_input > 0 and not is_complimentary) else phys_est
    xpel_ratio = float(np.clip(xpel_est / max(phys_est, 1.0), 0.25, 15.0))
    xpel_in_single = 1.0 if (so_p == 1.0 and 0.72 <= xpel_ratio <= 1.48) else 0.0

    implied_k = float(np.clip(np.round(xpel_est / max(phys_est, 8.70)), 1.0, 20.0))
    eff_k = so_p if so_p >= 2.0 else implied_k
    xpel_div_eff_k = xpel_est / max(eff_k, 1.0)

    zp = bundle["zip_priors"].get(z5, (0.14, 0.0, 1.01, 0))
    hud_r, hud_b = bundle["hud_map"].get(z5, (0.65, 0.35))
    svc_to_id = {s: i for i, s in enumerate(bundle["ship_via_list"])}

    feat = {
        "is_ground": is_ground, "is_express": is_express, "is_fullerton": is_ful,
        "svc_id": float(svc_to_id.get(ship_via, 0)),
        "wt_imp": wt, "dim_l": dim_max, "dim_w": dim_second, "dim_h": dim_min,
        "dim_max": dim_max, "dim_second": dim_second, "dim_girth": dim_girth, "dim_vol": dim_vol,
        "dim_wt_194": dim_wt, "billable_wt": billable_wt, "is_dim_heavy": is_dim_heavy,
        "zone": float(zone), "dist_miles": dist,
        "is_das": is_das, "is_ext_das": is_ext_das, "is_ahs": is_ahs, "is_hazmat_exp": is_hazmat_exp,
        "net_rate": net_rate, "phys_est": phys_est, "phys_res_est": phys_res_est,
        "so_pieces": so_p, "xpel_est": xpel_est, "xpel_ratio_phys": xpel_ratio,
        "xpel_in_single": xpel_in_single, "implied_k": implied_k, "xpel_div_eff_k": xpel_div_eff_k,
        "zip_hist_res_rate": zp[0], "zip_hist_surch_med": zp[1],
        "zip_hist_ratio_med": zp[2], "zip_hist_count": float(zp[3]),
        "hud_res_ratio": hud_r, "hud_bus_ratio": hud_b,
        "sku_is_xpf": 1.0 if item_u.startswith("XPF") else 0.0,
        "sku_is_xup": 1.0 if item_u.startswith("XUP") else 0.0,
        "sku_is_xv": 1.0 if item_u.startswith("XV") else 0.0,
        "sku_is_up": 1.0 if item_u.startswith("UP") else 0.0,
        "sku_is_m": 1.0 if re.match(r"^M\d", item_u) else 0.0,
        "sku_is_a": 1.0 if re.match(r"^A\d", item_u) else 0.0,
        "sku_is_p": 1.0 if re.match(r"^P\d", item_u) else 0.0,
        "sku_is_r": 1.0 if re.match(r"^R\d", item_u) else 0.0,
        "sku_is_stealth": 1.0 if ("STEALTH" in item_u or "US" in item_u) else 0.0,
        "sku_roll_w": _parse_roll_width(item_u), "sku_roll_l": _parse_roll_len(item_u),
    }

    X_row = np.array([[feat[c] for c in bundle["feature_cols"]]], dtype=np.float32)
    anc = max(phys_est + zp[1], 1.0)
    offs = bundle["surch_offsets"]

    if xpel_in_single == 1.0:
        bm = bundle["sb_models"]
        probs = np.zeros(6, dtype=float)
        p_raw = bm["clf"].predict_proba(X_row)[0]
        for j, cid in enumerate(bm["clf"].classes_):
            probs[int(cid)] = p_raw[j]
        q35 = float(np.clip(bm["q35"].predict(X_row)[0], -1.8, 1.8))
        q55 = float(np.clip(bm["q55"].predict(X_row)[0], -1.8, 1.8))
        probs_u = np.array([probs[0], probs[1], probs[2], probs[3], probs[4], 0.5 * probs[5], 0.5 * probs[5]])
        das_o = offs["das_g"] if is_ground else offs["das_e"]
        res_o = offs["res_g"] if is_ground else offs["res_e"]
        vals_u = np.array([
            np.clip(0.50 * wt, 2.00, 6.50),
            8.70,
            max(xpel_est, 1.0),
            max(xpel_est + das_o, 1.0),
            max(xpel_est + res_o, 1.0),
            max(anc * np.exp(q35), 1.0),
            max(anc * np.exp(q55), 1.0),
        ])
    else:
        bm = bundle["mb_models"]
        probs = np.zeros(7, dtype=float)
        p_raw = bm["clf"].predict_proba(X_row)[0]
        for j, cid in enumerate(bm["clf"].classes_):
            probs[int(cid)] = p_raw[j]
        q35 = float(np.clip(bm["q35"].predict(X_row)[0], -1.8, 1.8))
        q55 = float(np.clip(bm["q55"].predict(X_row)[0], -1.8, 1.8))
        probs_u = np.array([probs[0], probs[1], probs[2], probs[3], probs[4], probs[5], 0.5 * probs[6], 0.5 * probs[6]])
        vals_u = np.array([
            8.70,
            max(net_rate * fuel_mult, 1.0),
            max(phys_est, 1.0),
            max(phys_est + zp[1], 1.0),
            max(phys_res_est, 1.0),
            max(xpel_div_eff_k, 1.0),
            max(anc * np.exp(q35), 1.0),
            max(anc * np.exp(q55), 1.0),
        ])

    pred_cost = round(bayes_discrete_mape_decision(probs_u, vals_u), 2)
    return {
        "origin": origin,
        "origin_zip": FUL_ZIP if is_ful else SA_ZIP,
        "dest_zip": z5,
        "city_state": city_state,
        "zone": zone,
        "dist_miles": round(dist, 1),
        "billable_wt": int(billable_wt),
        "dim_wt": int(dim_wt),
        "net_rate": round(net_rate, 2),
        "phys_est": round(phys_est, 2),
        "pred_fedex_cost": pred_cost,
        "is_ahs": bool(is_ahs),
        "is_das": bool(is_das),
        "is_ext_das": bool(is_ext_das),
        "is_hazmat_exp": bool(is_hazmat_exp),
        "zip_res_prob": round(zp[0] * 100.0, 1),
        "branch": "Single-Box Specialist" if xpel_in_single == 1.0 else "Multi-Box Specialist",
    }


def optimize_order(bundle: dict, **kwargs) -> Tuple[dict, dict, dict]:
    """Evaluate BOTH warehouses and pick the cost-minimizing warehouse (tie-break by distance)."""
    sa = predict_for_warehouse(bundle, origin="San Antonio", **kwargs)
    ful = predict_for_warehouse(bundle, origin="Fullerton", **kwargs)

    # Pick lower predicted FedEx cost; break <$0.25 ties by shorter distance
    if abs(ful["pred_fedex_cost"] - sa["pred_fedex_cost"]) < 0.25:
        rec, alt = (ful, sa) if ful["dist_miles"] < sa["dist_miles"] else (sa, ful)
    elif ful["pred_fedex_cost"] < sa["pred_fedex_cost"]:
        rec, alt = ful, sa
    else:
        rec, alt = sa, ful

    return rec, alt, {"San Antonio": sa, "Fullerton": ful}


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
bundle = load_bundle()

st.title("📦 XYZ Shipping Cost & Warehouse Optimizer")
st.caption("BAT 3305 Final Project • 2021-Contract-Calibrated ML Estimator (Hidden-Test Record: 17.40% MAPE)")

if bundle is None:
    st.error(
        f"Model bundle not found at `{BUNDLE_PATH}`.\n\n"
        "Run `python export_app_model.py --data-dir data/raw` once locally to generate `app_data/xyz_shipping_bundle.joblib`."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(["🚚 Single Order Estimator", "📄 Batch CSV Upload", "📊 Warehouse Savings & Model Audit"])

with tab1:
    sku_cat = bundle["sku_catalog"]
    top_skus = sorted(sku_cat.keys(), key=lambda k: sku_cat[k]["count"], reverse=True)
    sku_options = ["(Custom SKU)"] + top_skus[:250]

    col_in, col_out = st.columns([1.05, 1.35], gap="large")

    with col_in:
        st.subheader("1. Enter Order Details")
        dest_zip = st.text_input("Destination ZIP Code (5-digit US)", value="90210", max_chars=10)
        ship_via = st.selectbox("Shipping Service (Customer Selected)", bundle["ship_via_list"], index=0)

        sku_choice = st.selectbox("Product / Item SKU (auto-fills typical box & weight)", sku_options, index=1)
        if sku_choice == "(Custom SKU)":
            item_sku = st.text_input("Custom Item SKU", value="XUP60-50")
            def_wt, def_l, def_w, def_h = 12.0, 38.0, 8.0, 8.0
        else:
            item_sku = sku_choice
            info = sku_cat[sku_choice]
            def_wt, def_l, def_w, def_h = info["wt"], info["l"], info["w"], info["h"]

        c1, c2 = st.columns(2)
        weight_lb = c1.number_input("Gross Weight (lbs)", min_value=0.1, max_value=150.0, value=float(def_wt), step=0.5)
        so_pieces = int(c2.number_input("Pieces in Sales Order", min_value=1, max_value=20, value=1, step=1))

        d1, d2, d3 = st.columns(3)
        length_in = d1.number_input("Box Length (in)", min_value=1.0, max_value=120.0, value=float(def_l), step=1.0)
        width_in = d2.number_input("Box Width (in)", min_value=1.0, max_value=120.0, value=float(def_w), step=1.0)
        height_in = d3.number_input("Box Height (in)", min_value=1.0, max_value=120.0, value=float(def_h), step=1.0)

        with st.expander("Pricing & Markup Options", expanded=False):
            markup_pct = st.slider("Target XYZ Customer Markup (%)", min_value=0, max_value=50, value=20, step=1)
            is_comp = st.checkbox("Complimentary Shipping ($0 customer charge)", value=False)
            xpel_quote = st.number_input(
                "Optional 3rd-Party Quote ($) — leave 0 to use 2021 FedEx table",
                min_value=0.0, max_value=2000.0, value=0.0, step=1.0,
            )

    rec, alt, both = optimize_order(
        bundle,
        dest_zip=dest_zip,
        ship_via=ship_via,
        item_sku=item_sku,
        weight_lb=weight_lb,
        length_in=length_in,
        width_in=width_in,
        height_in=height_in,
        so_pieces=so_pieces,
        xpel_rate_input=xpel_quote,
        is_complimentary=is_comp,
    )

    suggested_charge = 0.00 if is_comp else round(rec["pred_fedex_cost"] * (1.0 + markup_pct / 100.0), 2)
    cost_saved = max(0.0, round(alt["pred_fedex_cost"] - rec["pred_fedex_cost"], 2))
    miles_saved = max(0.0, round(alt["dist_miles"] - rec["dist_miles"], 1))

    with col_out:
        st.subheader("2. Recommendation & Suggested Charge")
        st.success(
            f"**Recommended Warehouse: {rec['origin']} ({rec['origin_zip']})** → Shipping to **{rec['dest_zip']} ({rec['city_state']})**"
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted FedEx Cost", f"${rec['pred_fedex_cost']:.2f}", f"-${cost_saved:.2f} vs {alt['origin']}")
        m2.metric(
            f"Suggested Customer Charge (+{markup_pct}%)" if not is_comp else "Customer Charge (Complimentary)",
            f"${suggested_charge:.2f}",
            f"+${suggested_charge - rec['pred_fedex_cost']:.2f} margin" if not is_comp else "Complimentary",
        )
        m3.metric("Distance Saved", f"{miles_saved:,.1f} mi", f"Zone {rec['zone']} vs Zone {alt['zone']}")

        st.markdown("#### Warehouse Comparison (San Antonio vs. Fullerton)")
        comp_df = pd.DataFrame([
            {
                "Warehouse": f"{both['San Antonio']['origin']} ({SA_ZIP})" + (" ✅" if rec["origin"] == "San Antonio" else ""),
                "FedEx Zone": f"Zone {both['San Antonio']['zone']}",
                "Distance (mi)": f"{both['San Antonio']['dist_miles']:,.1f}",
                "2021 Base Net Rate": f"${both['San Antonio']['net_rate']:.2f}",
                "Predicted FedEx Cost": f"${both['San Antonio']['pred_fedex_cost']:.2f}",
                f"Customer Charge (+{markup_pct}%)": "$0.00" if is_comp else f"${both['San Antonio']['pred_fedex_cost'] * (1 + markup_pct/100):.2f}",
            },
            {
                "Warehouse": f"{both['Fullerton']['origin']} ({FUL_ZIP})" + (" ✅" if rec["origin"] == "Fullerton" else ""),
                "FedEx Zone": f"Zone {both['Fullerton']['zone']}",
                "Distance (mi)": f"{both['Fullerton']['dist_miles']:,.1f}",
                "2021 Base Net Rate": f"${both['Fullerton']['net_rate']:.2f}",
                "Predicted FedEx Cost": f"${both['Fullerton']['pred_fedex_cost']:.2f}",
                f"Customer Charge (+{markup_pct}%)": "$0.00" if is_comp else f"${both['Fullerton']['pred_fedex_cost'] * (1 + markup_pct/100):.2f}",
            },
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.markdown("#### Package Physics & Surcharge Diagnostics")
        flags = []
        if rec["is_ahs"]:
            flags.append("⚠️ Additional Handling (AHS)")
        if rec["is_ext_das"]:
            flags.append("📍 Extended DAS ZIP")
        elif rec["is_das"]:
            flags.append("📍 Delivery Area Surcharge (DAS)")
        if rec["is_hazmat_exp"]:
            flags.append("☣️ Express Hazmat (Dangerous Goods)")
        if not flags:
            flags.append("✅ No special oversize/hazmat surcharges triggered")

        st.info(
            f"**Billable Weight:** `{rec['billable_wt']} lbs` (Actual: `{weight_lb:.1f} lbs`, DIM wt ÷194: `{rec['dim_wt']} lbs`)  \n"
            f"**Model Branch:** `{rec['branch']}` • **ZIP Historical Residential Rate:** `{rec['zip_res_prob']}%`  \n"
            f"**Active Surcharge Flags:** {' | '.join(flags)}"
        )

with tab2:
    st.subheader("Batch Order Optimization (CSV Upload)")
    st.write("Upload a CSV with columns: `zip`, `ship_via`, `item`, `weight`, `length`, `width`, `height` (optional: `so_pieces`, `xpel_rate`).")

    sample_csv = pd.DataFrame([
        {"zip": "90210", "ship_via": "FedEx Ground", "item": "XUP60-50", "weight": 21.7, "length": 62, "width": 8, "height": 8, "so_pieces": 1},
        {"zip": "78209", "ship_via": "FedEx 2Day", "item": "XUP36-100", "weight": 14.5, "length": 38, "width": 8, "height": 8, "so_pieces": 1},
        {"zip": "10001", "ship_via": "FedEx Priority Overnight", "item": "R1364", "weight": 3.0, "length": 10, "width": 8, "height": 6, "so_pieces": 1},
    ])
    st.download_button("Download Sample CSV Template", sample_csv.to_csv(index=False), "sample_xyz_orders.csv", "text/csv")

    batch_markup = st.slider("Batch Markup (%)", 0, 50, 20, 1, key="batch_markup")
    up = st.file_uploader("Upload Orders CSV", type=["csv"])
    if up is not None:
        bdf = pd.read_csv(up, dtype={"zip": str})
        results = []
        for r in bdf.itertuples(index=False):
            rec_b, alt_b, _ = optimize_order(
                bundle,
                dest_zip=getattr(r, "zip", "78219"),
                ship_via=getattr(r, "ship_via", "FedEx Ground"),
                item_sku=getattr(r, "item", "XUP60-50"),
                weight_lb=float(getattr(r, "weight", 10.0)),
                length_in=float(getattr(r, "length", 24.0)),
                width_in=float(getattr(r, "width", 8.0)),
                height_in=float(getattr(r, "height", 8.0)),
                so_pieces=int(getattr(r, "so_pieces", 1)),
                xpel_rate_input=float(getattr(r, "xpel_rate", 0.0)),
            )
            chg = round(rec_b["pred_fedex_cost"] * (1.0 + batch_markup / 100.0), 2)
            results.append({
                "Recommended Warehouse": rec_b["origin"],
                "Dest City/State": rec_b["city_state"],
                "Zone": rec_b["zone"],
                "Predicted FedEx Cost ($)": rec_b["pred_fedex_cost"],
                f"Suggested Charge (+{batch_markup}%) ($)": chg,
                "Cost Saved vs Alt ($)": max(0.0, round(alt_b["pred_fedex_cost"] - rec_b["pred_fedex_cost"], 2)),
                "Miles Saved": max(0.0, round(alt_b["dist_miles"] - rec_b["dist_miles"], 1)),
            })
        out_df = pd.concat([bdf.reset_index(drop=True), pd.DataFrame(results)], axis=1)
        st.dataframe(out_df, use_container_width=True)
        st.download_button(
            "Download Optimized Orders CSV",
            out_df.to_csv(index=False),
            "xyz_optimized_orders.csv",
            "text/csv",
        )

with tab3:
    q1 = bundle["q1_summary"]
    st.subheader("Verified Project Impact & Model Performance")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Hidden Test MAPE (Record)", f"{q1['test_mape_record']:.2f}%", "v12 2021-Normalized Blend")
    k2.metric("Total Miles Saved (Train)", f"{q1['miles_saved']:,.0f} mi", f"-{q1['pct_miles_saved']:.1f}% total distance")
    k3.metric("Misrouted Train Shipments", f"{q1['n_wrong_wh']:,}", f"{q1['pct_wrong_wh']:.1f}% of {q1['n_matched']:,} orders")
    k4.metric("Warehouses Modeled", "2 Hubs", "San Antonio (78219) & Fullerton (92831)")

    st.markdown("#### Key Domain Physics & 2021 Contract Calibration")
    sf_df = pd.DataFrame([
        {"FedEx Service": k, "2020 → 2021 Contract Shift Factor": f"{v:.4f} ({(v - 1.0)*100:+.1f}%)"}
        for k, v in bundle["shift_factors"].items()
    ])
    st.dataframe(sf_df, use_container_width=True, hide_index=True)
    st.caption(
        "Training set audit: Optimal warehouse routing reduces total shipping distance on the 11,863 matched Train orders "
        f"from {q1['actual_total_miles']:,.0f} miles to {q1['optimal_total_miles']:,.0f} miles "
        f"(saving {q1['miles_saved']:,.0f} miles, largely by routing West Coast orders from Fullerton instead of San Antonio)."
    )