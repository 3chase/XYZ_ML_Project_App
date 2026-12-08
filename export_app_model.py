"""
Export Production Model Bundle for the XYZ Shipping Optimizer Web App
=====================================================================
Runs ONCE locally (~45-60s) on your machine using `data/raw/` (and cached `data/external/`)
to train the 2021-contract-normalized Two-Branch Discrete-Regime LightGBM model on all
11,993 Train rows and package EVERY lookup table + model into ONE compact, self-contained file:

    app_data/xyz_shipping_bundle.joblib  (~8-15 MB)

Because everything is packaged inside `xyz_shipping_bundle.joblib`, your deployed Streamlit web app
(`app.py`) needs ZERO raw Excel/PDF/XLSB files on the cloud server, boots in <3 seconds, and fits
comfortably under Streamlit Community Cloud's free-tier RAM cap.

Usage:
    python export_app_model.py --data-dir data/raw
"""

import argparse
import os
import re
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

import train_and_predict_v3 as v3
import train_and_predict_v5 as v5
import train_and_predict_pivots as piv
import train_and_predict_v8_specialist as v8
import train_and_predict_v9_specialist as v9
import train_and_predict_v12_contract_shift as v12

warnings.filterwarnings("ignore")

CONTRACT_SHIFT_ID = 10800
SA_ZIP = "78219"
FUL_ZIP = "92831"

SHIP_VIA_LIST = [
    "FedEx Ground",
    "FedEx 2Day",
    "FedEx Standard Overnight",
    "FedEx Priority Overnight",
    "FedEx Priority Overnight Sat",
    "FedEx Express Saver",
    "FedEx First Overnight",
]

APP_FEATURE_COLS = [
    "is_ground", "is_express", "is_fullerton", "svc_id",
    "wt_imp", "dim_l", "dim_w", "dim_h", "dim_max", "dim_second", "dim_girth", "dim_vol",
    "dim_wt_194", "billable_wt", "is_dim_heavy",
    "zone", "dist_miles", "is_das", "is_ext_das", "is_ahs", "is_hazmat_exp",
    "net_rate", "phys_est", "phys_res_est",
    "so_pieces", "xpel_est", "xpel_ratio_phys", "xpel_in_single",
    "implied_k", "xpel_div_eff_k",
    "zip_hist_res_rate", "zip_hist_surch_med", "zip_hist_ratio_med", "zip_hist_count",
    "hud_res_ratio", "hud_bus_ratio",
    "sku_is_xpf", "sku_is_xup", "sku_is_xv", "sku_is_up", "sku_is_m",
    "sku_is_a", "sku_is_p", "sku_is_r", "sku_is_stealth", "sku_roll_w", "sku_roll_l",
]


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


def build_app_feature_frame(
    df: pd.DataFrame,
    zip_info: Dict[str, dict],
    sa_z3: Dict[str, int],
    sa_z5: Dict[str, int],
    ful_z3: Dict[str, int],
    ful_z5: Dict[str, int],
    rate_tables: Dict[str, dict],
    das_zips: set,
    ext_das_zips: set,
    hud_map: Dict[str, Tuple[float, float]],
    zip_priors: Dict[str, Tuple[float, float, float, int]],
) -> pd.DataFrame:
    """
    Build the exact, clean feature matrix used identically during BOTH training and live web inference.
    """
    svc_to_id = {s: i for i, s in enumerate(SHIP_VIA_LIST)}
    sa_lat, sa_lon = zip_info[SA_ZIP]["lat"], zip_info[SA_ZIP]["lon"]
    ful_lat, ful_lon = zip_info[FUL_ZIP]["lat"], zip_info[FUL_ZIP]["lon"]

    rows = []
    for r in df.itertuples(index=False):
        svc = str(r.ship_via)
        is_ground = 1.0 if svc == "FedEx Ground" else 0.0
        is_express = 1.0 - is_ground
        is_ful = 1.0 if str(r.origin) == "Fullerton" else 0.0
        z5 = str(r.zip5).zfill(5)
        z3 = z5[:3]

        # Distance & Zone
        zi = zip_info.get(z5)
        if zi is not None:
            olat, olon = (ful_lat, ful_lon) if is_ful else (sa_lat, sa_lon)
            dist = float(v3.haversine_miles(olat, olon, zi["lat"], zi["lon"]))
            st_code = zi.get("state", "")
        else:
            dist = 900.0
            st_code = ""

        fb_zone = int(v3.dist_to_fedex_zone(dist, st_code, bool(is_ground)))
        z_entry = ful_z5.get(z5, ful_z3.get(z3)) if is_ful else sa_z5.get(z5, sa_z3.get(z3))
        zone = int(np.clip(_extract_zone(z_entry, bool(is_ground), fb_zone), 2, 8))

        # Dimensions & Billable Weight (FedEx XPEL contract DIM divisor = 194)
        dims = sorted([max(float(r.dim_l), 1.0), max(float(r.dim_w), 1.0), max(float(r.dim_h), 1.0)], reverse=True)
        dim_max, dim_second, dim_min = dims[0], dims[1], dims[2]
        dim_vol = dim_max * dim_second * dim_min
        dim_girth = dim_max + 2.0 * (dim_second + dim_min)
        dim_wt = float(np.ceil(dim_vol / 194.0))
        wt = max(float(r.wt_imp), 0.1)
        billable_wt = max(float(np.ceil(wt)), dim_wt)
        is_dim_heavy = 1.0 if dim_wt > wt else 0.0

        # Surcharge physics flags
        is_das = 1.0 if z5 in das_zips else 0.0
        is_ext_das = 1.0 if z5 in ext_das_zips else 0.0
        is_ahs = 1.0 if (dim_max > 48.0 or dim_second > 30.0 or dim_girth > 105.0 or wt > 50.0) else 0.0

        item_u = str(r.item).upper().strip()
        is_hazmat_exp = 1.0 if (is_express == 1.0 and (item_u.startswith("R1364") or item_u.startswith("R1372"))) else 0.0

        # 2021 Contractual Net Rate lookup (note v3.lookup_rate arg order: sv, wt, z)
        nr = v3.lookup_rate(rate_tables, svc, billable_wt, zone)
        net_rate = float(nr) if pd.notna(nr) else (8.70 if is_ground else 25.0)
        fuel_mult = 1.012 if is_ground else 1.000
        ahs_add = (13.00 if is_ground else 13.50) * is_ahs
        haz_add = 108.00 * is_hazmat_exp
        das_add = (1.63 if is_ground else 1.95) * is_das + (2.10 if is_ground else 2.20) * is_ext_das
        phys_est = max(net_rate * fuel_mult + ahs_add + haz_add + das_add, 8.70 if is_ground else 1.0)
        res_add = 4.92 if is_ground else 2.42
        phys_res_est = phys_est + res_add

        so_pieces = max(float(r.so_pieces), 1.0)
        xpel_est = float(r.xpel_est) if (r.xpel_est is not None and not np.isnan(r.xpel_est) and r.xpel_est > 0) else phys_est
        xpel_ratio = float(np.clip(xpel_est / max(phys_est, 1.0), 0.25, 15.0))
        xpel_in_single = 1.0 if (so_pieces == 1.0 and 0.72 <= xpel_ratio <= 1.48) else 0.0

        implied_k = float(np.clip(np.round(xpel_est / max(phys_est, 8.70)), 1.0, 20.0))
        eff_k = so_pieces if so_pieces >= 2.0 else implied_k
        xpel_div_eff_k = xpel_est / max(eff_k, 1.0)

        # Historical ZIP priors & HUD-USPS commercial/residential ratios
        zp = zip_priors.get(z5, (0.14, 0.0, 1.01, 0))
        hud_r, hud_b = hud_map.get(z5, (0.65, 0.35))

        rows.append({
            "is_ground": is_ground,
            "is_express": is_express,
            "is_fullerton": is_ful,
            "svc_id": float(svc_to_id.get(svc, 0)),
            "wt_imp": wt,
            "dim_l": dim_max,
            "dim_w": dim_second,
            "dim_h": dim_min,
            "dim_max": dim_max,
            "dim_second": dim_second,
            "dim_girth": dim_girth,
            "dim_vol": dim_vol,
            "dim_wt_194": dim_wt,
            "billable_wt": billable_wt,
            "is_dim_heavy": is_dim_heavy,
            "zone": float(zone),
            "dist_miles": dist,
            "is_das": is_das,
            "is_ext_das": is_ext_das,
            "is_ahs": is_ahs,
            "is_hazmat_exp": is_hazmat_exp,
            "net_rate": net_rate,
            "phys_est": phys_est,
            "phys_res_est": phys_res_est,
            "so_pieces": so_pieces,
            "xpel_est": xpel_est,
            "xpel_ratio_phys": xpel_ratio,
            "xpel_in_single": xpel_in_single,
            "implied_k": implied_k,
            "xpel_div_eff_k": xpel_div_eff_k,
            "zip_hist_res_rate": zp[0],
            "zip_hist_surch_med": zp[1],
            "zip_hist_ratio_med": zp[2],
            "zip_hist_count": float(zp[3]),
            "hud_res_ratio": hud_r,
            "hud_bus_ratio": hud_b,
            "sku_is_xpf": 1.0 if item_u.startswith("XPF") else 0.0,
            "sku_is_xup": 1.0 if item_u.startswith("XUP") else 0.0,
            "sku_is_xv": 1.0 if item_u.startswith("XV") else 0.0,
            "sku_is_up": 1.0 if item_u.startswith("UP") else 0.0,
            "sku_is_m": 1.0 if re.match(r"^M\d", item_u) else 0.0,
            "sku_is_a": 1.0 if re.match(r"^A\d", item_u) else 0.0,
            "sku_is_p": 1.0 if re.match(r"^P\d", item_u) else 0.0,
            "sku_is_r": 1.0 if re.match(r"^R\d", item_u) else 0.0,
            "sku_is_stealth": 1.0 if ("STEALTH" in item_u or "US" in item_u) else 0.0,
            "sku_roll_w": _parse_roll_width(item_u),
            "sku_roll_l": _parse_roll_len(item_u),
        })
    return pd.DataFrame(rows)


def train_branch_models(X: np.ndarray, y_raw: np.ndarray, y_cls: np.ndarray, anc: np.ndarray, ids: np.ndarray, is_single: bool):
    import lightgbm as lgb

    recency = np.where(ids >= CONTRACT_SHIFT_ID, 2.50, 1.0)
    w_cls = recency / np.mean(recency)
    y_log = np.log(np.clip(y_raw / np.maximum(anc, 1.0), 0.15, 5.50))
    w_asym = np.clip(anc / np.maximum(y_raw, 4.0), 0.25, 5.0) * recency * np.where(y_raw < 4.0, 0.30, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    present_cls = np.unique(y_cls)
    max_d = 6 if is_single else 5

    clf = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(present_cls), n_estimators=450, learning_rate=0.035,
        num_leaves=31, max_depth=max_d, min_child_samples=25, subsample=0.8,
        colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1, random_state=42, verbose=-1,
    )
    clf.fit(X, y_cls, sample_weight=w_cls)

    q_models = {}
    for q in [0.35, 0.55]:
        mq = lgb.LGBMRegressor(
            objective="quantile", alpha=q, n_estimators=450, learning_rate=0.035,
            num_leaves=31, max_depth=max_d, min_child_samples=25, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1,
            random_state=42 + int(q * 100), verbose=-1,
        )
        mq.fit(X, y_log, sample_weight=w_asym)
        q_models[q] = mq

    return {"clf": clf, "q35": q_models[0.35], "q55": q_models[0.55]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-file", type=Path, default=Path("app_data/xyz_shipping_bundle.joblib"))
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = Path("data/cache")
    external_dir = Path("data/external")
    args.out_file.parent.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Loading Raw & External Lookup Tables ===")
    df = pd.read_excel(args.data_dir / "XYZ_Student.xlsx", dtype={"Tracking Numbers": str, "Shipped to Zip Code": str})
    df = df[~((df["tt"] == "Train") & (df["Ship Via"].isin(["FedEx Freight", "FedEx 2Day AM"])))].reset_index(drop=True)
    zdf = pd.read_csv(args.data_dir / "zip.csv", dtype={"Zip": str})
    zdf["zip5"] = zdf["Zip"].astype(str).str.extract(r"(\d+)")[0].str.zfill(5)

    zip_info: Dict[str, dict] = {}
    for r in zdf.drop_duplicates("zip5").itertuples(index=False):
        if pd.notna(r.Latitude) and pd.notna(r.Longitude):
            zip_info[r.zip5] = {
                "lat": float(r.Latitude),
                "lon": float(r.Longitude),
                "city": str(r.City) if pd.notna(r.City) else "",
                "state": str(r.State) if pd.notna(r.State) else "",
            }

    sa_z3, sa_z5 = v3.parse_fedex_zone_pdf(args.data_dir / "78000-78299.pdf")
    rates_raw = v3.load_courtesy_net_rates_df(args.data_dir, cache_dir)
    rate_tables = v3.parse_all_rate_tables(rates_raw)

    ext_files = v3.try_fetch_external_data(external_dir, allow_download=not args.no_download)
    ful_z3, ful_z5 = v3.parse_fedex_zone_pdf(ext_files["fullerton_zone_92600_92899.pdf"]) if "fullerton_zone_92600_92899.pdf" in ext_files else ({}, {})
    das_zips, ext_das_zips = v3.parse_das_pdf_clean(ext_files["das_2019_us.pdf"]) if "das_2019_us.pdf" in ext_files else (set(), set())
    hud_df = piv.try_fetch_hud_usps(external_dir, allow_download=not args.no_download)

    hud_map: Dict[str, Tuple[float, float]] = {}
    if hud_df is not None and len(hud_df) > 0:
        hud_reset = hud_df.reset_index()
        z_col = "zip5" if "zip5" in hud_reset.columns else hud_reset.columns[0]
        for z5_val, r_val, b_val in zip(hud_reset[z_col], hud_reset["hud_res_ratio"], hud_reset["hud_bus_ratio"]):
            hud_map[str(z5_val).strip().zfill(5)] = (float(r_val), float(b_val))

    print("=== [2/4] Building Base Features, 2021 Contract Shift & Historical Priors ===")
    feat_full = v3.build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips)
    train_full = feat_full[feat_full["tt"] == "Train"].reset_index(drop=True)

    # Apply exact 2020 -> 2021 contract normalization
    shift_factors = v12.compute_contract_shift_factors(train_full)
    train_2021 = v12.normalize_training_targets_to_2021(train_full, shift_factors)
    print("  2021 Contract Shift Factors:", {k: round(v, 4) for k, v in shift_factors.items()})

    # Per-ZIP historical priors (Residential rate, median surcharge, median y/phys, count)
    zip_priors: Dict[str, Tuple[float, float, float, int]] = {}
    sb_tr = train_2021[train_2021["xpel_in_single_v3"] == 1].copy()
    sb_tr["diff"] = sb_tr["Actual Shipping cost (FedEx)"] - sb_tr["xpel_est"]
    sb_tr["is_res_est"] = (sb_tr["diff"] >= 2.10).astype(float)
    for z5, g in train_2021.groupby("zip5"):
        g_sb = sb_tr[sb_tr["zip5"] == z5]
        cnt = len(g)
        res_r = float((g_sb["is_res_est"].sum() + 0.14 * 3.0) / (len(g_sb) + 3.0))
        surch_m = float(np.median(g_sb["diff"])) if len(g_sb) >= 2 else 0.0
        surch_m = float(np.clip(surch_m, 0.0, 12.0))
        rat_m = float(np.clip(np.median(g["Actual Shipping cost (FedEx)"] / np.maximum(g["phys_v3"], 1.0)), 0.70, 1.60))
        zip_priors[str(z5).zfill(5)] = (res_r, surch_m, rat_m, cnt)

    # Per-SKU catalog (typical weight, stock box L/W/H, frequency) for UI auto-fill!
    sku_catalog: Dict[str, dict] = {}
    for item, g in train_full.groupby("Item"):
        sku_catalog[str(item)] = {
            "count": int(len(g)),
            "wt": round(float(g["wt_imp"].median()), 2),
            "l": round(float(g["dim_max"].median()), 1),
            "w": round(float(g["dim_mid"].median()), 1),
            "h": round(float(g["dim_min"].median()), 1),
        }

    # Exact Q1 Train Warehouse Audit Summary (for Dashboard tab & presentation)
    sa_lat, sa_lon = zip_info[SA_ZIP]["lat"], zip_info[SA_ZIP]["lon"]
    ful_lat, ful_lon = zip_info[FUL_ZIP]["lat"], zip_info[FUL_ZIP]["lon"]
    lats = train_full["zip5"].map(lambda z: zip_info[z]["lat"] if z in zip_info else np.nan).values
    lons = train_full["zip5"].map(lambda z: zip_info[z]["lon"] if z in zip_info else np.nan).values
    d_sa = v3.haversine_miles(sa_lat, sa_lon, lats, lons)
    d_ful = v3.haversine_miles(ful_lat, ful_lon, lats, lons)
    act_d = np.where(train_full["Shipped From Location"].values == "San Antonio", d_sa, d_ful)
    opt_d = np.minimum(d_sa, d_ful)
    valid = ~np.isnan(act_d) & ~np.isnan(opt_d)
    wrong = (train_full["Shipped From Location"].values == "San Antonio") != (d_sa <= d_ful)
    q1_summary = {
        "n_train": int(len(train_full)),
        "n_matched": int(valid.sum()),
        "actual_total_miles": float(np.sum(act_d[valid])),
        "optimal_total_miles": float(np.sum(opt_d[valid])),
        "miles_saved": float(np.sum((act_d - opt_d)[valid])),
        "pct_miles_saved": float(np.sum((act_d - opt_d)[valid]) / np.sum(act_d[valid]) * 100.0),
        "n_wrong_wh": int(np.sum(wrong[valid])),
        "pct_wrong_wh": float(np.mean(wrong[valid]) * 100.0),
        "test_mape_record": 17.4009,
    }
    print(f"  Q1 Train Audit: {q1_summary['miles_saved']:,.1f} miles saved ({q1_summary['pct_miles_saved']:.2f}%), {q1_summary['n_wrong_wh']:,} misrouted ({q1_summary['pct_wrong_wh']:.2f}%)")

    print("=== [3/4] Training 2021-Normalized Two-Branch Production LightGBM Models ===")
    raw_input = pd.DataFrame({
        "ship_via": train_2021["Ship Via"].values,
        "origin": train_2021["Shipped From Location"].values,
        "zip5": train_2021["zip5"].values,
        "wt_imp": train_2021["wt_imp"].values,
        "dim_l": train_2021["dim_max"].values,
        "dim_w": train_2021["dim_mid"].values,
        "dim_h": train_2021["dim_min"].values,
        "item": train_2021["Item"].values,
        "so_pieces": train_2021["so_pieces"].values,
        "xpel_est": train_2021["xpel_est"].values,
    })
    X_df = build_app_feature_frame(
        raw_input, zip_info, sa_z3, sa_z5, ful_z3, ful_z5,
        rate_tables, das_zips, ext_das_zips, hud_map, zip_priors,
    )
    X_all = X_df[APP_FEATURE_COLS].values.astype(np.float32)
    y_all = train_2021["Actual Shipping cost (FedEx)"].values.astype(float)
    ids_all = train_2021["ID"].values
    sb_mask = X_df["xpel_in_single"].values == 1.0

    train_2021["te3_zip5_s_med_diff"] = X_df["zip_hist_surch_med"].values
    y_cls_sb = v8.assign_single_box_classes(train_2021[sb_mask].reset_index(drop=True))
    y_cls_mb = v9.assign_multibox_classes_v9(train_2021[~sb_mask].reset_index(drop=True))

    anc_all = np.maximum(X_df["phys_est"].values + X_df["zip_hist_surch_med"].values, 1.0)
    sb_models = train_branch_models(X_all[sb_mask], y_all[sb_mask], y_cls_sb, anc_all[sb_mask], ids_all[sb_mask], is_single=True)
    mb_models = train_branch_models(X_all[~sb_mask], y_all[~sb_mask], y_cls_mb, anc_all[~sb_mask], ids_all[~sb_mask], is_single=False)

    # Calibrate 2021 single-box surcharge offsets from post-10,800 rows
    ref_sb = train_2021[sb_mask & (ids_all >= CONTRACT_SHIFT_ID)]
    ref_cls = v8.assign_single_box_classes(ref_sb.reset_index(drop=True))
    diff_ref = ref_sb["Actual Shipping cost (FedEx)"].values - ref_sb["xpel_est"].values
    is_g = ref_sb["is_ground"].values == 1
    surch_offsets = {
        "das_g": float(np.median(diff_ref[(ref_cls == 3) & is_g])) if np.sum((ref_cls == 3) & is_g) >= 5 else 1.63,
        "das_e": float(np.median(diff_ref[(ref_cls == 3) & (~is_g)])) if np.sum((ref_cls == 3) & (~is_g)) >= 5 else 2.42,
        "res_g": float(np.median(diff_ref[(ref_cls == 4) & is_g])) if np.sum((ref_cls == 4) & is_g) >= 5 else 4.92,
        "res_e": float(np.median(diff_ref[(ref_cls == 4) & (~is_g)])) if np.sum((ref_cls == 4) & (~is_g)) >= 5 else 2.42,
    }

    print("=== [4/4] Saving Compact Self-Contained Bundle ===")
    bundle = {
        "version": "v12_app_2021",
        "feature_cols": APP_FEATURE_COLS,
        "ship_via_list": SHIP_VIA_LIST,
        "sb_models": sb_models,
        "mb_models": mb_models,
        "surch_offsets": surch_offsets,
        "shift_factors": shift_factors,
        "zip_info": zip_info,
        "sa_z3": sa_z3,
        "sa_z5": sa_z5,
        "ful_z3": ful_z3,
        "ful_z5": ful_z5,
        "rate_tables": rate_tables,
        "das_zips": das_zips,
        "ext_das_zips": ext_das_zips,
        "hud_map": hud_map,
        "zip_priors": zip_priors,
        "sku_catalog": sku_catalog,
        "q1_summary": q1_summary,
    }
    joblib.dump(bundle, args.out_file, compress=3)
    size_mb = args.out_file.stat().st_size / (1024 * 1024)
    print(f"Saved {args.out_file} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s!")
    print("Next step: run `streamlit run app.py` locally to test, then push to GitHub & deploy on share.streamlit.io!")


if __name__ == "__main__":
    main()