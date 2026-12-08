"""
XYZ Shipping Cost — Fast Multi-Lane Pivot Script (Packaging Physics + HUD-USPS + Discrete Regime Classifier + AutoGluon)
========================================================================================================================
Designed to test genuinely DIFFERENT lanes quickly (1-5 minutes total) instead of slow GBDT tuning:

  1. Packaging & Cartonization Features (inspired by Packrift/packaging-utils & GenPark cartonization):
     - Item-vs-Box dead-air / void ratio (`void_ratio`, `item_box_len_diff`) to detect re-boxing
       where a 62"/74" Stock Box ships in a smaller carton without AHS ($8.70).
     - Alternative FedEx retail DIM divisor (`139`) -> `dim_wt_139`, `bill_wt_139`, `net_rate_139`.
     - Tube/aspect-ratio geometry (`aspect_ratio`, `is_square_cross_sec`, `surface_area`).

  2. External Commercial-vs-Residential ZIP Signal (HUD-USPS Crosswalk via TRezendes/zipDB):
     - Auto-downloads `ZIP_COUNTY_092023.xlsx` -> exact USPS `bus_ratio` & `res_ratio` per ZIP5
       to separate commercial installer ZIPs from residential delivery surcharge (+$4.85) ZIPs.

  3. Two Fast, Non-GBDT-Tuning Modeling Pivots:
     - `--mode classifier` (~60s): Two-Stage Discrete FedEx Billing-Regime Classifier
       predicting P(Multiweight <$8), P(Ground Min $8.70), P(Exact XPEL), P(XPEL+DAS),
       P(XPEL+Res +$4.85), P(Continuous) -> exact discrete Bayes-optimal MAPE decision!
     - `--mode autogluon` (~5 min): Open-source AutoGluon multi-family stack
       (NN_TORCH + FASTAI + RandomForest + ExtraTrees + GBM + CAT) directly optimizing MAPE!
     - Optional `--blend-with submission_v6.csv` creates an instant cross-family geometric blend.

Usage:
    # Pivot 1: Fast Two-Stage Discrete Billing-Regime Classifier (~60s)
    python train_and_predict_pivots.py --mode classifier --data-dir data/raw --output-csv submission_pivot_cls.csv --blend-with submission_v6.csv

    # Pivot 2: AutoGluon Multi-Family Stack (requires: pip install autogluon.tabular) (~5 min)
    python train_and_predict_pivots.py --mode autogluon --time-limit 300 --data-dir data/raw --output-csv submission_pivot_ag.csv --blend-with submission_v6.csv
"""

import argparse
import os
import time
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import train_and_predict_v3 as v3
import train_and_predict_v5 as v5
import train_and_predict_v6 as v6

warnings.filterwarnings("ignore")

HUD_ZIP_URL = "https://raw.githubusercontent.com/TRezendes/zipDB/main/ZIP_COUNTY_092023.xlsx"


# =============================================================================
# 1. EXTERNAL HUD-USPS COMMERCIAL vs RESIDENTIAL RATIOS + PACKAGING PHYSICS
# =============================================================================
def try_fetch_hud_usps(external_dir: Path, allow_download: bool = True) -> Optional[pd.DataFrame]:
    external_dir.mkdir(parents=True, exist_ok=True)
    fpath = external_dir / "ZIP_COUNTY_092023.xlsx"
    if not fpath.exists() and allow_download:
        try:
            import urllib.request
            req = urllib.request.Request(HUD_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
                if len(data) > 50000:
                    fpath.write_bytes(data)
                    print(f"[External] Downloaded HUD-USPS ZIP_COUNTY_092023.xlsx ({len(data):,} bytes)")
        except Exception as exc:
            print(f"[External] Skipped HUD-USPS crosswalk ({exc})")
    if fpath.exists() and fpath.stat().st_size > 50000:
        try:
            hud = pd.read_excel(fpath, dtype={"ZIP": str})
            cols_upper = {c.upper(): c for c in hud.columns}
            zcol = cols_upper.get("ZIP", hud.columns[0])
            hud["zip5"] = hud[zcol].astype(str).str.strip().str[:5].str.zfill(5)
            rcol = cols_upper.get("RES_RATIO")
            bcol = cols_upper.get("BUS_RATIO")
            if rcol and bcol:
                # Aggregate across split counties by taking max/sum residential vs business share
                agg = hud.groupby("zip5")[[rcol, bcol]].mean()
                agg.columns = ["hud_res_ratio", "hud_bus_ratio"]
                agg["hud_bus_to_res"] = agg["hud_bus_ratio"] / np.maximum(agg["hud_res_ratio"], 0.01)
                return agg
        except Exception as exc:
            print(f"[External] Could not parse HUD-USPS crosswalk ({exc})")
    return None


def add_packaging_and_hud_features(df: pd.DataFrame, rate_tables: dict, hud_df: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    """Add cartonization dead-air, alternative DIM-139 rates, tube geometry, and HUD-USPS ratios."""
    out = df.copy()

    # Cartonization & void/dead-air ratio (Packrift/GenPark packaging physics)
    item_h = out["Item Height"].fillna(out["Stock Box Item Height_imp"])
    item_l = out["Item Length"].fillna(out["Stock Box Item Length_imp"])
    item_w = out["Item Width"].fillna(out["Stock Box Item Width_imp"])
    item_vol = np.maximum(item_h * item_l * item_w, 1.0)
    out["void_ratio"] = np.clip(1.0 - (item_vol / np.maximum(out["box_vol"], 1.0)), -1.0, 1.0)
    out["item_box_len_diff"] = out["Stock Box Item Length_imp"] - item_l
    out["aspect_ratio"] = out["dim_max"] / np.maximum(out["dim_mid"], 1.0)
    out["is_square_cross_sec"] = (np.abs(out["dim_mid"] - out["dim_min"]) < 0.5).astype(int)
    out["surface_area"] = 2.0 * (
        out["dim_max"] * out["dim_mid"] + out["dim_max"] * out["dim_min"] + out["dim_mid"] * out["dim_min"]
    )

    # Alternative FedEx standard retail DIM divisor (139 vs XPEL contract 194)
    out["dim_wt_139"] = out["box_vol"] / 139.0
    out["bill_wt_139"] = np.ceil(np.maximum(out["wt_imp"], out["dim_wt_139"])).clip(lower=1, upper=150)
    out["net_rate_139"] = [
        v3.lookup_rate(rate_tables, sv, w, z) for sv, w, z in zip(out["Ship Via"], out["bill_wt_139"], out["zone"])
    ]
    out["net_rate_139"] = out["net_rate_139"].fillna(out["net_rate"])
    out["rate_139_minus_194"] = out["net_rate_139"] - out["net_rate"]

    # HUD-USPS Business vs Residential ratios
    if hud_df is not None:
        out["hud_res_ratio"] = out["zip5"].map(hud_df["hud_res_ratio"]).fillna(hud_df["hud_res_ratio"].median())
        out["hud_bus_ratio"] = out["zip5"].map(hud_df["hud_bus_ratio"]).fillna(hud_df["hud_bus_ratio"].median())
        out["hud_bus_to_res"] = out["zip5"].map(hud_df["hud_bus_to_res"]).fillna(hud_df["hud_bus_to_res"].median())
    else:
        out["hud_res_ratio"] = -1.0
        out["hud_bus_ratio"] = -1.0
        out["hud_bus_to_res"] = -1.0

    extra_cols = [
        "void_ratio", "item_box_len_diff", "aspect_ratio", "is_square_cross_sec", "surface_area",
        "dim_wt_139", "bill_wt_139", "net_rate_139", "rate_139_minus_194",
        "hud_res_ratio", "hud_bus_ratio", "hud_bus_to_res",
    ]
    return out, extra_cols


# =============================================================================
# 2. PIVOT A: TWO-STAGE DISCRETE BILLING-REGIME CLASSIFIER (~60 SECONDS!)
# =============================================================================
def assign_discrete_regime(df: pd.DataFrame) -> np.ndarray:
    """
    Map each training shipment to FedEx's 6 real discrete billing regimes:
      0: Multiweight (< $8.00)
      1: Ground Min / No-AHS ($8.00 - $9.50)
      2: Exact XPEL (|Actual - xpel_est| <= $0.60)
      3: XPEL + DAS (Actual - xpel_est in ($0.60, $3.40])
      4: XPEL + Residential (Actual - xpel_est in ($3.40, $7.00])
      5: Continuous / Other (multi-box, AHS, Hazmat, Express non-exact)
    """
    y = df["Actual Shipping cost (FedEx)"].values
    xe = df["xpel_est"].values
    diff = y - xe
    single = df["xpel_in_single_v3"].values == 1

    cls = np.full(len(df), 5, dtype=int)
    cls[single & (diff > 3.40) & (diff <= 7.00)] = 4
    cls[single & (diff > 0.60) & (diff <= 3.40)] = 3
    cls[single & (np.abs(diff) <= 0.60)] = 2
    cls[(df["is_ground"].values == 1) & (y >= 8.00) & (y <= 9.50) & (cls == 5)] = 1
    cls[y < 8.00] = 0
    return cls


def bayes_discrete_mape_decision(probs: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Exact Bayes-optimal MAPE decision over K discrete candidate dollar values per row."""
    # probs: (N, K), values: (N, K)
    order = np.argsort(values, axis=1)
    v_s = np.take_along_axis(np.maximum(values, 0.80), order, axis=1)
    p_s = np.take_along_axis(probs, order, axis=1)
    w = p_s / v_s
    cw = np.cumsum(w, axis=1)
    idx = np.argmax(cw >= 0.5 * cw[:, -1:], axis=1)
    return v_s[np.arange(len(v_s)), idx]


def run_discrete_classifier_pivot(
    tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    import lightgbm as lgb

    X_all = tr_df[feat_cols].fillna(-999.0).values.astype(float)
    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = assign_discrete_regime(tr_df)
    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * np.where(y_raw < 4.0, 0.30, 1.0)

    X_ev = ev_df[feat_cols].fillna(-999.0).values.astype(float)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)

    fold_ids = np.arange(len(tr_df)) % n_folds
    prob_accum = np.zeros((len(ev_df), 6), dtype=float)
    cont_log_accum = np.zeros(len(ev_df), dtype=float)

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        # Stage 1: 6-Class FedEx Billing-Regime Classifier (safe when rare Class 0 is absent in a fold)
        present_cls = np.unique(y_cls[tr_m])
        va_valid = va_m & np.isin(y_cls, present_cls)
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(present_cls), n_estimators=800, learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=30, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1,
            random_state=seed + 13 * f, verbose=-1,
        )
        clf.fit(
            X_all[tr_m], y_cls[tr_m],
            eval_set=[(X_all[va_valid], y_cls[va_valid])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_fold = clf.predict_proba(X_ev)
        for j, c_id in enumerate(clf.classes_):
            prob_accum[:, int(c_id)] += p_fold[:, j] / n_folds

        # Stage 2: Continuous Regressor for Class 5 (Other/Multi-box/AHS)
        reg = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1000, learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=35, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1,
            random_state=seed + 101 + 13 * f, verbose=-1,
        )
        reg.fit(
            X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
            eval_set=[(X_all[va_m], y_log_all[va_m])],
            eval_sample_weight=[w_asym[va_m]],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        cont_log_accum += np.clip(reg.predict(X_ev), -1.8, 1.8) / n_folds

    cont_pred = np.clip(anc_ev * np.exp(cont_log_accum), 1.0, None)
    xe = ev_df["xpel_est"].values
    # Exact dollar value of each of the 6 discrete FedEx billing regimes:
    # Class 0 (Multiweight): ~ $0.55 * wt_imp clipped to [$2.20, $6.80]
    mw_val = np.clip(0.55 * ev_df["wt_imp"].values, 2.20, 6.80)
    cand_vals = np.column_stack([
        mw_val,                                 # 0: Multiweight
        np.full(len(ev_df), 8.70),              # 1: Ground Min / No-AHS
        np.clip(xe, 1.0, None),                 # 2: Exact XPEL
        np.clip(xe + 1.65, 1.0, None),          # 3: XPEL + DAS
        np.clip(xe + 4.85, 1.0, None),          # 4: XPEL + Residential
        cont_pred,                              # 5: Continuous / Other
    ])
    return bayes_discrete_mape_decision(prob_accum, cand_vals)


# =============================================================================
# 3. PIVOT B: AUTOGLUON MULTI-FAMILY STACK (NN_TORCH + FASTAI + RF + XT + GBDT)
# =============================================================================
def run_autogluon_pivot(
    tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], time_limit: int = 300
) -> np.ndarray:
    from autogluon.tabular import TabularPredictor

    cat_cols = ["Shipped From Location", "Ship Via", "zip5", "zip3", "state", "Item", "item_prefix", "itm_cat"]
    use_cols = feat_cols + cat_cols
    ag_tr = tr_df[use_cols].copy()
    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    anc_tr = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    # Train in log-ratio space with MAE (= exact first-order MAPE, removes MSE upward bias!)
    ag_tr["log_ratio_target"] = np.log(np.clip(y_raw / anc_tr, 0.15, 5.50))
    ag_ev = ev_df[use_cols].copy()
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)

    predictor = TabularPredictor(
        label="log_ratio_target",
        problem_type="regression",
        eval_metric="mean_absolute_error",
        path="AutogluonModels/xyz_log_mae_stack",
        verbosity=2,
    ).fit(
        train_data=ag_tr,
        presets="high_quality",
        time_limit=time_limit,
        dynamic_stacking=False,   # Skip 107s DyStack stall!
        num_bag_folds=5,
        num_stack_levels=1,
    )
    print("\n=== AutoGluon Multi-Family Leaderboard (Log-Ratio MAE) ===")
    print(predictor.leaderboard(silent=True)[["model", "score_val", "fit_time"]].head(12).to_string())
    log_pred = np.clip(predictor.predict(ag_ev).values.astype(float), -1.8, 1.8)
    return np.clip(anc_ev * np.exp(log_pred), 0.80, None)


# =============================================================================
# 4. MAIN RUNNER
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Fast Multi-Lane Pivot Pipeline for XYZ Shipping MAPE")
    parser.add_argument("--mode", choices=["classifier", "autogluon"], default="classifier")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_pivot.csv"))
    parser.add_argument("--blend-with", type=Path, default=None, help="Optional existing CSV (e.g. submission_v6.csv) for cross-family blend")
    parser.add_argument("--time-limit", type=int, default=300, help="AutoGluon time limit in seconds")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    t0 = time.time()
    print(f"=== Loading Raw & External Data ({args.mode} pivot) ===")
    df = pd.read_excel(args.data_dir / "XYZ_Student.xlsx", dtype={"Tracking Numbers": str, "Shipped to Zip Code": str})
    df = df[~((df["tt"] == "Train") & (df["Ship Via"].isin(["FedEx Freight", "FedEx 2Day AM"])))].reset_index(drop=True)
    zdf = pd.read_csv(args.data_dir / "zip.csv", dtype={"Zip": str})
    sa_z3, sa_z5 = v3.parse_fedex_zone_pdf(args.data_dir / "78000-78299.pdf")
    rates_raw = v3.load_courtesy_net_rates_df(args.data_dir, cache_dir)
    rate_tables = v3.parse_all_rate_tables(rates_raw)

    ext_files = v3.try_fetch_external_data(external_dir, allow_download=not args.no_download)
    ful_z3, ful_z5 = v3.parse_fedex_zone_pdf(ext_files["fullerton_zone_92600_92899.pdf"]) if "fullerton_zone_92600_92899.pdf" in ext_files else ({}, {})
    das_zips, ext_das_zips = v3.parse_das_pdf_clean(ext_files["das_2019_us.pdf"]) if "das_2019_us.pdf" in ext_files else (set(), set())
    uz_df = v5.try_fetch_uszips(external_dir, allow_download=not args.no_download)
    hud_df = try_fetch_hud_usps(external_dir, allow_download=not args.no_download)
    if hud_df is not None:
        print(f"[External] Loaded HUD-USPS RES_RATIO/BUS_RATIO for {len(hud_df):,} ZIPs")

    feat_df = v3.build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips)
    feat_df = v6.add_item_category(feat_df)
    feat_df, pkg_cols = add_packaging_and_hud_features(feat_df, rate_tables, hud_df)

    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    if args.mode == "classifier":
        # Quick Holdout 1 & Holdout 2 check (~45s total!)
        for lbl, cutoff in [("Holdout 1 (ID 9,601-12,000)", 9600), ("Holdout 2 (ID 10,801-12,000)", 10800)]:
            tr_s, va_s, fcols = v5.add_v5_features_and_oof_te(
                feat_df,
                train_full[train_full["ID"] <= cutoff].reset_index(drop=True),
                train_full[train_full["ID"] > cutoff].reset_index(drop=True),
                uz_df=uz_df,
            )
            fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
            p_va = run_discrete_classifier_pivot(tr_s, va_s, fcols, n_folds=5)
            y_va = va_s["Actual Shipping cost (FedEx)"].values
            print(f"  >>> {lbl}: Discrete-Regime Classifier MAPE = {v3.mape(y_va, p_va):.2f}% (Normal: {v3.mape(y_va[y_va>=8], p_va[y_va>=8]):.2f}%)")

        tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
        fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
        test_pred = run_discrete_classifier_pivot(tr_all, te_all, fcols, n_folds=5)
    else:
        tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
        fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
        test_pred = run_autogluon_pivot(tr_all, te_all, fcols, time_limit=args.time_limit)

    sub = pd.DataFrame({
        "Tracking Numbers": test_full["Tracking Numbers"].astype(str).str.strip(),
        "Predicted Shipping Charge": np.round(np.clip(test_pred, 0.01, None), 2),
    })
    assert list(sub.columns) == ["Tracking Numbers", "Predicted Shipping Charge"]
    assert len(sub) == 2807 and sub["Tracking Numbers"].nunique() == 2807
    assert not sub["Tracking Numbers"].str.contains(r"[eE\+\.]", regex=True).any()
    assert sub["Predicted Shipping Charge"].notna().all() and (sub["Predicted Shipping Charge"] >= 0).all()

    sub.to_csv(args.output_csv, index=False, float_format="%.2f")
    print(f"\nSaved {args.output_csv} in {time.time() - t0:.1f}s")
    print(sub.describe().to_string())

    if args.blend_with and args.blend_with.exists():
        other = pd.read_csv(args.blend_with, dtype={"Tracking Numbers": str})
        m = sub.merge(other, on="Tracking Numbers", suffixes=("_pivot", "_base"))
        blend_pred = np.sqrt(m["Predicted Shipping Charge_pivot"] * m["Predicted Shipping Charge_base"])
        blend_sub = pd.DataFrame({
            "Tracking Numbers": m["Tracking Numbers"],
            "Predicted Shipping Charge": np.round(blend_pred, 2),
        })
        blend_path = args.output_csv.with_name(args.output_csv.stem + "_blend.csv")
        blend_sub.to_csv(blend_path, index=False, float_format="%.2f")
        print(f"Saved 50/50 cross-family geometric blend to: {blend_path}")


if __name__ == "__main__":
    main()