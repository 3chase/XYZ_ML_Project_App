"""
XYZ Shipping Cost Prediction Pipeline v8
(Two-Branch Specialist Discrete Billing Classifier: Single-Box + Dedicated Multi-Box Specialist)
================================================================================================
Why v8 (building directly on our 17.7083% Test personal best `submission_pivot_cls.csv`):
  Row-by-row X-ray of `submission_pivot_cls.csv` (17.71%) vs `submission_v6.csv` (18.16%)
  proved that snapping to exact FedEx discrete billing prices (465 rows -> $8.70, 1,380 ->
  exact xpel_est, 182 -> xpel+$4.85, 37 -> xpel+$1.65) drove a -0.45% Test jump in 85s.

  HOWEVER, on the 36.1% of Test rows that are MULTI-BOX (`xpel_in_single_v3 == 0`, 1,012 rows),
  v1's single classifier only had `$8.70` or one generic regressor polluted by single-box splits!

  v8 splits the problem into TWO clean, fast, dedicated specialists (~2 min total runtime):
    - BRANCH A (Single-Box Specialist, `xpel_in_single_v3 == 1`, 64% of Test):
        Our proven 6-class discrete classifier (`Multiweight`, `$8.70`, `Exact XPEL`,
        `XPEL + DAS`, `XPEL + Res`, `Continuous`), upgraded with:
          * Fast 2-family ensemble (`LGBMClassifier` + `CatBoostClassifier` on 6 clean classes)
          * Data-driven empirical surcharge offsets (calibrated per service from Train)
    - BRANCH B (Dedicated Multi-Box Specialist, `xpel_in_single_v3 == 0`, 36% of Test):
        Trained EXCLUSIVELY on multi-box rows (zero single-box dilution!) with 6 real
        multi-box FedEx outcomes:
          0: Ground Min / No-AHS ($8.70)
          1: Pure Commercial Net-Rate (`net_rate * fuel`, NO AHS!)
          2: Commercial + AHS (`phys_v3`)
          3: Residential (`phys_v3_res`)
          4: Exact Multi-Box Integer Divisor (`xpel_est / k_int`, e.g. $47/2 = $23.50!)
          5: Dedicated Multi-Box Asymmetric-MAPE Regressor (LGBM + CatBoost)

Usage:
    python train_and_predict_v8_specialist.py --data-dir data/raw --output-csv submission_v8.csv --blend-with submission_pivot_cls.csv
"""

import argparse
import os
import time
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

import train_and_predict_v3 as v3
import train_and_predict_v5 as v5
import train_and_predict_v6 as v6
import train_and_predict_pivots as piv

warnings.filterwarnings("ignore")


# =============================================================================
# 1. BRANCH A: SINGLE-BOX 6-CLASS SPECIALIST (`xpel_in_single_v3 == 1`)
# =============================================================================
def assign_single_box_classes(df: pd.DataFrame) -> np.ndarray:
    y = df["Actual Shipping cost (FedEx)"].values
    xe = df["xpel_est"].values
    diff = y - xe
    is_g = df["is_ground"].values == 1

    cls = np.full(len(df), 5, dtype=int)
    cls[(diff > 3.40) & (diff <= 7.00)] = 4             # XPEL + Residential
    cls[(diff > 0.60) & (diff <= 3.40)] = 3             # XPEL + DAS
    cls[np.abs(diff) <= 0.60] = 2                       # Exact XPEL
    cls[is_g & (y >= 8.00) & (y <= 9.50) & (cls == 5)] = 1  # Ground Min $8.70
    cls[y < 8.00] = 0                                   # Multiweight <$8
    return cls


def fit_predict_single_branch(
    tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    import lightgbm as lgb

    X_all = tr_df[feat_cols].fillna(-999.0).values.astype(float)
    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = assign_single_box_classes(tr_df)
    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * np.where(y_raw < 4.0, 0.30, 1.0)

    X_ev = ev_df[feat_cols].fillna(-999.0).values.astype(float)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)

    # Calibrate exact DAS & Residential offsets from training data (ground vs express)
    diff_tr = y_raw - tr_df["xpel_est"].values
    das_off_g = float(np.median(diff_tr[(y_cls == 3) & (tr_df["is_ground"].values == 1)])) if np.any((y_cls == 3) & (tr_df["is_ground"].values == 1)) else 1.65
    das_off_e = float(np.median(diff_tr[(y_cls == 3) & (tr_df["is_ground"].values == 0)])) if np.any((y_cls == 3) & (tr_df["is_ground"].values == 0)) else 1.95
    res_off_g = float(np.median(diff_tr[(y_cls == 4) & (tr_df["is_ground"].values == 1)])) if np.any((y_cls == 4) & (tr_df["is_ground"].values == 1)) else 4.85
    res_off_e = float(np.median(diff_tr[(y_cls == 4) & (tr_df["is_ground"].values == 0)])) if np.any((y_cls == 4) & (tr_df["is_ground"].values == 0)) else 4.95

    fold_ids = np.arange(len(tr_df)) % n_folds
    prob_accum = np.zeros((len(ev_df), 6), dtype=float)
    cont_log_accum = np.zeros(len(ev_df), dtype=float)

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        present_cls = np.unique(y_cls[tr_m])
        va_valid = va_m & np.isin(y_cls, present_cls)

        # Classifier 1: LightGBM
        clf_l = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(present_cls), n_estimators=900, learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=25, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1,
            random_state=seed + 13 * f, verbose=-1,
        )
        clf_l.fit(
            X_all[tr_m], y_cls[tr_m],
            eval_set=[(X_all[va_valid], y_cls[va_valid])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_l = clf_l.predict_proba(X_ev)
        fold_p = np.zeros((len(ev_df), 6), dtype=float)
        for j, cid in enumerate(clf_l.classes_):
            fold_p[:, int(cid)] += 0.60 * p_l[:, j]
        w_sum = 0.60

        # Classifier 2: Fast CatBoost MultiClass (numericals only -> blazing fast ~3s/fold!)
        try:
            from catboost import CatBoostClassifier
            clf_c = CatBoostClassifier(
                loss_function="MultiClass", iterations=800, learning_rate=0.05,
                depth=6, l2_leaf_reg=6.0, thread_count=-1, random_seed=seed + 13 * f, verbose=0,
            )
            clf_c.fit(X_all[tr_m], y_cls[tr_m], eval_set=(X_all[va_valid], y_cls[va_valid]), early_stopping_rounds=50)
            p_c = clf_c.predict_proba(X_ev)
            for j, cid in enumerate(clf_c.classes_):
                fold_p[:, int(cid)] += 0.40 * p_c[:, j]
            w_sum += 0.40
        except ImportError:
            pass

        prob_accum += (fold_p / w_sum) / n_folds

        # Continuous regressor for Class 5
        reg = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1000, learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=30, subsample=0.8,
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
    is_g_ev = ev_df["is_ground"].values == 1
    das_off = np.where(is_g_ev, das_off_g, das_off_e)
    res_off = np.where(is_g_ev, res_off_g, res_off_e)
    mw_val = np.clip(0.50 * ev_df["wt_imp"].values, 2.00, 6.50)

    cand_vals = np.column_stack([
        mw_val,                                 # 0: Multiweight
        np.full(len(ev_df), 8.70),              # 1: Ground Min $8.70
        np.clip(xe, 1.0, None),                 # 2: Exact XPEL
        np.clip(xe + das_off, 1.0, None),       # 3: XPEL + Calibrated DAS
        np.clip(xe + res_off, 1.0, None),       # 4: XPEL + Calibrated Residential
        cont_pred,                              # 5: Continuous
    ])
    return piv.bayes_discrete_mape_decision(prob_accum, cand_vals)


# =============================================================================
# 2. BRANCH B: DEDICATED MULTI-BOX 6-CLASS SPECIALIST (`xpel_in_single_v3 == 0`)
# =============================================================================
def assign_multibox_classes(df: pd.DataFrame) -> np.ndarray:
    """
    6 real FedEx billing outcomes specifically for multi-box / high-XPEL shipments:
      0: Ground Min / No-AHS ($8.00 - $9.45) -> $8.70
      1: Pure Commercial Net-Rate (NO AHS)   -> net_rate * fuel
      2: Commercial + AHS (`phys_v3`)        -> phys_v3
      3: Residential (`phys_v3_res`)         -> phys_v3_res
      4: Exact Multi-Box Integer Divisor     -> xpel_est / k_int
      5: Dedicated Multi-Box Continuous Regressor
    """
    y = df["Actual Shipping cost (FedEx)"].values
    is_g = df["is_ground"].values == 1
    fuel = np.where(is_g, 1.015, 1.035)
    c1_val = df["net_rate"].values * fuel
    c2_val = df["phys_v3"].values
    c3_val = df["phys_v3_res"].values
    c4_val = df["xpel_div_k_v3"].values

    cls = np.full(len(df), 5, dtype=int)
    # Assign to closest exact FedEx billing anchor if within 6% relative error
    errs = np.column_stack([
        np.where(is_g, np.abs(y - 8.70) / np.maximum(y, 1.0), 9.9),
        np.abs(y - c1_val) / np.maximum(y, 1.0),
        np.abs(y - c2_val) / np.maximum(y, 1.0),
        np.abs(y - c3_val) / np.maximum(y, 1.0),
        np.abs(y - c4_val) / np.maximum(y, 1.0),
    ])
    best_k = np.argmin(errs, axis=1)
    best_e = errs[np.arange(len(df)), best_k]
    cls[best_e <= 0.06] = best_k[best_e <= 0.06]
    return cls


def fit_predict_multibox_branch(
    tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    import lightgbm as lgb

    # Train EXCLUSIVELY on multi-box rows (`xpel_in_single_v3 == 0`) — zero single-box dilution!
    tr_mb = tr_df[tr_df["xpel_in_single_v3"] == 0].reset_index(drop=True)
    X_all = tr_mb[feat_cols].fillna(-999.0).values.astype(float)
    y_raw = tr_mb["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = assign_multibox_classes(tr_mb)
    anc_all = np.maximum(tr_mb["phys_v3"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * np.where(y_raw < 4.0, 0.30, 1.0)

    X_ev = ev_df[feat_cols].fillna(-999.0).values.astype(float)
    anc_ev = np.maximum(ev_df["phys_v3"].values.astype(float), 1.0)

    fold_ids = np.arange(len(tr_mb)) % n_folds
    prob_accum = np.zeros((len(ev_df), 6), dtype=float)
    cont_log_accum = np.zeros(len(ev_df), dtype=float)

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        present_cls = np.unique(y_cls[tr_m])
        va_valid = va_m & np.isin(y_cls, present_cls)

        clf_l = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(present_cls), n_estimators=800, learning_rate=0.03,
            num_leaves=31, max_depth=5, min_child_samples=25, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1,
            random_state=seed + 17 * f, verbose=-1,
        )
        clf_l.fit(
            X_all[tr_m], y_cls[tr_m],
            eval_set=[(X_all[va_valid], y_cls[va_valid])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_l = clf_l.predict_proba(X_ev)
        fold_p = np.zeros((len(ev_df), 6), dtype=float)
        for j, cid in enumerate(clf_l.classes_):
            fold_p[:, int(cid)] += 0.55 * p_l[:, j]
        w_sum = 0.55

        try:
            from catboost import CatBoostClassifier
            clf_c = CatBoostClassifier(
                loss_function="MultiClass", iterations=800, learning_rate=0.05,
                depth=5, l2_leaf_reg=6.0, thread_count=-1, random_seed=seed + 17 * f, verbose=0,
            )
            clf_c.fit(X_all[tr_m], y_cls[tr_m], eval_set=(X_all[va_valid], y_cls[va_valid]), early_stopping_rounds=50)
            p_c = clf_c.predict_proba(X_ev)
            for j, cid in enumerate(clf_c.classes_):
                fold_p[:, int(cid)] += 0.45 * p_c[:, j]
            w_sum += 0.45
        except ImportError:
            pass

        prob_accum += (fold_p / w_sum) / n_folds

        # Dedicated Multi-Box Continuous Regressor (LGBM + CatBoost Asymmetric MAPE!)
        reg_l = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1000, learning_rate=0.025,
            num_leaves=31, max_depth=5, min_child_samples=25, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, n_jobs=-1,
            random_state=seed + 201 + 17 * f, verbose=-1,
        )
        reg_l.fit(
            X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
            eval_set=[(X_all[va_m], y_log_all[va_m])],
            eval_sample_weight=[w_asym[va_m]],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        lp = np.clip(reg_l.predict(X_ev), -1.8, 1.8)
        try:
            from catboost import CatBoostRegressor
            reg_c = CatBoostRegressor(
                loss_function="MAE", iterations=1000, learning_rate=0.035,
                depth=5, l2_leaf_reg=8.0, thread_count=-1, random_seed=seed + 201 + 17 * f, verbose=0,
            )
            reg_c.fit(X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m], eval_set=(X_all[va_m], y_log_all[va_m]), early_stopping_rounds=50)
            lp = 0.55 * lp + 0.45 * np.clip(reg_c.predict(X_ev), -1.8, 1.8)
        except ImportError:
            pass
        cont_log_accum += lp / n_folds

    cont_pred = np.clip(anc_ev * np.exp(cont_log_accum), 1.0, None)
    fuel = np.where(ev_df["is_ground"].values == 1, 1.015, 1.035)
    cand_vals = np.column_stack([
        np.full(len(ev_df), 8.70),                             # 0: Ground Min / No-AHS
        np.clip(ev_df["net_rate"].values * fuel, 1.0, None),   # 1: Pure Commercial Net-Rate
        np.clip(ev_df["phys_v3"].values, 1.0, None),           # 2: Commercial + AHS
        np.clip(ev_df["phys_v3_res"].values, 1.0, None),       # 3: Residential
        np.clip(ev_df["xpel_div_k_v3"].values, 1.0, None),     # 4: Exact Multi-Box xpel/k
        cont_pred,                                             # 5: Dedicated Multi-Box Regressor
    ])
    return piv.bayes_discrete_mape_decision(prob_accum, cand_vals)


def run_two_branch_specialist(
    tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    ev_single_mask = ev_df["xpel_in_single_v3"].values == 1
    preds = np.zeros(len(ev_df), dtype=float)

    # Branch A: Single-Box rows (trained on ALL rows for broad coverage, specialized on single-box)
    if np.any(ev_single_mask):
        preds[ev_single_mask] = fit_predict_single_branch(
            tr_df[tr_df["xpel_in_single_v3"] == 1].reset_index(drop=True),
            ev_df[ev_single_mask].reset_index(drop=True),
            feat_cols, n_folds=n_folds, seed=seed,
        )
    # Branch B: Multi-Box rows (trained EXCLUSIVELY on multi-box rows!)
    if np.any(~ev_single_mask):
        preds[~ev_single_mask] = fit_predict_multibox_branch(
            tr_df,
            ev_df[~ev_single_mask].reset_index(drop=True),
            feat_cols, n_folds=n_folds, seed=seed,
        )
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v8.csv"))
    parser.add_argument("--blend-with", type=Path, default=Path("submission_pivot_cls.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    t0 = time.time()
    print("=== Loading Raw & External Data (v8 Two-Branch Specialist Classifier) ===")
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
    hud_df = piv.try_fetch_hud_usps(external_dir, allow_download=not args.no_download)
    if hud_df is not None:
        print(f"[External] Loaded HUD-USPS RES_RATIO/BUS_RATIO for {len(hud_df):,} ZIPs")

    feat_df = v3.build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips)
    feat_df = v6.add_item_category(feat_df)
    feat_df, pkg_cols = piv.add_packaging_and_hud_features(feat_df, rate_tables, hud_df)

    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    # Strict Temporal Holdouts 1 & 2 (broken down by Single-Box vs Multi-Box!)
    for lbl, cutoff in [("Holdout 1 (ID 9,601-12,000)", 9600), ("Holdout 2 (ID 10,801-12,000)", 10800)]:
        tr_s, va_s, fcols = v5.add_v5_features_and_oof_te(
            feat_df,
            train_full[train_full["ID"] <= cutoff].reset_index(drop=True),
            train_full[train_full["ID"] > cutoff].reset_index(drop=True),
            uz_df=uz_df,
        )
        fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
        p_va = run_two_branch_specialist(tr_s, va_s, fcols, n_folds=args.folds)
        y_va = va_s["Actual Shipping cost (FedEx)"].values
        sb = va_s["xpel_in_single_v3"].values == 1
        print(f"\n=== {lbl} ===")
        print(f"  Single-Box Specialist MAPE (n={sb.sum():4d}): {v3.mape(y_va[sb], p_va[sb]):.2f}%")
        print(f"  Multi-Box  Specialist MAPE (n={(~sb).sum():4d}): {v3.mape(y_va[~sb], p_va[~sb]):.2f}%")
        print(f"  >>> V8 TWO-BRANCH OVERALL MAPE:         {v3.mape(y_va, p_va):.2f}% (Normal: {v3.mape(y_va[y_va>=8], p_va[y_va>=8]):.2f}%)")

    # Final Production Fit on all Train -> Test
    print(f"\n=== Training Final v8 Two-Branch Specialist on All {len(train_full):,} Train Rows ===")
    tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
    test_pred = run_two_branch_specialist(tr_all, te_all, fcols, n_folds=args.folds)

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
        m = sub.merge(other, on="Tracking Numbers", suffixes=("_v8", "_prev"))
        blend_p = np.sqrt(m["Predicted Shipping Charge_v8"] * m["Predicted Shipping Charge_prev"])
        b_path = args.output_csv.with_name(args.output_csv.stem + "_blend.csv")
        pd.DataFrame({"Tracking Numbers": m["Tracking Numbers"], "Predicted Shipping Charge": np.round(blend_p, 2)}).to_csv(
            b_path, index=False, float_format="%.2f"
        )
        print(f"Saved 50/50 geometric blend with {args.blend_with.name} to: {b_path}")


if __name__ == "__main__":
    main()