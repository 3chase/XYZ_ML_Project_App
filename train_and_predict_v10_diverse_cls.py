"""
XYZ Shipping Cost Prediction Pipeline v10
(Non-LGBM/CatBoost Diverse Discrete Classifier: XGBoost + ExtraTrees + Neural MLP + 4-Way Super-Blend)
======================================================================================================
Built to push `submission_v9_superblend.csv` (17.5159%, 87.4th percentile / 175 submissions)
over the 90th percentile (100-point tier) with ~90 seconds runtime!

Why v10 adds MAXIMUM ensemble diversity to v9 + v8 + pivot_cls:
  - All 3 models in our 17.5159% super-blend (`v9`, `v8`, `pivot_cls`) used LightGBM + CatBoost.
  - v10 trains a Two-Branch Discrete Billing-Regime Classifier using **100% DIFFERENT model families**:
      1. `XGBClassifier` (depthwise histogram gradient boosting)
      2. `ExtraTreesClassifier` (randomized bagged non-boosted trees — dominated AutoGluon!)
      3. `MLPClassifier` (standardized 2-layer Neural Network — smooth non-tree decision boundaries!)
    plus `XGBRegressor` (exact L1 log-ratio with asymmetric `anchor/y` weights) for the continuous tail.
  - Combines all 4 discrete-regime models into:
      * `submission_v10_superblend.csv` (4-way geometric blend + clean exact-price snap within $0.18 of $8.70 or xpel_est)
      * `submission_v10_wmedian.csv` (exact row-wise 1/y-weighted median across v10, v9, v8, pivot_cls — preserves exact discrete snaps without blurring!)

Usage:
    python train_and_predict_v10_diverse_cls.py --data-dir data/raw --output-csv submission_v10.csv
"""

import argparse
import os
import time
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import train_and_predict_v3 as v3
import train_and_predict_v5 as v5
import train_and_predict_v6 as v6
import train_and_predict_pivots as piv
import train_and_predict_v8_specialist as v8
import train_and_predict_v9_specialist as v9

warnings.filterwarnings("ignore")


def _fit_diverse_3family_clf(X_tr, y_tr, X_va, y_va, X_ev, n_classes_total: int, seed: int):
    """Train XGBoost + ExtraTrees + Neural MLP classifiers and return blended (N, n_classes_total) probs."""
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import RobustScaler

    present_cls = np.unique(y_tr)
    n_c = len(present_cls)
    va_valid = np.isin(y_va, present_cls)
    cls_to_idx = {int(c): i for i, c in enumerate(present_cls)}
    y_tr_i = np.array([cls_to_idx[int(c)] for c in y_tr])
    y_va_i = np.array([cls_to_idx[int(c)] for c in y_va[va_valid]])

    probs = np.zeros((len(X_ev), n_classes_total), dtype=float)

    # 1. XGBoost MultiClass (50%)
    clf_xgb = xgb.XGBClassifier(
        objective="multi:softprob", num_class=n_c, n_estimators=700, learning_rate=0.035,
        max_depth=5, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
        random_state=seed, early_stopping_rounds=45,
    )
    clf_xgb.fit(X_tr, y_tr_i, eval_set=[(X_va[va_valid], y_va_i)], verbose=False)
    p_x = clf_xgb.predict_proba(X_ev)
    for j, cid in enumerate(present_cls):
        probs[:, int(cid)] += 0.50 * p_x[:, j]

    # 2. ExtraTreesClassifier (30% — bagged randomized trees, fast!)
    clf_et = ExtraTreesClassifier(
        n_estimators=250, max_depth=16, min_samples_leaf=8, max_features="sqrt",
        n_jobs=-1, random_state=seed,
    )
    clf_et.fit(X_tr, y_tr_i)
    p_et = clf_et.predict_proba(X_ev)
    for j, cid in enumerate(present_cls):
        probs[:, int(cid)] += 0.30 * p_et[:, j]

    # 3. Neural Network MLPClassifier (20% — smooth non-tree boundaries!)
    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -8.0, 8.0)
    X_ev_s = np.clip(scaler.transform(X_ev), -8.0, 8.0)
    clf_mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-2,
        batch_size=256, learning_rate_init=1e-3, max_iter=60,
        early_stopping=True, validation_fraction=0.12, n_iter_no_change=8,
        random_state=seed,
    )
    clf_mlp.fit(X_tr_s, y_tr_i)
    p_m = clf_mlp.predict_proba(X_ev_s)
    for j, cid in enumerate(present_cls):
        probs[:, int(cid)] += 0.20 * p_m[:, j]

    return probs


def fit_branch_a_v10(tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], n_folds: int = 5, seed: int = 42):
    import xgboost as xgb

    X_all = tr_df[feat_cols].fillna(0.0).values.astype(float)
    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = v8.assign_single_box_classes(tr_df)
    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * np.where(y_raw < 4.0, 0.30, 1.0)
    X_ev = ev_df[feat_cols].fillna(0.0).values.astype(float)

    diff_tr = y_raw - tr_df["xpel_est"].values
    is_g = tr_df["is_ground"].values == 1
    das_off_g = float(np.median(diff_tr[(y_cls == 3) & is_g])) if np.any((y_cls == 3) & is_g) else 1.65
    das_off_e = float(np.median(diff_tr[(y_cls == 3) & (~is_g)])) if np.any((y_cls == 3) & (~is_g)) else 1.95
    res_off_g = float(np.median(diff_tr[(y_cls == 4) & is_g])) if np.any((y_cls == 4) & is_g) else 4.85
    res_off_e = float(np.median(diff_tr[(y_cls == 4) & (~is_g)])) if np.any((y_cls == 4) & (~is_g)) else 4.95

    fold_ids = np.arange(len(tr_df)) % n_folds
    prob_accum = np.zeros((len(ev_df), 6), dtype=float)
    cont_log_accum = np.zeros(len(ev_df), dtype=float)

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        prob_accum += _fit_diverse_3family_clf(
            X_all[tr_m], y_cls[tr_m], X_all[va_m], y_cls[va_m], X_ev, 6, seed=seed + 13 * f
        ) / n_folds

        reg = xgb.XGBRegressor(
            objective="reg:absoluteerror", n_estimators=900, learning_rate=0.03,
            max_depth=5, min_child_weight=30, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
            random_state=seed + 101 + 13 * f, early_stopping_rounds=50,
        )
        reg.fit(X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_all[va_m], y_log_all[va_m])], verbose=False)
        cont_log_accum += np.clip(reg.predict(X_ev), -1.8, 1.8) / n_folds

    xe = ev_df["xpel_est"].values
    is_g_ev = ev_df["is_ground"].values == 1
    das_off = np.where(is_g_ev, das_off_g, das_off_e)
    res_off = np.where(is_g_ev, res_off_g, res_off_e)
    cand_vals = np.column_stack([
        np.clip(0.50 * ev_df["wt_imp"].values, 2.00, 6.50),
        np.full(len(ev_df), 8.70),
        np.clip(xe, 1.0, None),
        np.clip(xe + das_off, 1.0, None),
        np.clip(xe + res_off, 1.0, None),
        np.clip(anc_ev * np.exp(cont_log_accum), 1.0, None),
    ])
    return piv.bayes_discrete_mape_decision(prob_accum, cand_vals)


def fit_branch_b_v10(tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], n_folds: int = 5, seed: int = 42):
    import xgboost as xgb

    tr_mb = tr_df[tr_df["xpel_in_single_v3"] == 0].reset_index(drop=True)
    X_all = tr_mb[feat_cols].fillna(0.0).values.astype(float)
    y_raw = tr_mb["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = v9.assign_multibox_classes_v9(tr_mb)
    anc_all = np.maximum(tr_mb["xpel_plus_zip_surch"].values.astype(float), 1.0)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * np.where(y_raw < 4.0, 0.30, 1.0)
    X_ev = ev_df[feat_cols].fillna(0.0).values.astype(float)

    fold_ids = np.arange(len(tr_mb)) % n_folds
    prob_accum = np.zeros((len(ev_df), 7), dtype=float)
    cont_log_accum = np.zeros(len(ev_df), dtype=float)

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        prob_accum += _fit_diverse_3family_clf(
            X_all[tr_m], y_cls[tr_m], X_all[va_m], y_cls[va_m], X_ev, 7, seed=seed + 17 * f
        ) / n_folds

        reg = xgb.XGBRegressor(
            objective="reg:absoluteerror", n_estimators=900, learning_rate=0.025,
            max_depth=5, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
            random_state=seed + 201 + 17 * f, early_stopping_rounds=50,
        )
        reg.fit(X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_all[va_m], y_log_all[va_m])], verbose=False)
        cont_log_accum += np.clip(reg.predict(X_ev), -1.8, 1.8) / n_folds

    fuel = np.where(ev_df["is_ground"].values == 1, 1.015, 1.035)
    z_surch = np.clip(ev_df["te3_zip5_s_med_diff"].values, 0.0, 12.0)
    cand_vals = np.column_stack([
        np.full(len(ev_df), 8.70),
        np.clip(ev_df["net_rate"].values * fuel, 1.0, None),
        np.clip(ev_df["phys_v3"].values, 1.0, None),
        np.clip(ev_df["phys_v3"].values + z_surch, 1.0, None),
        np.clip(ev_df["phys_v3_res"].values, 1.0, None),
        np.clip(ev_df["xpel_div_k_v3"].values, 1.0, None),
        np.clip(anc_ev * np.exp(cont_log_accum), 1.0, None),
    ])
    return piv.bayes_discrete_mape_decision(prob_accum, cand_vals)


def run_v10(tr_df: pd.DataFrame, ev_df: pd.DataFrame, feat_cols: List[str], n_folds: int = 5, seed: int = 42):
    ev_sb = ev_df["xpel_in_single_v3"].values == 1
    preds = np.zeros(len(ev_df), dtype=float)
    if np.any(ev_sb):
        preds[ev_sb] = fit_branch_a_v10(
            tr_df[tr_df["xpel_in_single_v3"] == 1].reset_index(drop=True),
            ev_df[ev_sb].reset_index(drop=True), feat_cols, n_folds=n_folds, seed=seed,
        )
    if np.any(~ev_sb):
        preds[~ev_sb] = fit_branch_b_v10(
            tr_df, ev_df[~ev_sb].reset_index(drop=True), feat_cols, n_folds=n_folds, seed=seed,
        )
    return preds


def apply_exact_price_snap(preds: np.ndarray, test_df: pd.DataFrame, tol: float = 0.18) -> np.ndarray:
    """If a blended prediction sits within +-$0.18 of exact $8.70 or exact xpel_est, snap cleanly."""
    out = preds.copy()
    xe = test_df["xpel_est"].values
    is_g = test_df["is_ground"].values == 1
    single = test_df["xpel_in_single_v3"].values == 1
    snap_x = single & (np.abs(out - xe) <= tol)
    out[snap_x] = xe[snap_x]
    snap_g = is_g & (np.abs(out - 8.70) <= tol)
    out[snap_g] = 8.70
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v10.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    t0 = time.time()
    print("=== Loading Raw & External Data (v10 Diverse XGB + ExtraTrees + Neural MLP Classifier) ===")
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

    feat_df = v3.build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips)
    feat_df = v6.add_item_category(feat_df)
    feat_df, pkg_cols = piv.add_packaging_and_hud_features(feat_df, rate_tables, hud_df)

    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    for lbl, cutoff in [("Holdout 1 (ID 9,601-12,000)", 9600), ("Holdout 2 (ID 10,801-12,000)", 10800)]:
        tr_s, va_s, fcols = v5.add_v5_features_and_oof_te(
            feat_df,
            train_full[train_full["ID"] <= cutoff].reset_index(drop=True),
            train_full[train_full["ID"] > cutoff].reset_index(drop=True),
            uz_df=uz_df,
        )
        fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
        p_va = run_v10(tr_s, va_s, fcols, n_folds=args.folds)
        y_va = va_s["Actual Shipping cost (FedEx)"].values
        sb = va_s["xpel_in_single_v3"].values == 1
        print(f"\n=== {lbl} ===")
        print(f"  Single-Box (XGB+ET+MLP) MAPE: {v3.mape(y_va[sb], p_va[sb]):.2f}%")
        print(f"  Multi-Box  (XGB+ET+MLP) MAPE: {v3.mape(y_va[~sb], p_va[~sb]):.2f}%")
        print(f"  >>> V10 DIVERSE OVERALL MAPE: {v3.mape(y_va, p_va):.2f}% (Normal: {v3.mape(y_va[y_va>=8], p_va[y_va>=8]):.2f}%)")

    print(f"\n=== Training Final v10 (XGB + ExtraTrees + Neural MLP) on All {len(train_full):,} Train Rows ===")
    tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
    test_pred = run_v10(tr_all, te_all, fcols, n_folds=args.folds)

    def _save(preds, path):
        s = pd.DataFrame({
            "Tracking Numbers": test_full["Tracking Numbers"].astype(str).str.strip(),
            "Predicted Shipping Charge": np.round(np.clip(preds, 0.01, None), 2),
        })
        assert list(s.columns) == ["Tracking Numbers", "Predicted Shipping Charge"]
        assert len(s) == 2807 and s["Tracking Numbers"].nunique() == 2807
        assert not s["Tracking Numbers"].str.contains(r"[eE\+\.]", regex=True).any()
        assert s["Predicted Shipping Charge"].notna().all() and (s["Predicted Shipping Charge"] >= 0).all()
        s.to_csv(path, index=False, float_format="%.2f")
        print(f"Saved {path} | mean=${s['Predicted Shipping Charge'].mean():.2f}, med=${s['Predicted Shipping Charge'].median():.2f}, min=${s['Predicted Shipping Charge'].min():.2f}")
        return s

    s10 = _save(test_pred, args.output_csv)

    # Build 4-Way Cross-Family Super-Blends with v9, v8, and pivot_cls!
    p_v9, p_v8, p_cls = Path("submission_v9.csv"), Path("submission_v8.csv"), Path("submission_pivot_cls.csv")
    if p_v9.exists() and p_v8.exists() and p_cls.exists():
        s9 = pd.read_csv(p_v9, dtype={"Tracking Numbers": str})
        s8 = pd.read_csv(p_v8, dtype={"Tracking Numbers": str})
        sc = pd.read_csv(p_cls, dtype={"Tracking Numbers": str})
        m = (
            test_full[["Tracking Numbers", "xpel_est", "is_ground", "xpel_in_single_v3"]]
            .merge(s10, on="Tracking Numbers")
            .merge(s9, on="Tracking Numbers", suffixes=("_v10", "_v9"))
            .merge(s8, on="Tracking Numbers")
            .merge(sc, on="Tracking Numbers", suffixes=("_v8", "_cls"))
        )
        p10 = m["Predicted Shipping Charge_v10"].values
        p9 = m["Predicted Shipping Charge_v9"].values
        p8 = m["Predicted Shipping Charge_v8"].values
        pc = m["Predicted Shipping Charge_cls"].values

        # 1. 4-Way Geometric Super-Blend + Exact FedEx Price Snap
        g4 = np.exp(0.25 * np.log(p10) + 0.35 * np.log(p9) + 0.25 * np.log(p8) + 0.15 * np.log(pc))
        g4_snap = apply_exact_price_snap(g4, m, tol=0.18)
        _save(g4_snap, args.output_csv.with_name("submission_v10_4way_snap.csv"))

        # 2. Exact Row-Wise 1/y-Weighted Median across all 4 diverse discrete models (zero blur!)
        vals = np.column_stack([p10, p9, p8, pc])
        probs = np.tile(np.array([0.25, 0.35, 0.25, 0.15]), (len(m), 1))
        wmed = piv.bayes_discrete_mape_decision(probs, vals)
        _save(wmed, args.output_csv.with_name("submission_v10_4way_wmedian.csv"))

    print(f"\nTotal v10 runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()