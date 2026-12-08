"""
XYZ Shipping Cost Prediction Pipeline v7
(Multi-Model 9-Regime Discrete FedEx Billing Classifier + Bayes-Optimal MAPE Engine)
====================================================================================
Built directly on our breakthrough pivot (`submission_pivot_cls_blend.csv` -> 17.8598% MAPE
in 85 seconds, breaking the 18% barrier and beating every continuous GBDT/AutoGluon model!).

Key v7 Breakthroughs:
  1. 9 Exact Discrete FedEx Billing Regimes (upgraded from v1's 6 coarse classes):
       0: Multiweight (< $8.00)            -> per-lb Multiweight estimate (recency-calibrated!)
       1: Ground Min / No-AHS ($8.00-$9.45)-> $8.70
       2: Exact XPEL (|y - xpel| <= $0.55) -> xpel_est
       3: XPEL + 50% DAS/Res ($0.55-$2.90) -> xpel_est + $1.65 (2021 50%-discounted surcharges!)
       4: XPEL + Full DAS/Res ($2.90-$3.80)-> xpel_est + $3.15
       5: XPEL + Residential ($3.80-$6.20) -> xpel_est + $4.85
       6: XPEL + Res+DAS ($6.20-$10.50)    -> xpel_est + $8.20
       7: Pure Net-Rate No-AHS (multi-box) -> net_rate * fuel (catches no-AHS 62" rolls!)
       8: Continuous / Other               -> Asymmetric-MAPE + Quantile regressor
  2. Multi-Family Regime Probability Ensemble (fast ~2-3 min):
     Ensembles 5-fold `LGBMClassifier` + `CatBoostClassifier` (with fast native categoricals)
     + `XGBClassifier` for super-sharp, well-calibrated regime probabilities P(c_k | x).
  3. Exact Post-10,800 Multiweight Calibration:
     Applies gentle recency weighting (1.6x on ID >= 10,800, NO ID features) so Class 0
     (Multiweight) and Class 3 (2021 50%-discounted DAS/Res) reflect true 2021 Test priors.
  4. Unified Bayes-Optimal Discrete + Continuous MAPE Decision:
     For Class 8 (Continuous), expands into 3 conditional quantiles (q20, q45, q75) and
     computes the exact single-step Bayes-optimal MAPE point estimate over all 11 weighted
     outcomes: `WeightedMedian(v_k, p_k / v_k)`.

Usage:
    python train_and_predict_v7_discrete.py --data-dir data/raw --output-csv submission_v7.csv --blend-with submission_v6.csv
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

NUM_CLASSES = 9


def assign_9_regimes(df: pd.DataFrame) -> np.ndarray:
    """Map each training shipment to FedEx's 9 real discrete billing regimes."""
    y = df["Actual Shipping cost (FedEx)"].values
    xe = df["xpel_est"].values
    diff = y - xe
    single = df["xpel_in_single_v3"].values == 1
    is_g = df["is_ground"].values == 1
    nr = df["net_rate"].values

    cls = np.full(len(df), 8, dtype=int)  # Default: 8 = Continuous / Other

    # Single-box XPEL-relative discrete surcharge regimes
    cls[single & (diff > 6.20) & (diff <= 10.50)] = 6  # XPEL + Res + DAS
    cls[single & (diff > 3.80) & (diff <= 6.20)] = 5   # XPEL + Residential (+$4.85)
    cls[single & (diff > 2.90) & (diff <= 3.80)] = 4   # XPEL + Full DAS (+$3.15)
    cls[single & (diff > 0.55) & (diff <= 2.90)] = 3   # XPEL + 50% DAS / 50% Res (+$1.65-$2.40)
    cls[single & (np.abs(diff) <= 0.55)] = 2           # Exact XPEL

    # Non-single-box pure Net-Rate No-AHS (within +-8% of net_rate * 1.02)
    cls[(cls == 8) & (np.abs(y - nr * 1.02) / np.maximum(y, 1.0) <= 0.08)] = 7

    # Ground Minimum / No-AHS ($8.00 - $9.45)
    cls[is_g & (y >= 8.00) & (y <= 9.45) & (cls != 2)] = 1

    # Ground Multiweight (< $8.00)
    cls[y < 8.00] = 0
    return cls


def bayes_unified_mape_decision(probs: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Exact Bayes-optimal MAPE decision over K candidate dollar outcomes per row."""
    order = np.argsort(values, axis=1)
    v_s = np.take_along_axis(np.maximum(values, 0.80), order, axis=1)
    p_s = np.take_along_axis(np.maximum(probs, 0.0), order, axis=1)
    w = p_s / v_s
    cw = np.cumsum(w, axis=1)
    idx = np.argmax(cw >= 0.5 * cw[:, -1:], axis=1)
    return v_s[np.arange(len(v_s)), idx]


def fit_v7_discrete_ensemble(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: List[str],
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    import lightgbm as lgb

    X_tr_cb, X_ev_cb, X_tr_lgb, X_ev_lgb, cat_cols = v6.prepare_categorical_frames(tr_df, ev_df, num_cols)
    X_tr_np = tr_df[num_cols].fillna(-999.0).values.astype(float)
    X_ev_np = ev_df[num_cols].fillna(-999.0).values.astype(float)

    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = assign_9_regimes(tr_df)
    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))

    # Gentle recency weight (1.6x on ID >= 10,800, NO ID feature -> reflects 2021 Multiweight & 50% DAS priors!)
    recency = np.where(tr_df["ID"].values >= 10800, 1.60, 1.0)
    w_cls = recency / np.mean(recency)
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * recency * np.where(y_raw < 4.0, 0.30, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    fold_ids = np.arange(len(tr_df)) % n_folds
    prob_accum = np.zeros((len(ev_df), NUM_CLASSES), dtype=float)
    q20_accum = np.zeros(len(ev_df), dtype=float)
    q45_accum = np.zeros(len(ev_df), dtype=float)
    q75_accum = np.zeros(len(ev_df), dtype=float)
    cont_only_accum = np.zeros(len(ev_df), dtype=float)

    for f in range(n_folds):
        t0 = time.time()
        tr_m, va_m = fold_ids != f, fold_ids == f
        present_cls = np.unique(y_cls[tr_m])
        va_valid = va_m & np.isin(y_cls, present_cls)
        n_c = len(present_cls)

        fold_probs = np.zeros((len(ev_df), NUM_CLASSES), dtype=float)
        clf_w_sum = 0.0

        # --- Classifier 1: LightGBM MultiClass WITH NATIVE CATEGORICALS ---
        clf_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_c, n_estimators=900, learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=30, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
            min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
            random_state=seed + 13 * f, verbose=-1,
        )
        clf_lgb.fit(
            X_tr_lgb.iloc[tr_m], y_cls[tr_m], sample_weight=w_cls[tr_m],
            eval_set=[(X_tr_lgb.iloc[va_valid], y_cls[va_valid])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_lgb = clf_lgb.predict_proba(X_ev_lgb)
        for j, c_id in enumerate(clf_lgb.classes_):
            fold_probs[:, int(c_id)] += 0.45 * p_lgb[:, j]
        clf_w_sum += 0.45

        # --- Classifier 2: CatBoost MultiClass WITH FAST NATIVE CATEGORICALS ---
        try:
            from catboost import CatBoostClassifier, Pool
            cb_cols = num_cols + v6.CB_FAST_CATS
            tr_pool = Pool(X_tr_cb[cb_cols].iloc[tr_m], y_cls[tr_m], cat_features=v6.CB_FAST_CATS, weight=w_cls[tr_m])
            va_pool = Pool(X_tr_cb[cb_cols].iloc[va_valid], y_cls[va_valid], cat_features=v6.CB_FAST_CATS, weight=w_cls[va_valid])
            ev_pool = Pool(X_ev_cb[cb_cols], cat_features=v6.CB_FAST_CATS)
            clf_cb = CatBoostClassifier(
                loss_function="MultiClass", iterations=900, learning_rate=0.05,
                depth=6, l2_leaf_reg=6.0, max_ctr_complexity=2, thread_count=-1,
                random_seed=seed + 13 * f, verbose=0,
            )
            clf_cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=50)
            p_cb = clf_cb.predict_proba(ev_pool)
            for j, c_id in enumerate(clf_cb.classes_):
                fold_probs[:, int(c_id)] += 0.35 * p_cb[:, j]
            clf_w_sum += 0.35
        except ImportError:
            pass

        # --- Classifier 3: XGBoost MultiClass ---
        try:
            import xgboost as xgb
            # Remap labels to contiguous 0..n_c-1 for XGBoost
            cls_to_idx = {int(c): i for i, c in enumerate(present_cls)}
            y_tr_xgb = np.array([cls_to_idx[int(c)] for c in y_cls[tr_m]])
            y_va_xgb = np.array([cls_to_idx[int(c)] for c in y_cls[va_valid]])
            clf_xgb = xgb.XGBClassifier(
                objective="multi:softprob", num_class=n_c, n_estimators=700, learning_rate=0.035,
                max_depth=5, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
                random_state=seed + 13 * f, early_stopping_rounds=45,
            )
            clf_xgb.fit(
                X_tr_np[tr_m], y_tr_xgb, sample_weight=w_cls[tr_m],
                eval_set=[(X_tr_np[va_valid], y_va_xgb)], verbose=False,
            )
            p_xgb = clf_xgb.predict_proba(X_ev_np)
            for j, c_id in enumerate(present_cls):
                fold_probs[:, int(c_id)] += 0.20 * p_xgb[:, j]
            clf_w_sum += 0.20
        except ImportError:
            pass

        prob_accum += (fold_probs / clf_w_sum) / n_folds

        # --- Stage 2: 3-Quantile Continuous Distribution (q20, q45, q75) for Class 8 ---
        for q, accum in [(0.20, q20_accum), (0.45, q45_accum), (0.75, q75_accum)]:
            mq = lgb.LGBMRegressor(
                objective="quantile", alpha=q, n_estimators=900, learning_rate=0.03,
                num_leaves=31, max_depth=6, min_child_samples=35, subsample=0.8,
                colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
                min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
                random_state=seed + int(q * 100) + 13 * f, verbose=-1,
            )
            mq.fit(
                X_tr_lgb.iloc[tr_m], y_log_all[tr_m], sample_weight=w_cls[tr_m],
                eval_set=[(X_tr_lgb.iloc[va_m], y_log_all[va_m])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            accum += np.clip(mq.predict(X_ev_lgb), -1.8, 1.8) / n_folds

        # Also a fast Asymmetric L1 continuous model for blending
        m_a = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=1000, learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=35, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
            min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
            random_state=seed + 500 + 13 * f, verbose=-1,
        )
        m_a.fit(
            X_tr_lgb.iloc[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
            eval_set=[(X_tr_lgb.iloc[va_m], y_log_all[va_m])],
            eval_sample_weight=[w_asym[va_m]],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        cont_only_accum += np.clip(m_a.predict(X_ev_lgb), -1.8, 1.8) / n_folds
        print(f"    [Fold {f+1}/{n_folds}] 3-family 9-class + 3-quantile done in {time.time() - t0:.1f}s", flush=True)

    # Expand Class 8 into 3 continuous quantiles (q20: 30%, q45: 40%, q75: 30% of P(Class 8)) -> 11 unified outcomes!
    p8 = prob_accum[:, 8:9]
    unified_probs = np.hstack([
        prob_accum[:, :8],
        0.30 * p8,
        0.40 * p8,
        0.30 * p8,
    ])

    xe = ev_df["xpel_est"].values
    nr = ev_df["net_rate"].values
    fuel = np.where(ev_df["is_ground"].values == 1, 1.015, 1.035)
    mw_val = np.clip(0.48 * ev_df["wt_imp"].values, 2.00, 6.50)

    q20_val = np.clip(anc_ev * np.exp(q20_accum), 1.0, None)
    q45_val = np.clip(anc_ev * np.exp(q45_accum), 1.0, None)
    q75_val = np.clip(anc_ev * np.exp(q75_accum), 1.0, None)
    cont_pred = np.clip(anc_ev * np.exp(cont_only_accum), 1.0, None)

    unified_vals = np.column_stack([
        mw_val,                                 # 0: Multiweight (<$8)
        np.full(len(ev_df), 8.70),              # 1: Ground Min / No-AHS
        np.clip(xe, 1.0, None),                 # 2: Exact XPEL
        np.clip(xe + 1.65, 1.0, None),          # 3: XPEL + 50% DAS/Res
        np.clip(xe + 3.15, 1.0, None),          # 4: XPEL + Full DAS
        np.clip(xe + 4.85, 1.0, None),          # 5: XPEL + Residential
        np.clip(xe + 8.20, 1.0, None),          # 6: XPEL + Res + DAS
        np.clip(nr * fuel, 1.0, None),          # 7: Pure Net-Rate No-AHS
        q20_val,                                # 8a: Continuous q20
        q45_val,                                # 8b: Continuous q45
        q75_val,                                # 8c: Continuous q75
    ])

    discrete_pred = bayes_unified_mape_decision(unified_probs, unified_vals)
    # 75% unified discrete Bayes decision + 25% continuous asymmetric L1 for smooth tail stability
    hybrid_pred = np.exp(0.75 * np.log(np.maximum(discrete_pred, 0.80)) + 0.25 * np.log(np.maximum(cont_pred, 0.80)))
    return discrete_pred, hybrid_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v7.csv"))
    parser.add_argument("--blend-with", type=Path, default=Path("submission_v6.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    t_start = time.time()
    print("=== Loading Raw & External Data (v7 9-Regime Discrete Classifier) ===")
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

    # Temporal Holdout 1 & Holdout 2 verification
    for lbl, cutoff in [("Holdout 1 (ID 9,601-12,000)", 9600), ("Holdout 2 (ID 10,801-12,000)", 10800)]:
        print(f"\n=== {lbl} ===")
        tr_s, va_s, fcols = v5.add_v5_features_and_oof_te(
            feat_df,
            train_full[train_full["ID"] <= cutoff].reset_index(drop=True),
            train_full[train_full["ID"] > cutoff].reset_index(drop=True),
            uz_df=uz_df,
        )
        fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
        p_disc, p_hyb = fit_v7_discrete_ensemble(tr_s, va_s, fcols, n_folds=args.folds)
        y_va = va_s["Actual Shipping cost (FedEx)"].values
        print(f"  >>> Pure 9-Regime Discrete MAPE: {v3.mape(y_va, p_disc):.2f}% (Normal: {v3.mape(y_va[y_va>=8], p_disc[y_va>=8]):.2f}%)")
        print(f"  >>> Hybrid 75/25 Discrete MAPE:  {v3.mape(y_va, p_hyb):.2f}% (Normal: {v3.mape(y_va[y_va>=8], p_hyb[y_va>=8]):.2f}%)")

    # Final Production Fit on all Train -> Test
    print(f"\n=== Training Final v7 9-Regime Ensemble on All {len(train_full):,} Train Rows ===")
    tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
    test_disc, test_hyb = fit_v7_discrete_ensemble(tr_all, te_all, fcols, n_folds=args.folds)

    def _save_csv(preds: np.ndarray, path: Path):
        sub = pd.DataFrame({
            "Tracking Numbers": test_full["Tracking Numbers"].astype(str).str.strip(),
            "Predicted Shipping Charge": np.round(np.clip(preds, 0.01, None), 2),
        })
        assert list(sub.columns) == ["Tracking Numbers", "Predicted Shipping Charge"]
        assert len(sub) == 2807 and sub["Tracking Numbers"].nunique() == 2807
        assert not sub["Tracking Numbers"].str.contains(r"[eE\+\.]", regex=True).any()
        assert sub["Predicted Shipping Charge"].notna().all() and (sub["Predicted Shipping Charge"] >= 0).all()
        sub.to_csv(path, index=False, float_format="%.2f")
        print(f"Saved {path} | mean=${sub['Predicted Shipping Charge'].mean():.2f}, med=${sub['Predicted Shipping Charge'].median():.2f}, min=${sub['Predicted Shipping Charge'].min():.2f}")
        return sub

    sub_disc = _save_csv(test_disc, args.output_csv.with_name(args.output_csv.stem + "_pure_discrete.csv"))
    sub_hyb = _save_csv(test_hyb, args.output_csv)

    if args.blend_with and args.blend_with.exists():
        other = pd.read_csv(args.blend_with, dtype={"Tracking Numbers": str})
        m = sub_disc.merge(other, on="Tracking Numbers", suffixes=("_v7", "_v6"))
        # 70% v7 Pure Discrete + 30% v6 Continuous Bayes-Quantile
        blend_p = np.exp(0.70 * np.log(m["Predicted Shipping Charge_v7"]) + 0.30 * np.log(m["Predicted Shipping Charge_v6"]))
        _save_csv(blend_p.values, args.output_csv.with_name(args.output_csv.stem + "_blend_v6.csv"))

    print(f"\nTotal v7 runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()