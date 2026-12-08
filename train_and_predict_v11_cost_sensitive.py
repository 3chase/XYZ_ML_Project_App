"""
XYZ Shipping Cost Prediction Pipeline v11
(Cost-Sensitive 1/y-Weighted Discrete Classifier + 5-Way 1/y-Weighted Median + Multiweight Hub Fix)
===================================================================================================
Built directly on our all-time record `submission_v10_4way_wmedian.csv` (17.4808% MAPE),
which beat `4way_snap` (17.6073%) by -0.1265% by using exact row-wise 1/y-weighted median
selection instead of geometric averaging.

Key v11 Upgrades (~2.5 min runtime):
  1. Cost-Sensitive (1 / y) Discrete Classifier Training:
     v8/v9/v10 trained classifiers with unweighted cross-entropy (treating an $8.70 row
     the same as an $80.00 Express row). v11 weights Stage-1 classifiers by
     `w_cls = (1 / max(y, 4.5)) * recency`, directly aligning classification splits with MAPE.
  2. Multi-Family Cost-Sensitive Ensemble (Native-Cat LightGBM + CatBoost + XGBoost)
     inside both Branch A (Single-Box) and Branch B (Multi-Box).
  3. 5-Way 1/y-Weighted Median Super-Ensemble (`submission_v11_5way_wmedian.csv`):
     Combines all 5 diverse discrete-regime models (`v11` + `v10` + `v9` + `v8` + `pivot_cls`)
     via exact row-wise `WeightedMedian(preds, weights / preds)` — zero blur.
  4. Surgical Multiweight Hub Calibration (`submission_v11_5way_wmedian_mw.csv`):
     Applies empirical per-lb Multiweight pricing (`clip(0.55 * wt + 1.25, 1.60, 4.50)`)
     ONLY on ultra-high-confidence Ground Multiweight rows (`so_pieces >= 2`, `wt_imp <= 4.0`,
     `dim_max <= 30`, `zip5` in verified corporate Multiweight hubs where 11/23 [47.8%] of
     post-10,990 Ground rows billed <$8.00—targeting rows like ID 12817 [0.10 lb, 5-piece to 30518]).

Usage:
    python train_and_predict_v11_cost_sensitive.py --data-dir data/raw --output-csv submission_v11.csv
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
import train_and_predict_v8_specialist as v8
import train_and_predict_v9_specialist as v9

warnings.filterwarnings("ignore")

MW_HUB_ZIPS = {"28104", "29607", "30071", "30518", "33613", "78664"}


def fit_cs_branch(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: List[str],
    is_single_branch: bool,
    n_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    import lightgbm as lgb
    import xgboost as xgb

    _, _, X_tr_lgb, X_ev_lgb, _ = v6.prepare_categorical_frames(tr_df, ev_df, num_cols)
    X_tr_np = tr_df[num_cols].fillna(-999.0).values.astype(float)
    X_ev_np = ev_df[num_cols].fillna(-999.0).values.astype(float)

    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = v8.assign_single_box_classes(tr_df) if is_single_branch else v9.assign_multibox_classes_v9(tr_df)
    n_cls_tot = 6 if is_single_branch else 7

    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))

    # Cost-sensitive 1/y classifier weights + gentle 1.4x recency
    recency = np.where(tr_df["ID"].values >= 10800, 1.40, 1.0)
    w_cls = recency / np.maximum(y_raw, 4.5)
    w_cls = w_cls / np.mean(w_cls)

    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * recency * np.where(y_raw < 4.0, 0.30, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    if is_single_branch:
        diff_tr = y_raw - tr_df["xpel_est"].values
        is_g = tr_df["is_ground"].values == 1
        das_off_g = float(np.median(diff_tr[(y_cls == 3) & is_g])) if np.any((y_cls == 3) & is_g) else 1.65
        das_off_e = float(np.median(diff_tr[(y_cls == 3) & (~is_g)])) if np.any((y_cls == 3) & (~is_g)) else 1.95
        res_off_g = float(np.median(diff_tr[(y_cls == 4) & is_g])) if np.any((y_cls == 4) & is_g) else 4.85
        res_off_e = float(np.median(diff_tr[(y_cls == 4) & (~is_g)])) if np.any((y_cls == 4) & (~is_g)) else 4.95

    fold_ids = np.arange(len(tr_df)) % n_folds
    prob_accum = np.zeros((len(ev_df), n_cls_tot), dtype=float)
    q35_accum = np.zeros(len(ev_df), dtype=float)
    q55_accum = np.zeros(len(ev_df), dtype=float)

    max_d = 6 if is_single_branch else 5

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        present_cls = np.unique(y_cls[tr_m])
        va_valid = va_m & np.isin(y_cls, present_cls)
        n_c = len(present_cls)

        fold_p = np.zeros((len(ev_df), n_cls_tot), dtype=float)
        w_sum = 0.0

        # 1. Cost-Sensitive Native-Cat LightGBM Classifier (45%)
        clf_l = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_c, n_estimators=900, learning_rate=0.03,
            num_leaves=31, max_depth=max_d, min_child_samples=25, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
            min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
            random_state=seed + 13 * f, verbose=-1,
        )
        clf_l.fit(
            X_tr_lgb.iloc[tr_m], y_cls[tr_m], sample_weight=w_cls[tr_m],
            eval_set=[(X_tr_lgb.iloc[va_valid], y_cls[va_valid])],
            eval_sample_weight=[w_cls[va_valid]],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_l = clf_l.predict_proba(X_ev_lgb)
        for j, cid in enumerate(clf_l.classes_):
            fold_p[:, int(cid)] += 0.45 * p_l[:, j]
        w_sum += 0.45

        # 2. Cost-Sensitive CatBoost Classifier (30%)
        try:
            from catboost import CatBoostClassifier
            clf_c = CatBoostClassifier(
                loss_function="MultiClass", iterations=650, learning_rate=0.055,
                depth=max_d, l2_leaf_reg=6.0, thread_count=-1, random_seed=seed + 13 * f, verbose=0,
            )
            clf_c.fit(
                X_tr_np[tr_m], y_cls[tr_m], sample_weight=w_cls[tr_m],
                eval_set=(X_tr_np[va_valid], y_cls[va_valid]), early_stopping_rounds=45,
            )
            p_c = clf_c.predict_proba(X_ev_np)
            for j, cid in enumerate(clf_c.classes_):
                fold_p[:, int(cid)] += 0.30 * p_c[:, j]
            w_sum += 0.30
        except ImportError:
            pass

        # 3. Cost-Sensitive XGBoost Classifier (25%)
        cls_to_idx = {int(c): i for i, c in enumerate(present_cls)}
        y_tr_i = np.array([cls_to_idx[int(c)] for c in y_cls[tr_m]])
        y_va_i = np.array([cls_to_idx[int(c)] for c in y_cls[va_valid]])
        clf_x = xgb.XGBClassifier(
            objective="multi:softprob", num_class=n_c, n_estimators=700, learning_rate=0.035,
            max_depth=max_d, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
            random_state=seed + 13 * f, early_stopping_rounds=45,
        )
        clf_x.fit(
            X_tr_np[tr_m], y_tr_i, sample_weight=w_cls[tr_m],
            eval_set=[(X_tr_np[va_valid], y_va_i)], verbose=False,
        )
        p_x = clf_x.predict_proba(X_ev_np)
        for j, cid in enumerate(present_cls):
            fold_p[:, int(cid)] += 0.25 * p_x[:, j]
        w_sum += 0.25

        prob_accum += (fold_p / w_sum) / n_folds

        # Stage 2: 2-Quantile Continuous Tail (q35 + q55) with Asymmetric Weights
        for q, accum in [(0.35, q35_accum), (0.55, q55_accum)]:
            mq = lgb.LGBMRegressor(
                objective="quantile", alpha=q, n_estimators=900, learning_rate=0.03,
                num_leaves=31, max_depth=max_d, min_child_samples=25, subsample=0.8,
                colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
                min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
                random_state=seed + int(q * 100) + 13 * f, verbose=-1,
            )
            mq.fit(
                X_tr_lgb.iloc[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_tr_lgb.iloc[va_m], y_log_all[va_m])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            accum += np.clip(mq.predict(X_ev_lgb), -1.8, 1.8) / n_folds

    last_idx = n_cls_tot - 1
    p_last = prob_accum[:, last_idx : last_idx + 1]
    probs_u = np.hstack([prob_accum[:, :last_idx], 0.50 * p_last, 0.50 * p_last])

    if is_single_branch:
        xe = ev_df["xpel_est"].values
        is_g_ev = ev_df["is_ground"].values == 1
        das_off = np.where(is_g_ev, das_off_g, das_off_e)
        res_off = np.where(is_g_ev, res_off_g, res_off_e)
        vals_u = np.column_stack([
            np.clip(0.50 * ev_df["wt_imp"].values, 2.00, 6.50),
            np.full(len(ev_df), 8.70),
            np.clip(xe, 1.0, None),
            np.clip(xe + das_off, 1.0, None),
            np.clip(xe + res_off, 1.0, None),
            np.clip(anc_ev * np.exp(q35_accum), 1.0, None),
            np.clip(anc_ev * np.exp(q55_accum), 1.0, None),
        ])
    else:
        fuel = np.where(ev_df["is_ground"].values == 1, 1.015, 1.035)
        z_surch = np.clip(ev_df["te3_zip5_s_med_diff"].values, 0.0, 12.0)
        vals_u = np.column_stack([
            np.full(len(ev_df), 8.70),
            np.clip(ev_df["net_rate"].values * fuel, 1.0, None),
            np.clip(ev_df["phys_v3"].values, 1.0, None),
            np.clip(ev_df["phys_v3"].values + z_surch, 1.0, None),
            np.clip(ev_df["phys_v3_res"].values, 1.0, None),
            np.clip(ev_df["xpel_div_k_v3"].values, 1.0, None),
            np.clip(anc_ev * np.exp(q35_accum), 1.0, None),
            np.clip(anc_ev * np.exp(q55_accum), 1.0, None),
        ])
    return piv.bayes_discrete_mape_decision(probs_u, vals_u)


def run_v11(tr_df: pd.DataFrame, ev_df: pd.DataFrame, num_cols: List[str], n_folds: int = 5, seed: int = 42):
    ev_sb = ev_df["xpel_in_single_v3"].values == 1
    preds = np.zeros(len(ev_df), dtype=float)
    if np.any(ev_sb):
        preds[ev_sb] = fit_cs_branch(
            tr_df[tr_df["xpel_in_single_v3"] == 1].reset_index(drop=True),
            ev_df[ev_sb].reset_index(drop=True), num_cols, is_single_branch=True, n_folds=n_folds, seed=seed,
        )
    if np.any(~ev_sb):
        preds[~ev_sb] = fit_cs_branch(
            tr_df[tr_df["xpel_in_single_v3"] == 0].reset_index(drop=True),
            ev_df[~ev_sb].reset_index(drop=True), num_cols, is_single_branch=False, n_folds=n_folds, seed=seed,
        )
    return preds


def apply_surgical_multiweight_hub_fix(preds: np.ndarray, df: pd.DataFrame) -> Tuple[np.ndarray, int]:
    """
    Surgical adjustment ONLY for ultra-high-confidence Ground Multiweight rows:
    multi-piece (`so_pieces >= 2`), lightweight (`wt_imp <= 4.0`, `dim_max <= 30`),
    shipping Ground to verified corporate Multiweight hub ZIPs.
    """
    out = preds.copy()
    mask = (
        (df["is_ground"].values == 1)
        & (df["so_pieces"].values >= 2)
        & (df["wt_imp"].values <= 4.0)
        & (df["dim_max"].values <= 30.0)
        & (df["zip5"].isin(MW_HUB_ZIPS).values)
    )
    if np.any(mask):
        mw_est = np.clip(0.55 * df.loc[mask, "wt_imp"].values + 1.25, 1.60, 4.50)
        out[mask] = mw_est
    return out, int(mask.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v11.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    t0 = time.time()
    print("=== Loading Raw & External Data (v11 Cost-Sensitive 1/y Discrete Classifier) ===")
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
        p_va = run_v11(tr_s, va_s, fcols, n_folds=args.folds)
        p_va_mw, n_mw = apply_surgical_multiweight_hub_fix(p_va, va_s)
        y_va = va_s["Actual Shipping cost (FedEx)"].values
        sb = va_s["xpel_in_single_v3"].values == 1
        print(f"\n=== {lbl} ===")
        print(f"  Single-Box Cost-Sensitive MAPE: {v3.mape(y_va[sb], p_va[sb]):.2f}%")
        print(f"  Multi-Box  Cost-Sensitive MAPE: {v3.mape(y_va[~sb], p_va[~sb]):.2f}%")
        print(f"  >>> V11 OVERALL MAPE:           {v3.mape(y_va, p_va):.2f}% (Normal: {v3.mape(y_va[y_va>=8], p_va[y_va>=8]):.2f}%)")
        print(f"  >>> V11 + Surgical MW ({n_mw} rows): {v3.mape(y_va, p_va_mw):.2f}%")

    print(f"\n=== Training Final v11 Cost-Sensitive Ensemble on All {len(train_full):,} Train Rows ===")
    tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols
    test_pred = run_v11(tr_all, te_all, fcols, n_folds=args.folds)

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

    s11 = _save(test_pred, args.output_csv)

    # Build 5-Way 1/y-Weighted Median across ALL 5 diverse discrete models
    prev_files = [
        ("v10", Path("submission_v10.csv"), 0.20),
        ("v9", Path("submission_v9.csv"), 0.25),
        ("v8", Path("submission_v8.csv"), 0.20),
        ("cls", Path("submission_pivot_cls.csv"), 0.10),
    ]
    if all(p.exists() for _, p, _ in prev_files):
        m = test_full[["Tracking Numbers", "is_ground", "so_pieces", "wt_imp", "dim_max", "zip5"]].copy()
        m["Tracking Numbers"] = m["Tracking Numbers"].astype(str).str.strip()
        m = m.merge(
            s11.rename(columns={"Predicted Shipping Charge": "p_v11"}), on="Tracking Numbers", how="left"
        )
        col_list = ["p_v11"]
        w_list = [0.25]
        for tag, path, w in prev_files:
            df_p = pd.read_csv(path, dtype={"Tracking Numbers": str})
            df_p["Tracking Numbers"] = df_p["Tracking Numbers"].astype(str).str.strip()
            df_p = df_p.rename(columns={"Predicted Shipping Charge": f"p_{tag}"})
            m = m.merge(df_p[["Tracking Numbers", f"p_{tag}"]], on="Tracking Numbers", how="left")
            col_list.append(f"p_{tag}")
            w_list.append(w)

        assert len(m) == 2807 and m[col_list].notna().all().all(), "Merge alignment mismatch across submissions!"
        vals = m[col_list].values
        w_arr = np.tile(np.array(w_list, dtype=float), (len(m), 1))
        wmed5 = piv.bayes_discrete_mape_decision(w_arr, vals)
        _save(wmed5, Path("submission_v11_5way_wmedian.csv"))

        wmed5_mw, n_mw_te = apply_surgical_multiweight_hub_fix(wmed5, m)
        print(f"Applied surgical Multiweight hub calibration to {n_mw_te} Test rows.")
        _save(wmed5_mw, Path("submission_v11_5way_wmedian_mw.csv"))

    print(f"\nTotal v11 runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()