"""
XYZ Shipping Cost Prediction Pipeline v13
(2021-Calibrated Multi-Paradigm Super-Ensemble: Diverse XGB+ET+MLP Discrete + 7-Quantile Continuous)
====================================================================================================
Built directly on our new all-time record `submission_v12_blend_rec.csv` (17.4009% MAPE) and
best standalone model `submission_v12.csv` (17.5458% MAPE).

Why v13 (~4 min runtime, skips redundant H3 re-runs):
  1. Trains TWO brand-new, genuinely diverse 2021-contract-normalized models on all 11,993 rows
     with censoring-invariant `v12` features + SKU text parsing:
       - `submission_v13_diverse.csv`: 2021-Normalized XGBoost + ExtraTrees + Neural MLP
         two-branch discrete specialist (non-GBDT diversity + 2021 contract shift).
       - `submission_v13_quantile.csv`: 2021-Normalized 7-Quantile Continuous Bayes-MAPE
         Regressor (Native-Cat LightGBM + CatBoost across q=[0.15..0.85]) — completely
         different paradigm from discrete-regime classifiers!
  2. Combines ALL 2021-calibrated paradigms + our proven 4-way anchor via exact row-wise
     1/y-weighted median (`submission_v13_super_wmedian.csv`):
       30% v12 (2021 LGBM+Cat+XGB Discrete)
     + 25% v13_diverse (2021 XGB+ExtraTrees+MLP Discrete)
     + 20% v13_quantile (2021 7-Quantile Continuous Bayes-MAPE)
     + 25% v10_4way_wmedian (17.4808% 4-way anchor)

Usage:
    python train_and_predict_v13_2021_superensemble.py --data-dir data/raw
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
import train_and_predict_v12_contract_shift as v12

warnings.filterwarnings("ignore")

CONTRACT_SHIFT_ID = 10800
QUANTILES = [0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85]


def fit_v13_diverse_branch(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: List[str],
    is_single_branch: bool,
    n_folds: int = 5,
    seed: int = 131,
) -> np.ndarray:
    """2021-Normalized Diverse XGBoost + ExtraTrees + Neural MLP Discrete Classifier."""
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import RobustScaler

    X_tr_raw = tr_df[num_cols].fillna(-999.0).values.astype(float)
    X_ev_raw = ev_df[num_cols].fillna(-999.0).values.astype(float)

    # Clean scaled matrix for ExtraTrees + MLP
    med = np.nanmedian(tr_df[num_cols].values.astype(float), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X_tr_imp = np.where(np.isnan(tr_df[num_cols].values.astype(float)), med, tr_df[num_cols].values.astype(float))
    X_ev_imp = np.where(np.isnan(ev_df[num_cols].values.astype(float)), med, ev_df[num_cols].values.astype(float))
    scaler = RobustScaler()
    X_tr_sc = np.clip(scaler.fit_transform(X_tr_imp), -8.0, 8.0)
    X_ev_sc = np.clip(scaler.transform(X_ev_imp), -8.0, 8.0)

    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    y_cls = v8.assign_single_box_classes(tr_df) if is_single_branch else v9.assign_multibox_classes_v9(tr_df)
    n_cls_tot = 6 if is_single_branch else 7

    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))

    has_2021 = np.sum(tr_df["ID"].values >= CONTRACT_SHIFT_ID) >= 50
    recency = np.where(tr_df["ID"].values >= CONTRACT_SHIFT_ID, 2.50, 1.0) if has_2021 else np.ones(len(tr_df))
    w_cls = recency / np.mean(recency)
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * recency * np.where(y_raw < 4.0, 0.30, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    if is_single_branch:
        ref_df = tr_df[tr_df["ID"] >= CONTRACT_SHIFT_ID] if has_2021 else tr_df
        ref_y = ref_df["Actual Shipping cost (FedEx)"].values.astype(float)
        ref_cls = v8.assign_single_box_classes(ref_df)
        diff_ref = ref_y - ref_df["xpel_est"].values
        is_g = ref_df["is_ground"].values == 1
        das_off_g = float(np.median(diff_ref[(ref_cls == 3) & is_g])) if np.sum((ref_cls == 3) & is_g) >= 5 else 1.63
        das_off_e = float(np.median(diff_ref[(ref_cls == 3) & (~is_g)])) if np.sum((ref_cls == 3) & (~is_g)) >= 5 else 2.42
        res_off_g = float(np.median(diff_ref[(ref_cls == 4) & is_g])) if np.sum((ref_cls == 4) & is_g) >= 5 else 4.92
        res_off_e = float(np.median(diff_ref[(ref_cls == 4) & (~is_g)])) if np.sum((ref_cls == 4) & (~is_g)) >= 5 else 2.42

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
        cls_to_idx = {int(c): i for i, c in enumerate(present_cls)}
        y_tr_i = np.array([cls_to_idx[int(c)] for c in y_cls[tr_m]])
        y_va_i = np.array([cls_to_idx[int(c)] for c in y_cls[va_valid]])

        fold_p = np.zeros((len(ev_df), n_cls_tot), dtype=float)

        # 1. XGBoost (45%)
        clf_x = xgb.XGBClassifier(
            objective="multi:softprob", num_class=n_c, n_estimators=750, learning_rate=0.035,
            max_depth=max_d, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
            random_state=seed + 19 * f, early_stopping_rounds=45,
        )
        clf_x.fit(
            X_tr_raw[tr_m], y_tr_i, sample_weight=w_cls[tr_m],
            eval_set=[(X_tr_raw[va_valid], y_va_i)], verbose=False,
        )
        p_x = clf_x.predict_proba(X_ev_raw)
        for j, cid in enumerate(present_cls):
            fold_p[:, int(cid)] += 0.45 * p_x[:, j]

        # 2. ExtraTrees (30%)
        clf_et = ExtraTreesClassifier(
            n_estimators=260, max_depth=16 if is_single_branch else 13,
            min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=seed + 19 * f,
        )
        clf_et.fit(X_tr_sc[tr_m], y_cls[tr_m], sample_weight=w_cls[tr_m])
        p_et = clf_et.predict_proba(X_ev_sc)
        for j, cid in enumerate(clf_et.classes_):
            fold_p[:, int(cid)] += 0.30 * p_et[:, j]

        # 3. Neural MLP (25%)
        clf_mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-2,
            batch_size=128, learning_rate_init=1e-3, max_iter=60,
            early_stopping=True, n_iter_no_change=8, random_state=seed + 19 * f,
        )
        clf_mlp.fit(X_tr_sc[tr_m], y_cls[tr_m])
        p_mlp = clf_mlp.predict_proba(X_ev_sc)
        for j, cid in enumerate(clf_mlp.classes_):
            fold_p[:, int(cid)] += 0.25 * p_mlp[:, j]

        prob_accum += fold_p / n_folds

        # Stage 2: XGBoost Quantile Tail (q35 + q55)
        for q, accum in [(0.35, q35_accum), (0.55, q55_accum)]:
            mq = xgb.XGBRegressor(
                objective="reg:quantileerror", quantile_alpha=q, n_estimators=650,
                learning_rate=0.035, max_depth=max_d, min_child_weight=25,
                subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
                tree_method="hist", n_jobs=-1, random_state=seed + int(q * 100) + 19 * f,
                early_stopping_rounds=45,
            )
            mq.fit(
                X_tr_raw[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_tr_raw[va_m], y_log_all[va_m])], verbose=False,
            )
            accum += np.clip(mq.predict(X_ev_raw), -1.8, 1.8) / n_folds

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
        fuel = np.where(ev_df["is_ground"].values == 1, 1.012, 1.000)
        z_surch = np.clip(ev_df["te3_zip5_s_med_diff"].values, 0.0, 12.0)
        vals_u = np.column_stack([
            np.full(len(ev_df), 8.70),
            np.clip(ev_df["net_rate"].values * fuel, 1.0, None),
            np.clip(ev_df["phys_v3"].values, 1.0, None),
            np.clip(ev_df["phys_v3"].values + z_surch, 1.0, None),
            np.clip(ev_df["phys_v3_res"].values, 1.0, None),
            np.clip(ev_df["v12_xpel_div_eff_k"].values, 1.0, None),
            np.clip(anc_ev * np.exp(q35_accum), 1.0, None),
            np.clip(anc_ev * np.exp(q55_accum), 1.0, None),
        ])
    return piv.bayes_discrete_mape_decision(probs_u, vals_u)


def fit_v13_quantile_continuous(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: List[str],
    n_folds: int = 5,
    seed: int = 231,
) -> np.ndarray:
    """
    2021-Normalized 7-Quantile Continuous Bayes-MAPE Regressor (Native-Cat LightGBM + CatBoost).
    Completely different paradigm from discrete-regime classifiers for maximum ensemble diversity!
    """
    import lightgbm as lgb

    _, _, X_tr_lgb, X_ev_lgb, _ = v6.prepare_categorical_frames(tr_df, ev_df, num_cols)
    X_tr_np = tr_df[num_cols].fillna(-999.0).values.astype(float)
    X_ev_np = ev_df[num_cols].fillna(-999.0).values.astype(float)

    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    anc_tr = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log = np.log(np.clip(y_raw / anc_tr, 0.15, 5.50))

    has_2021 = np.sum(tr_df["ID"].values >= CONTRACT_SHIFT_ID) >= 50
    recency = np.where(tr_df["ID"].values >= CONTRACT_SHIFT_ID, 2.50, 1.0) if has_2021 else np.ones(len(tr_df))
    w_asym = np.clip(anc_tr / np.maximum(y_raw, 4.0), 0.25, 5.0) * recency * np.where(y_raw < 4.0, 0.30, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    fold_ids = np.arange(len(tr_df)) % n_folds
    q_preds = np.zeros((len(ev_df), len(QUANTILES)), dtype=float)

    has_cb = True
    try:
        from catboost import CatBoostRegressor
    except ImportError:
        has_cb = False

    for qi, q in enumerate(QUANTILES):
        acc = np.zeros(len(ev_df), dtype=float)
        for f in range(n_folds):
            tr_m, va_m = fold_ids != f, fold_ids == f
            m_l = lgb.LGBMRegressor(
                objective="quantile", alpha=q, n_estimators=950, learning_rate=0.03,
                num_leaves=31, max_depth=6, min_child_samples=25, subsample=0.8,
                colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
                min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
                random_state=seed + qi * 100 + f, verbose=-1,
            )
            m_l.fit(
                X_tr_lgb.iloc[tr_m], y_log[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_tr_lgb.iloc[va_m], y_log[va_m])],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            p_f = np.clip(m_l.predict(X_ev_lgb), -1.8, 1.8)

            if has_cb:
                m_c = CatBoostRegressor(
                    loss_function=f"Quantile:alpha={q}", iterations=650, learning_rate=0.055,
                    depth=6, l2_leaf_reg=6.0, thread_count=-1, random_seed=seed + qi * 100 + f, verbose=0,
                )
                m_c.fit(
                    X_tr_np[tr_m], y_log[tr_m], sample_weight=w_asym[tr_m],
                    eval_set=(X_tr_np[va_m], y_log[va_m]), early_stopping_rounds=45,
                )
                p_c = np.clip(m_c.predict(X_ev_np), -1.8, 1.8)
                p_f = 0.60 * p_f + 0.40 * p_c

            acc += p_f / n_folds
        q_preds[:, qi] = np.clip(anc_ev * np.exp(acc), 1.0, None)

    # Exact Bayes-optimal MAPE decision across the 7 predicted quantiles (1/y weighted median!)
    q_preds = np.sort(q_preds, axis=1)
    # Probability mass weights for quantiles [0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 0.85]
    q_w = np.tile(np.array([0.20, 0.10, 0.10, 0.10, 0.125, 0.15, 0.225]), (len(ev_df), 1))
    return piv.bayes_discrete_mape_decision(q_w, q_preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    t0 = time.time()
    print("=== Loading Raw & External Data (v13 2021-Calibrated Multi-Paradigm Super-Ensemble) ===")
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
    feat_df, v12_cols = v12.add_v12_domain_features(feat_df)

    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols + v12_cols

    # Apply exact 2020 -> 2021 contract normalization on all 11,993 train rows
    factors = v12.compute_contract_shift_factors(tr_all)
    tr_2021 = v12.normalize_training_targets_to_2021(tr_all, factors)
    print(f"2021 Contract Shift Factors: { {k: round(v, 4) for k, v in factors.items()} }")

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

    # 1. Train Model B: 2021-Normalized Diverse XGB+ExtraTrees+MLP Two-Branch Classifier
    print("\n=== [1/2] Training 2021-Normalized Diverse Classifier (XGB + ExtraTrees + Neural MLP) ===")
    t1 = time.time()
    ev_sb = te_all["xpel_in_single_v3"].values == 1
    p_div = np.zeros(len(te_all), dtype=float)
    p_div[ev_sb] = fit_v13_diverse_branch(
        tr_2021[tr_2021["xpel_in_single_v3"] == 1].reset_index(drop=True),
        te_all[ev_sb].reset_index(drop=True), fcols, is_single_branch=True, n_folds=args.folds,
    )
    p_div[~ev_sb] = fit_v13_diverse_branch(
        tr_2021[tr_2021["xpel_in_single_v3"] == 0].reset_index(drop=True),
        te_all[~ev_sb].reset_index(drop=True), fcols, is_single_branch=False, n_folds=args.folds,
    )
    s_div = _save(p_div, Path("submission_v13_diverse.csv"))
    print(f"  Done in {time.time() - t1:.1f}s")

    # 2. Train Model C: 2021-Normalized 7-Quantile Continuous Bayes-MAPE Regressor (LGBM + CatBoost)
    print("\n=== [2/2] Training 2021-Normalized 7-Quantile Continuous Regressor (LGBM + CatBoost) ===")
    t2 = time.time()
    p_q = fit_v13_quantile_continuous(tr_2021, te_all, fcols, n_folds=args.folds)
    s_q = _save(p_q, Path("submission_v13_quantile.csv"))
    print(f"  Done in {time.time() - t2:.1f}s")

    # 3. Build Final 2021-Calibrated Multi-Paradigm 1/y-Weighted Median Super-Ensemble
    print("\n=== Building Final 2021-Calibrated Multi-Paradigm Super-Ensemble ===")
    m = pd.DataFrame({"Tracking Numbers": test_full["Tracking Numbers"].astype(str).str.strip()})
    m = m.merge(s_div.rename(columns={"Predicted Shipping Charge": "p_div"}), on="Tracking Numbers", how="left")
    m = m.merge(s_q.rename(columns={"Predicted Shipping Charge": "p_q"}), on="Tracking Numbers", how="left")

    cols = ["p_div", "p_q"]
    weights = [0.25, 0.20]

    for tag, fname, w in [
        ("v12", "submission_v12.csv", 0.30),
        ("v10wm", "submission_v10_4way_wmedian.csv", 0.25),
    ]:
        p = Path(fname)
        if p.exists():
            df_p = pd.read_csv(p, dtype={"Tracking Numbers": str})
            df_p["Tracking Numbers"] = df_p["Tracking Numbers"].astype(str).str.strip()
            m = m.merge(df_p.rename(columns={"Predicted Shipping Charge": f"p_{tag}"}), on="Tracking Numbers", how="left")
            cols.append(f"p_{tag}")
            weights.append(w)

    assert len(m) == 2807 and m[cols].notna().all().all(), "Alignment check failed!"
    vals = m[cols].values
    w_arr = np.tile(np.array(weights, dtype=float), (len(m), 1))
    wmed_super = piv.bayes_discrete_mape_decision(w_arr, vals)
    _save(wmed_super, Path("submission_v13_super_wmedian.csv"))

    # Also save a clean 65/35 geometric blend of wmed_super + v12_blend_rec as backup
    if Path("submission_v12_blend_rec.csv").exists():
        b_rec = pd.read_csv("submission_v12_blend_rec.csv", dtype={"Tracking Numbers": str})
        b_rec["Tracking Numbers"] = b_rec["Tracking Numbers"].astype(str).str.strip()
        m = m.merge(b_rec.rename(columns={"Predicted Shipping Charge": "p_v12b"}), on="Tracking Numbers", how="left")
        assert m["p_v12b"].notna().all()
        p_combo = np.exp(0.65 * np.log(wmed_super) + 0.35 * np.log(m["p_v12b"].values))
        _save(p_combo, Path("submission_v13_super_geo.csv"))

    print(f"\nTotal v13 runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()