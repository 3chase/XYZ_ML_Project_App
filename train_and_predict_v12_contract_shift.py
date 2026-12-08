"""
XYZ Shipping Cost Prediction Pipeline v12
(2020->2021 Contract Shift Normalization + Censoring-Invariant Hidden Multi-Box + SKU Text Parsing)
===================================================================================================
Forensic audit of `XYZ_Student.xlsx` uncovered THREE major structural shifts between Train and Test
that v1-v11 never corrected:

  1. Exact Jan 20, 2021 Contract Shift at ID >= 10,800 (90% of Train is OLD 2020 contract!):
     - FedEx 2Day dropped -13.3% (-15.9% on Multi-Box: 1.154x -> 0.971x phys_v3)
     - FedEx Standard Overnight dropped -6.3%, Priority Overnight dropped -5.5% (-7.4% MB)
     - FedEx Ground Multi-Box (non-AHS) dropped -3.6% (1.055x -> 1.017x phys_v3)
     - Express Residential Surcharge dropped -50%: +$4.83 -> +$2.42 (exact median & IQR!)
     - Ground Res+DAS shifted: +$6.98 -> +$8.00
     v1-v11 trained 90% on 2020 prices, systematically over-predicting 2021 Express & Multi-Box!
     v12 normalizes pre-10,800 Multi-Box targets into 2021-contract dollars (strictly fit on
     post-10,800 training rows only — zero leakage!) AND calibrates Single-Box surcharge anchors
     strictly from post-10,800 rows.

  2. Right-Censoring of Multi-Box Siblings in Test (`so_pieces == 1` jumps 57.9% -> 69.8%):
     - In Test, 24.5% of rows (687 rows; 35.7% in ID 14,401-14,700) are Hidden Multi-Box
       (`so_pieces == 1` yet `xpel_est / phys_v3 > 1.45`, median 2.46x!).
     - On these rows, `xpel_div_k_v3 = xpel_est / 1` is 2.5x too high (164.7% MAPE!).
     - v12 adds censoring-invariant `implied_pieces = round(xpel_est / max(phys_v3, 8.70))` and
       `xpel_div_implied_k`, and replaces the corrupted `xpel_div_k_v3` anchor in Branch B!

  3. Structured SKU Text Parsing for 13.0% Unseen Test Items (364 Test rows):
     - Extracts SKU family prefix (`XPF`, `XUP`, `XV`, `UP`, `M`, `A`, `P`, `R`, `F`),
       embedded roll width (`24/30/36/40/48/60`), roll length (`10/50/100`), and kit/roll flags.

Validation:
  Evaluates on Holdout 3 (ID 11,401-12,000, n=600 pure 2021-contract rows) with Train <= 11,400
  (which includes 600 real 2021-contract rows, ID 10,801-11,400) so we directly measure the
  unbiased BEFORE vs AFTER lift of 2021 contract normalization!

Usage:
    python train_and_predict_v12_contract_shift.py --data-dir data/raw --output-csv submission_v12.csv
"""

import argparse
import os
import re
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import train_and_predict_v3 as v3
import train_and_predict_v5 as v5
import train_and_predict_v6 as v6
import train_and_predict_pivots as piv
import train_and_predict_v8_specialist as v8
import train_and_predict_v9_specialist as v9

warnings.filterwarnings("ignore")

CONTRACT_SHIFT_ID = 10800


def add_v12_domain_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Add censoring-invariant multi-box features + structured SKU text features
    (so the 13.0% unseen Test Items still carry product family, roll width, and length).
    """
    out = df.copy()

    # 1. Censoring-invariant Multi-Box features (immune to missing sibling rows in Test!)
    phys_safe = np.maximum(out["phys_v3"].values.astype(float), 8.70)
    xpel_est = np.maximum(out["xpel_est"].values.astype(float), 1.0)
    imp_k_cont = np.clip(xpel_est / phys_safe, 0.5, 25.0)
    imp_k = np.clip(np.round(imp_k_cont), 1.0, 20.0)

    out["v12_implied_k_cont"] = imp_k_cont
    out["v12_implied_k"] = imp_k
    out["v12_is_hidden_mb"] = ((out["so_pieces"].values == 1) & (out["xpel_in_single_v3"].values == 0)).astype(float)
    out["v12_eff_k"] = np.where(out["so_pieces"].values >= 2, out["so_pieces"].values, imp_k)
    out["v12_xpel_div_eff_k"] = xpel_est / np.maximum(out["v12_eff_k"].values, 1.0)
    out["v12_ratio_effk_phys"] = np.clip(out["v12_xpel_div_eff_k"].values / phys_safe, 0.2, 4.0)
    out["v12_k_gap"] = np.maximum(imp_k - out["so_pieces"].values, 0.0)

    # 2. Structured SKU / Item text parsing (helps 13.0% unseen Items in Test)
    items = out["Item"].fillna("").astype(str).str.upper().str.strip()
    out["v12_sku_is_xpf"] = items.str.startswith("XPF").astype(float)
    out["v12_sku_is_xup"] = items.str.startswith("XUP").astype(float)
    out["v12_sku_is_xv"] = items.str.startswith("XV").astype(float)
    out["v12_sku_is_up"] = items.str.startswith("UP").astype(float)
    out["v12_sku_is_m"] = items.str.match(r"^M\d").astype(float)
    out["v12_sku_is_a"] = items.str.match(r"^A\d").astype(float)
    out["v12_sku_is_p"] = items.str.match(r"^P\d").astype(float)
    out["v12_sku_is_r"] = items.str.match(r"^R\d").astype(float)
    out["v12_sku_is_stealth"] = items.str.contains("STEALTH|US", regex=True).astype(float)
    out["v12_sku_len"] = items.str.len().astype(float)

    def _parse_roll_width(s: str) -> float:
        m = re.search(r"(?:^|[^0-9])(60|48|40|36|30|24|20|18|12)(?:[^0-9]|$)", s)
        return float(m.group(1)) if m else 0.0

    def _parse_roll_len(s: str) -> float:
        m = re.search(r"-(100|50|25|15|10|6|8)(?:[^0-9]|$)", s)
        return float(m.group(1)) if m else 0.0

    out["v12_sku_roll_w"] = items.map(_parse_roll_width).astype(float)
    out["v12_sku_roll_l"] = items.map(_parse_roll_len).astype(float)

    new_cols = [
        "v12_implied_k_cont", "v12_implied_k", "v12_is_hidden_mb", "v12_eff_k",
        "v12_xpel_div_eff_k", "v12_ratio_effk_phys", "v12_k_gap",
        "v12_sku_is_xpf", "v12_sku_is_xup", "v12_sku_is_xv", "v12_sku_is_up",
        "v12_sku_is_m", "v12_sku_is_a", "v12_sku_is_p", "v12_sku_is_r",
        "v12_sku_is_stealth", "v12_sku_len", "v12_sku_roll_w", "v12_sku_roll_l",
    ]
    return out, new_cols


def compute_contract_shift_factors(tr_df: pd.DataFrame) -> Dict[str, float]:
    """
    Estimate exact 2020 (<10,800) -> 2021 (>=10,800) multiplicative contract shift factors
    STRICTLY from the training DataFrame `tr_df` (zero leakage).
    Falls back to 1.0 if `tr_df` contains fewer than 100 post-10,800 rows.
    """
    old = tr_df[tr_df["ID"] < CONTRACT_SHIFT_ID]
    new = tr_df[tr_df["ID"] >= CONTRACT_SHIFT_ID]
    if len(new) < 100 or len(old) < 500:
        return {}

    factors: Dict[str, float] = {}
    for svc in tr_df["Ship Via"].unique():
        o = old[(old["Ship Via"] == svc) & (old["Actual Shipping cost (FedEx)"] >= 8.0)]
        n = new[(new["Ship Via"] == svc) & (new["Actual Shipping cost (FedEx)"] >= 8.0)]
        if len(n) >= 15 and len(o) >= 50:
            ro = float(np.median(o["Actual Shipping cost (FedEx)"] / np.maximum(o["phys_v3"], 1.0)))
            rn = float(np.median(n["Actual Shipping cost (FedEx)"] / np.maximum(n["phys_v3"], 1.0)))
            # Shrink slightly toward 1.0 for small n to avoid noise
            alpha = min(1.0, len(n) / 60.0)
            factors[svc] = float(np.clip(1.0 + alpha * (rn / ro - 1.0), 0.82, 1.08))
    return factors


def normalize_training_targets_to_2021(tr_df: pd.DataFrame, factors: Dict[str, float]) -> pd.DataFrame:
    """
    Return a copy of `tr_df` where pre-10,800 targets are normalized into 2021-contract dollars:
      - Multi-Box rows (xpel_in_single_v3 == 0): scale Actual by service-level 2021/2020 ratio.
      - Single-Box Express Residential rows (diff in [$3.80, $6.50]): shift Actual by -$2.41
        so the 2020 $4.83 Express Residential surcharge matches the 2021 $2.42 surcharge!
    """
    if not factors:
        return tr_df
    out = tr_df.copy()
    is_old = out["ID"].values < CONTRACT_SHIFT_ID
    y = out["Actual Shipping cost (FedEx)"].values.astype(float).copy()

    # 1. Multi-Box base-rate normalization (only on normal rows >= $8.00)
    is_mb = (out["xpel_in_single_v3"].values == 0) & (y >= 8.0) & is_old
    for svc, mult in factors.items():
        m = is_mb & (out["Ship Via"].values == svc)
        if np.any(m):
            y[m] = np.maximum(y[m] * mult, 8.70 if svc == "FedEx Ground" else 1.0)

    # 2. Single-Box Express Residential surcharge shift ($4.83 -> $2.42)
    is_sb_exp = (out["xpel_in_single_v3"].values == 1) & (out["is_ground"].values == 0) & is_old
    diff = y - out["xpel_est"].values
    m_exp_res = is_sb_exp & (diff >= 3.80) & (diff <= 6.50)
    if np.any(m_exp_res):
        y[m_exp_res] = y[m_exp_res] - 2.41

    out["Actual Shipping cost (FedEx)"] = y
    return out


def fit_v12_branch(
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

    # Give 2021-contract rows (ID >= 10,800) 2.5x recency weight so post-shift patterns dominate
    has_2021 = np.sum(tr_df["ID"].values >= CONTRACT_SHIFT_ID) >= 50
    recency = np.where(tr_df["ID"].values >= CONTRACT_SHIFT_ID, 2.50, 1.0) if has_2021 else np.ones(len(tr_df))
    w_cls = recency / np.mean(recency)

    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.0) * recency * np.where(y_raw < 4.0, 0.30, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    if is_single_branch:
        # Calibrate surcharge offsets from 2021-contract rows when available!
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

        fold_p = np.zeros((len(ev_df), n_cls_tot), dtype=float)
        w_sum = 0.0

        # 1. Native-Cat LightGBM Classifier (45%)
        clf_l = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_c, n_estimators=900, learning_rate=0.03,
            num_leaves=31, max_depth=max_d, min_child_samples=25, subsample=0.8,
            colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
            min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
            random_state=seed + 17 * f, verbose=-1,
        )
        clf_l.fit(
            X_tr_lgb.iloc[tr_m], y_cls[tr_m], sample_weight=w_cls[tr_m],
            eval_set=[(X_tr_lgb.iloc[va_valid], y_cls[va_valid])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_l = clf_l.predict_proba(X_ev_lgb)
        for j, cid in enumerate(clf_l.classes_):
            fold_p[:, int(cid)] += 0.45 * p_l[:, j]
        w_sum += 0.45

        # 2. CatBoost Classifier (30%)
        try:
            from catboost import CatBoostClassifier
            clf_c = CatBoostClassifier(
                loss_function="MultiClass", iterations=650, learning_rate=0.055,
                depth=max_d, l2_leaf_reg=6.0, thread_count=-1, random_seed=seed + 17 * f, verbose=0,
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

        # 3. XGBoost Classifier (25%)
        cls_to_idx = {int(c): i for i, c in enumerate(present_cls)}
        y_tr_i = np.array([cls_to_idx[int(c)] for c in y_cls[tr_m]])
        y_va_i = np.array([cls_to_idx[int(c)] for c in y_cls[va_valid]])
        clf_x = xgb.XGBClassifier(
            objective="multi:softprob", num_class=n_c, n_estimators=700, learning_rate=0.035,
            max_depth=max_d, min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=-1,
            random_state=seed + 17 * f, early_stopping_rounds=45,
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

        # Stage 2: 2-Quantile Continuous Tail (q35 + q55)
        for q, accum in [(0.35, q35_accum), (0.55, q55_accum)]:
            mq = lgb.LGBMRegressor(
                objective="quantile", alpha=q, n_estimators=900, learning_rate=0.03,
                num_leaves=31, max_depth=max_d, min_child_samples=25, subsample=0.8,
                colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0,
                min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
                random_state=seed + int(q * 100) + 17 * f, verbose=-1,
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
        # Censoring-invariant Multi-Box anchors: uses v12_xpel_div_eff_k instead of corrupted xpel_div_k_v3!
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


def run_v12(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: List[str],
    apply_contract_norm: bool = True,
    n_folds: int = 5,
    seed: int = 42,
):
    tr_use = tr_df
    factors: Dict[str, float] = {}
    if apply_contract_norm:
        factors = compute_contract_shift_factors(tr_df)
        tr_use = normalize_training_targets_to_2021(tr_df, factors)

    ev_sb = ev_df["xpel_in_single_v3"].values == 1
    preds = np.zeros(len(ev_df), dtype=float)
    if np.any(ev_sb):
        preds[ev_sb] = fit_v12_branch(
            tr_use[tr_use["xpel_in_single_v3"] == 1].reset_index(drop=True),
            ev_df[ev_sb].reset_index(drop=True), num_cols, is_single_branch=True, n_folds=n_folds, seed=seed,
        )
    if np.any(~ev_sb):
        preds[~ev_sb] = fit_v12_branch(
            tr_use[tr_use["xpel_in_single_v3"] == 0].reset_index(drop=True),
            ev_df[~ev_sb].reset_index(drop=True), num_cols, is_single_branch=False, n_folds=n_folds, seed=seed,
        )
    return preds, factors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v12.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    t0 = time.time()
    print("=== Loading Raw & External Data (v12 Contract-Shift + Censoring-Invariant + SKU Parser) ===")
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
    feat_df, v12_cols = add_v12_domain_features(feat_df)

    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    # Holdout 3 (ID 11,401-12,000): Pure 2021-contract validation with 600 2021-contract rows in Train!
    print("\n=== Holdout 3 (ID 11,401-12,000, Pure 2021 Contract — BEFORE vs AFTER Normalization) ===")
    tr_h3, va_h3, fcols_h3 = v5.add_v5_features_and_oof_te(
        feat_df,
        train_full[train_full["ID"] <= 11400].reset_index(drop=True),
        train_full[train_full["ID"] > 11400].reset_index(drop=True),
        uz_df=uz_df,
    )
    fcols_h3 = fcols_h3 + ["itm_has_colon", "itm_is_TR"] + pkg_cols + v12_cols
    y_h3 = va_h3["Actual Shipping cost (FedEx)"].values
    sb_h3 = va_h3["xpel_in_single_v3"].values == 1

    p_h3_raw, _ = run_v12(tr_h3, va_h3, fcols_h3, apply_contract_norm=False, n_folds=args.folds)
    p_h3_norm, f_h3 = run_v12(tr_h3, va_h3, fcols_h3, apply_contract_norm=True, n_folds=args.folds)
    print(f"  H3 Shift Factors learned from ID 10,801-11,400: { {k: round(v, 4) for k, v in f_h3.items()} }")
    print(f"  WITHOUT 2021 Norm -> Overall: {v3.mape(y_h3, p_h3_raw):.2f}% | SB: {v3.mape(y_h3[sb_h3], p_h3_raw[sb_h3]):.2f}% | MB: {v3.mape(y_h3[~sb_h3], p_h3_raw[~sb_h3]):.2f}% | Normal(>=8): {v3.mape(y_h3[y_h3>=8], p_h3_raw[y_h3>=8]):.2f}%")
    print(f"  WITH    2021 Norm -> Overall: {v3.mape(y_h3, p_h3_norm):.2f}% | SB: {v3.mape(y_h3[sb_h3], p_h3_norm[sb_h3]):.2f}% | MB: {v3.mape(y_h3[~sb_h3], p_h3_norm[~sb_h3]):.2f}% | Normal(>=8): {v3.mape(y_h3[y_h3>=8], p_h3_norm[y_h3>=8]):.2f}%")

    print(f"\n=== Training Final v12 (2021-Normalized) on All {len(train_full):,} Train Rows ===")
    tr_all, te_all, fcols = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    fcols = fcols + ["itm_has_colon", "itm_is_TR"] + pkg_cols + v12_cols
    test_pred, f_all = run_v12(tr_all, te_all, fcols, apply_contract_norm=True, n_folds=args.folds)
    print(f"  Final 2021 Shift Factors (ID 10,801-12,000): { {k: round(v, 4) for k, v in f_all.items()} }")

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

    s12 = _save(test_pred, args.output_csv)

    # Blend 50/50 (geometric) with our 17.4808% record `submission_v10_4way_wmedian.csv`
    rec_path = Path("submission_v10_4way_wmedian.csv")
    if rec_path.exists():
        rec = pd.read_csv(rec_path, dtype={"Tracking Numbers": str})
        rec["Tracking Numbers"] = rec["Tracking Numbers"].astype(str).str.strip()
        m = s12.rename(columns={"Predicted Shipping Charge": "p12"}).merge(
            rec.rename(columns={"Predicted Shipping Charge": "prec"}), on="Tracking Numbers", how="left"
        )
        assert len(m) == 2807 and m["prec"].notna().all()
        # 55% v12 (2021-calibrated) + 45% v10_4way_wmedian (diverse 4-way ensemble)
        b_geo = np.exp(0.55 * np.log(m["p12"].values) + 0.45 * np.log(m["prec"].values))
        _save(b_geo, Path("submission_v12_blend_rec.csv"))

    print(f"\nTotal v12 runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()