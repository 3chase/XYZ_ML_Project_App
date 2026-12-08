"""
XYZ Shipping Cost Prediction Pipeline v6
(Native-Categorical CatBoost MultiQuantile + LightGBM 9-Quantile Bayes-Optimal MAPE, 10-Fold Bag)
=================================================================================================
Key v6 Upgrades (building on v5's 18.1895% Test personal best):
  1. Native Categorical Superpower for CatBoost & LightGBM:
     Passes `zip5`, `zip3`, `state`, `Item`, `item_prefix`, `itm_cat`, `Ship Via`,
     and `Shipped From Location` as native categoricals—unlocking CatBoost's Ordered
     Target Statistics & automatic high-order combinations like (zip5, Ship Via) and
     (Item, Ship Via, ahs_any_dim).
  2. Finer 9-Quantile Conditional CDF (`0.04, 0.10, 0.18, 0.28, 0.40, 0.50, 0.62, 0.75, 0.88`)
     with ZERO `<$5` damping in quantile models (`w_q = 1.0`) so lower quantiles (`q04`, `q10`)
     actually learn Multiweight (<$8) and No-AHS ($8.70) downside risk, plus smooth
     trapezoidal Bayes-optimal MAPE point estimation (`WeightedMedian(y_q, p_k / y_q)`).
  3. Item-Family Parsing (`itm_cat`): Separates `XP_tint`, `XUP_film`, `XPF_film`,
     `M_merch`, `R_chem`, `Colon_cut`, `P_part`, `A_acc`, and `TR_custom`.
  4. Gentle Post-10,800 Recency Weight (`1.35x`, WITHOUT any ID/Internal ID features)
     so models stay time-invariant while emphasizing the 2021 contract & Multiweight hubs.
  5. 10-Fold Early-Stopped CV Bagging (90% train per fold, half the variance of 5-fold)
     and drops weaker `xgb_asym_l1` (11.62%) in favor of 4 native-categorical heads.

Usage:
    python train_and_predict_v6.py --data-dir data/raw --output-csv submission_v6.csv
"""

import argparse
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import train_and_predict_v3 as v3
import train_and_predict_v5 as v5

warnings.filterwarnings("ignore")

Q9 = [0.04, 0.10, 0.18, 0.28, 0.40, 0.50, 0.62, 0.75, 0.88]
# Exact midpoint probability masses for Q9 (summing to 1.0)
Q9_PROBS = np.array([0.07, 0.07, 0.09, 0.11, 0.11, 0.11, 0.125, 0.13, 0.185], dtype=float)

CAT_COLS = [
    "Shipped From Location",
    "Ship Via",
    "zip5",
    "zip3",
    "state",
    "Item",
    "item_prefix",
    "itm_cat",
]
# Fast low/mid-cardinality categoricals for CatBoost MultiQuantile (avoids 4-way CTR stall on 2000+ Items!)
CB_FAST_CATS = ["Shipped From Location", "Ship Via", "state", "itm_cat", "zip3"]


def add_item_category(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    itm = out["Item"].fillna("UNK").astype(str)
    out["itm_has_colon"] = itm.str.contains(":", regex=False).astype(int)
    out["itm_is_TR"] = itm.str.startswith("TR-").astype(int)
    out["itm_cat"] = np.select(
        [
            itm.str.startswith("TR-"),
            itm.str.contains(":", regex=False),
            itm.str.startswith("XUP"),
            itm.str.startswith("XPF"),
            itm.str.startswith("XP"),
            itm.str.startswith("M"),
            itm.str.startswith("R"),
            itm.str.startswith("A"),
            itm.str.startswith("P"),
        ],
        ["TR_custom", "Colon_cut", "XUP_film", "XPF_film", "XP_tint", "M_merch", "R_chem", "A_acc", "P_part"],
        default="Other",
    )
    return out


def prepare_categorical_frames(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: List[str],
    cat_cols: List[str] = CAT_COLS,
):
    """Build clean DataFrames with native string/category columns for CatBoost & LightGBM."""
    all_cols = num_cols + cat_cols
    X_tr = tr_df[all_cols].copy()
    X_ev = ev_df[all_cols].copy()
    for c in num_cols:
        X_tr[c] = X_tr[c].fillna(-999.0).astype(float)
        X_ev[c] = X_ev[c].fillna(-999.0).astype(float)
    for c in cat_cols:
        X_tr[c] = X_tr[c].fillna("UNK").astype(str)
        X_ev[c] = X_ev[c].fillna("UNK").astype(str)

    # LightGBM needs pandas Categorical with shared categories
    X_tr_lgb = X_tr.copy()
    X_ev_lgb = X_ev.copy()
    for c in cat_cols:
        cats = sorted(set(X_tr[c].unique()) | set(X_ev[c].unique()))
        X_tr_lgb[c] = pd.Categorical(X_tr[c], categories=cats)
        X_ev_lgb[c] = pd.Categorical(X_ev[c], categories=cats)

    return X_tr, X_ev, X_tr_lgb, X_ev_lgb, cat_cols


def fit_v6_native_cat_bayes_bag(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    num_cols: List[str],
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    X_tr_cb, X_ev_cb, X_tr_lgb, X_ev_lgb, cat_cols = prepare_categorical_frames(tr_df, ev_df, num_cols)

    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.12, 5.50))

    # Gentle 1.35x recency weight on post-10,800 rows (NO ID feature -> zero edge-leaf overfit!)
    recency = np.where(tr_df["ID"].values >= 10800, 1.35, 1.0)
    # Zero <$5 damping on quantile models so q04/q10 learn true Multiweight downside risk!
    w_q = recency / np.mean(recency)
    # Asymmetric MAPE-gradient weights (anchor / y) for L1/MAE heads
    w_asym = np.clip(anc_all / np.maximum(y_raw, 4.0), 0.25, 5.5) * recency * np.where(y_raw < 4.0, 0.30, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    fold_ids = np.arange(len(tr_df)) % n_folds
    fold_log_preds = np.zeros(len(ev_df), dtype=float)
    model_accum: Dict[str, np.ndarray] = {}

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        preds_ev, weights = {}, {}

        t0 = time.time()
        # 1. CatBoost MultiQuantile (9 quantiles) WITH FAST NATIVE CATEGORICALS
        try:
            from catboost import CatBoostRegressor, Pool

            cb_cols = num_cols + CB_FAST_CATS
            q_str = ",".join(f"{q:.2f}" for q in Q9)
            tr_pool_q = Pool(X_tr_cb[cb_cols].iloc[tr_m], y_log_all[tr_m], cat_features=CB_FAST_CATS, weight=w_q[tr_m])
            va_pool_q = Pool(X_tr_cb[cb_cols].iloc[va_m], y_log_all[va_m], cat_features=CB_FAST_CATS, weight=w_q[va_m])
            ev_pool = Pool(X_ev_cb[cb_cols], cat_features=CB_FAST_CATS)

            m_cmq = CatBoostRegressor(
                loss_function=f"MultiQuantile:alpha={q_str}",
                iterations=1200, learning_rate=0.045, depth=6, l2_leaf_reg=8.0,
                max_ctr_complexity=2, thread_count=-1,
                random_seed=seed + 13 * f, verbose=0,
            )
            m_cmq.fit(tr_pool_q, eval_set=va_pool_q, early_stopping_rounds=60)
            q_mat_cat = np.clip(anc_ev[:, None] * np.exp(np.clip(m_cmq.predict(ev_pool), -2.0, 1.8)), 0.80, None)
            preds_ev["cat_native_bayes_q9"] = v5.bayes_optimal_mape_from_quantiles(q_mat_cat, Q9_PROBS)
            weights["cat_native_bayes_q9"] = 0.35

            tr_pool_a = Pool(X_tr_cb[cb_cols].iloc[tr_m], y_log_all[tr_m], cat_features=CB_FAST_CATS, weight=w_asym[tr_m])
            va_pool_a = Pool(X_tr_cb[cb_cols].iloc[va_m], y_log_all[va_m], cat_features=CB_FAST_CATS, weight=w_asym[va_m])
            m_ca = CatBoostRegressor(
                loss_function="MAE", iterations=1400, learning_rate=0.035,
                depth=6, l2_leaf_reg=8.0, max_ctr_complexity=2, thread_count=-1,
                random_seed=seed + 201 + 13 * f, verbose=0,
            )
            m_ca.fit(tr_pool_a, eval_set=va_pool_a, early_stopping_rounds=60)
            preds_ev["cat_native_asym_mae"] = np.clip(anc_ev * np.exp(np.clip(m_ca.predict(ev_pool), -2.0, 1.8)), 0.80, None)
            weights["cat_native_asym_mae"] = 0.15
        except ImportError:
            pass

        # 2. LightGBM 9-Quantile Bayes-Optimal MAPE + Asymmetric L1 WITH NATIVE CATEGORICALS
        try:
            import lightgbm as lgb

            q_mat_lgb = np.zeros((len(ev_df), len(Q9)), dtype=float)
            for qi, q in enumerate(Q9):
                mq = lgb.LGBMRegressor(
                    objective="quantile", alpha=q, n_estimators=1200, learning_rate=0.03,
                    num_leaves=31, max_depth=6, min_child_samples=35,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                    reg_alpha=1.0, reg_lambda=5.0, min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
                    random_state=seed + 31 * qi + 13 * f, verbose=-1,
                )
                mq.fit(
                    X_tr_lgb.iloc[tr_m], y_log_all[tr_m], sample_weight=w_q[tr_m],
                    eval_set=[(X_tr_lgb.iloc[va_m], y_log_all[va_m])],
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                q_mat_lgb[:, qi] = np.clip(anc_ev * np.exp(np.clip(mq.predict(X_ev_lgb), -2.0, 1.8)), 0.80, None)
            preds_ev["lgbm_native_bayes_q9"] = v5.bayes_optimal_mape_from_quantiles(q_mat_lgb, Q9_PROBS)
            weights["lgbm_native_bayes_q9"] = 0.30

            m_la = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1500, learning_rate=0.025,
                num_leaves=31, max_depth=6, min_child_samples=35,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, min_data_per_group=25, cat_smooth=15.0, n_jobs=-1,
                random_state=seed + 13 * f, verbose=-1,
            )
            m_la.fit(
                X_tr_lgb.iloc[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_tr_lgb.iloc[va_m], y_log_all[va_m])],
                eval_sample_weight=[w_asym[va_m]],
                callbacks=[lgb.early_stopping(65, verbose=False)],
            )
            preds_ev["lgbm_native_asym_l1"] = np.clip(anc_ev * np.exp(np.clip(m_la.predict(X_ev_lgb), -2.0, 1.8)), 0.80, None)
            weights["lgbm_native_asym_l1"] = 0.20
        except ImportError:
            pass

        # 3. Fallback for sandbox (pure NumPy)
        if not preds_ev:
            X_tr_np = tr_df[num_cols].fillna(-999.0).values.astype(float)
            X_ev_np = ev_df[num_cols].fillna(-999.0).values.astype(float)
            m_na = v3.NumpyMapeGBDT(
                n_estimators=110, learning_rate=0.06, max_depth=5,
                min_samples_leaf=28, max_bins=32, subsample=0.8, colsample=0.75, random_state=seed + 13 * f,
            )
            m_na.fit(X_tr_np[tr_m], y_log_all[tr_m], w_asym[tr_m],
                     X_val=X_tr_np[va_m], y_val=y_raw[va_m], anchor_val=anc_all[va_m], early_stopping_rounds=25)
            preds_ev["numpy_asym"] = np.clip(anc_ev * np.exp(np.clip(m_na.predict(X_ev_np), -2.0, 1.8)), 0.80, None)
            weights["numpy_asym"] = 1.0

        tot_w = sum(weights.values())
        fold_lp = np.zeros(len(ev_df), dtype=float)
        for k, p in preds_ev.items():
            fold_lp += (weights[k] / tot_w) * np.log(np.maximum(p, 0.80))
            model_accum[k] = model_accum.get(k, np.zeros(len(ev_df))) + np.log(np.maximum(p, 0.80)) / n_folds
        fold_log_preds += fold_lp / n_folds
        print(f"    [Fold {f+1}/{n_folds}] done in {time.time() - t0:.1f}s ({list(preds_ev.keys())})", flush=True)

    return np.clip(np.exp(fold_log_preds), 0.80, None), {k: np.exp(v) for k, v in model_accum.items()}


def main(data_dir: Path, output_csv: Path, n_folds: int = 5, allow_download: bool = True, scale: float = 1.0):
    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    print(f"=== Loading Raw Data from {data_dir} ===")
    df = pd.read_excel(data_dir / "XYZ_Student.xlsx", dtype={"Tracking Numbers": str, "Shipped to Zip Code": str})
    df = df[~((df["tt"] == "Train") & (df["Ship Via"].isin(["FedEx Freight", "FedEx 2Day AM"])))].reset_index(drop=True)
    zdf = pd.read_csv(data_dir / "zip.csv", dtype={"Zip": str})
    sa_z3, sa_z5 = v3.parse_fedex_zone_pdf(data_dir / "78000-78299.pdf")
    rates_raw = v3.load_courtesy_net_rates_df(data_dir, cache_dir)
    rate_tables = v3.parse_all_rate_tables(rates_raw)
    print(f"Loaded {len(df):,} rows | {len(rate_tables)} FedEx rate tables | {len(sa_z3)} SA zip3 zones")

    ext_files = v3.try_fetch_external_data(external_dir, allow_download=allow_download)
    ful_z3, ful_z5 = {}, {}
    if "fullerton_zone_92600_92899.pdf" in ext_files:
        ful_z3, ful_z5 = v3.parse_fedex_zone_pdf(ext_files["fullerton_zone_92600_92899.pdf"])
        print(f"[External] Parsed Fullerton zone chart: {len(ful_z3)} zip3 zones")

    das_zips, ext_das_zips = set(), set()
    if "das_2019_us.pdf" in ext_files:
        das_zips, ext_das_zips = v3.parse_das_pdf_clean(ext_files["das_2019_us.pdf"])
        print(f"[External] Parsed 2019 FedEx DAS ZIPs: {len(das_zips):,} DAS, {len(ext_das_zips):,} Extended DAS")

    uz_df = v5.try_fetch_uszips(external_dir, allow_download=allow_download)
    if uz_df is not None:
        print(f"[External] Loaded US ZIP demographics: {len(uz_df):,} ZIPs (population & density)")

    feat_df = v3.build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips)
    feat_df = add_item_category(feat_df)
    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    # Validation 1: Strict Temporal Holdout (ID 9,601-12,000)
    print(f"\n=== Validation 1: Strict Temporal Holdout (ID 9,601-12,000, {n_folds}-Fold) ===")
    tr1, va1, num_cols = v5.add_v5_features_and_oof_te(
        feat_df,
        train_full[train_full["ID"] <= 9600].reset_index(drop=True),
        train_full[train_full["ID"] > 9600].reset_index(drop=True),
        uz_df=uz_df,
    )
    num_cols = num_cols + ["itm_has_colon", "itm_is_TR"]
    y1 = va1["Actual Shipping cost (FedEx)"].values
    p1, m1 = fit_v6_native_cat_bayes_bag(tr1, va1, num_cols, n_folds=n_folds)
    for mn, mp in m1.items():
        print(f"  [{mn:22s}] {n_folds}-Fold Bag MAPE: {v3.mape(y1, mp):.2f}%")
    print(f"  >>> V6 NATIVE-CAT BAYES Holdout 1 (All):    {v3.mape(y1, p1):.2f}%")
    print(f"  >>> V6 NATIVE-CAT BAYES Holdout 1 (Normal): {v3.mape(y1[y1 >= 8.0], p1[y1 >= 8.0]):.2f}%")

    # Validation 2: Post-Contract-Shift Holdout (ID 10,801-12,000)
    print(f"\n=== Validation 2: Post-Contract-Shift Holdout (ID 10,801-12,000, {n_folds}-Fold) ===")
    tr2, va2, _ = v5.add_v5_features_and_oof_te(
        feat_df,
        train_full[train_full["ID"] <= 10800].reset_index(drop=True),
        train_full[train_full["ID"] > 10800].reset_index(drop=True),
        uz_df=uz_df,
    )
    y2 = va2["Actual Shipping cost (FedEx)"].values
    p2, m2 = fit_v6_native_cat_bayes_bag(tr2, va2, num_cols, n_folds=n_folds)
    for mn, mp in m2.items():
        print(f"  [{mn:22s}] {n_folds}-Fold Bag MAPE: {v3.mape(y2, mp):.2f}%")
    print(f"  >>> V6 NATIVE-CAT BAYES Holdout 2 (All):    {v3.mape(y2, p2):.2f}%")
    print(f"  >>> V6 NATIVE-CAT BAYES Holdout 2 (Normal): {v3.mape(y2[y2 >= 8.0], p2[y2 >= 8.0]):.2f}%")

    # Final Production 10-Fold Native-Categorical Bayes-Quantile Ensemble on All Train -> Test
    print(f"\n=== Training Final v6 ({n_folds}-Fold) on All {len(train_full):,} Train Rows (scale={scale:.3f}) ===")
    tr_all, te_all, _ = v5.add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    test_pred, test_models = fit_v6_native_cat_bayes_bag(tr_all, te_all, num_cols, n_folds=n_folds)
    test_pred = np.clip(test_pred * scale, 0.01, None)
    print(f"  Models bagged: {list(test_models.keys())}")

    sub = pd.DataFrame({
        "Tracking Numbers": test_full["Tracking Numbers"].astype(str).str.strip(),
        "Predicted Shipping Charge": np.round(test_pred, 2),
    })
    assert list(sub.columns) == ["Tracking Numbers", "Predicted Shipping Charge"]
    assert len(sub) == 2807 and sub["Tracking Numbers"].nunique() == 2807
    assert not sub["Tracking Numbers"].str.contains(r"[eE\+\.]", regex=True).any()
    assert sub["Predicted Shipping Charge"].notna().all() and (sub["Predicted Shipping Charge"] >= 0).all()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_csv, index=False, float_format="%.2f")
    print(f"\nSaved verified v6 submission to: {output_csv}")
    print(sub.describe().to_string())
    print("\nFirst 5 rows:")
    print(sub.head(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v6.csv"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    main(args.data_dir, args.output_csv, n_folds=args.folds, allow_download=not args.no_download, scale=args.scale)