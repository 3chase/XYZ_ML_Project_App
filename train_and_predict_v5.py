"""
XYZ Shipping Cost Prediction Pipeline v5
(Bayes-Optimal Quantile-Distribution MAPE + Multiweight/No-AHS Hub Features + US ZIP Density)
==============================================================================================
Key v5 Breakthroughs (building on v4's 18.3699% Test personal best):
  1. Exact Bayes-Optimal MAPE Estimator from Full Conditional Quantile Distributions:
     Instead of guessing a single global quantile (like alpha=0.44), v5 predicts a
     7-quantile conditional distribution `q = [0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80]`
     using CatBoost `MultiQuantile` + LightGBM `quantile` (5-fold early-stopped CV bag).
     For EVERY package i, it computes the exact Bayes-optimal MAPE point estimate:
         y_hat_i* = WeightedMedian( {y_q_k}, weights = {p_k / y_q_k} )
     - Certain rows (narrow quantile spread) stay locked at their exact median (0% bias).
     - Uncertain rows with downside tails (Multiweight <$8, no-AHS 62" rolls) automatically
       shift down to their row-specific MAPE-optimal point!
  2. Installer Hub Multiweight & No-AHS Risk Features (OOF, zero leakage):
     - `te5_zip5_mw_prob`: OOF Ground Multiweight (<$8) rate per ZIP5 (catches XPEL hubs).
     - `te5_zip5_no_ahs_prob`: OOF No-AHS (<$12 on >48" Ground) rate per ZIP5.
     - `te5_zip5_iqr_log_r`: OOF uncertainty spread per ZIP5.
     - `zip_week_cnt`, `zip_week_wt`: weekly shipping volume to each ZIP5.
  3. External US ZIP Demographics (`uszips.csv` auto-downloaded to `data/external/`):
     Adds `zip_log_pop`, `zip_log_density`, and `zip_is_rural` to sharpen Residential/DAS
     predictions on the 7% of Test ZIPs unseen in Train.

Usage:
    python train_and_predict_v5.py --data-dir data/raw --output-csv submission_v5.csv
"""

import argparse
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import train_and_predict_v3 as v3

warnings.filterwarnings("ignore")

QUANTILES = [0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80]
# Midpoint probability masses summing to 1.0 for the 7 quantiles
Q_PROBS = np.array([0.15, 0.10, 0.10, 0.10, 0.125, 0.15, 0.275], dtype=float)

USZIPS_URL = "https://raw.githubusercontent.com/akinniyi/US-Zip-Codes-With-City-State/master/uszips.csv"


def try_fetch_uszips(external_dir: Path, allow_download: bool = True) -> Optional[pd.DataFrame]:
    external_dir.mkdir(parents=True, exist_ok=True)
    fpath = external_dir / "uszips.csv"
    if not fpath.exists() and allow_download:
        try:
            import urllib.request
            req = urllib.request.Request(USZIPS_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
                if len(data) > 50000:
                    fpath.write_bytes(data)
                    print(f"[External] Downloaded uszips.csv ({len(data):,} bytes)")
        except Exception as exc:
            print(f"[External] Skipped uszips.csv ({exc})")
    if fpath.exists() and fpath.stat().st_size > 50000:
        try:
            uz = pd.read_csv(fpath, dtype={"zip": str})
            uz["zip5"] = uz["zip"].astype(str).str.strip().str[:5].str.zfill(5)
            uz = uz.drop_duplicates("zip5").set_index("zip5")
            return uz
        except Exception as exc:
            print(f"[External] Could not parse uszips.csv ({exc})")
    return None


def bayes_optimal_mape_from_quantiles(q_dollar_matrix: np.ndarray, probs: np.ndarray = Q_PROBS) -> np.ndarray:
    """
    Given (N, K) predicted conditional dollar quantiles for each row, compute the exact
    Bayes-optimal MAPE point estimate:
        c* = argmin_c sum_k probs[k] * |c - y_k| / y_k
           = WeightedMedian(y_k, weights = probs[k] / y_k)
    """
    q_sorted = np.sort(np.maximum(q_dollar_matrix, 0.50), axis=1)
    weights = probs[None, :] / q_sorted
    cum_w = np.cumsum(weights, axis=1)
    half_w = 0.5 * cum_w[:, -1:]
    idx = np.argmax(cum_w >= half_w, axis=1)
    return q_sorted[np.arange(len(q_sorted)), idx]


def add_v5_features_and_oof_te(
    feat_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    uz_df: Optional[pd.DataFrame] = None,
    n_folds: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    # Start from all v3 OOF features
    tr, ev = v3.add_v3_oof_target_encodings(tr_df, ev_df, n_folds=n_folds)

    # Weekly hub volume (unsupervised across full dataset)
    week_b = feat_df["Internal ID"] // 20000
    wk_cnt_map = feat_df.groupby([feat_df["zip5"], week_b])["ID"].transform("count")
    wk_wt_map = feat_df.groupby([feat_df["zip5"], week_b])["wt_imp"].transform("sum")
    wk_lookup = pd.DataFrame({"ID": feat_df["ID"], "zip_week_cnt": wk_cnt_map, "zip_week_wt": wk_wt_map}).set_index("ID")

    for d in (tr, ev):
        d["zip_week_cnt"] = d["ID"].map(wk_lookup["zip_week_cnt"]).fillna(1.0)
        d["zip_week_wt"] = d["ID"].map(wk_lookup["zip_week_wt"]).fillna(d["wt_imp"])
        d["hd_minus_gnd_rate"] = d["net_rate_hd"] - d["net_rate"]
        # External US ZIP population & density (if downloaded)
        if uz_df is not None and "population" in uz_df.columns and "density" in uz_df.columns:
            pop = pd.to_numeric(d["zip5"].map(uz_df["population"]), errors="coerce")
            dens = pd.to_numeric(d["zip5"].map(uz_df["density"]), errors="coerce")
            d["zip_log_pop"] = np.log1p(pop.fillna(pop.median()).clip(lower=0))
            d["zip_log_density"] = np.log1p(dens.fillna(dens.median()).clip(lower=0))
            d["zip_is_rural"] = (dens.fillna(1000) < 500).astype(int)
        else:
            d["zip_log_pop"] = -1.0
            d["zip_log_density"] = -1.0
            d["zip_is_rural"] = 0

    # New OOF risk features: Multiweight (<$8) rate, No-AHS (<$12 on >48" Ground) rate, & ZIP5 uncertainty IQR!
    y = tr["Actual Shipping cost (FedEx)"].values
    tr["_mw_flag"] = np.where(tr["is_ground"].values == 1, (y < 8.0).astype(float), np.nan)
    tr["_no_ahs_flag"] = np.where(
        (tr["is_ground"].values == 1) & (tr["ahs_any_dim"].values == 1),
        (y < 12.0).astype(float),
        np.nan,
    )
    tr["_abs_log_err"] = np.abs(np.log(np.clip(y / np.maximum(tr["xpel_plus_zip_surch"].values, 1.0), 0.25, 4.0)))

    fold_ids = np.arange(len(tr)) % n_folds
    for raw_c, out_c, smooth in [
        ("_mw_flag", "te5_zip5_mw_prob", 4.0),
        ("_no_ahs_flag", "te5_zip5_no_ahs_prob", 3.0),
        ("_abs_log_err", "te5_zip5_uncertainty", 4.0),
    ]:
        tr[out_c] = np.nan
        for f in range(n_folds):
            fit_s = tr.loc[fold_ids != f, ["zip5", raw_c]].dropna()
            gm = fit_s[raw_c].mean() if len(fit_s) else 0.0
            st = fit_s.groupby("zip5")[raw_c].agg(["count", "mean"])
            sm = (st["count"] * st["mean"] + smooth * gm) / (st["count"] + smooth)
            tr.loc[fold_ids == f, out_c] = tr.loc[fold_ids == f, "zip5"].map(sm).fillna(gm)
        fit_s = tr[["zip5", raw_c]].dropna()
        gm = fit_s[raw_c].mean() if len(fit_s) else 0.0
        st = fit_s.groupby("zip5")[raw_c].agg(["count", "mean"])
        sm = (st["count"] * st["mean"] + smooth * gm) / (st["count"] + smooth)
        ev[out_c] = ev["zip5"].map(sm).fillna(gm)

    tr.drop(columns=["_mw_flag", "_no_ahs_flag", "_abs_log_err"], inplace=True)

    new_cols = [
        "zip_week_cnt", "zip_week_wt", "hd_minus_gnd_rate",
        "zip_log_pop", "zip_log_density", "zip_is_rural",
        "te5_zip5_mw_prob", "te5_zip5_no_ahs_prob", "te5_zip5_uncertainty",
    ]
    return tr, ev, v3.FEATURE_COLS + new_cols


class NumpyQuantileGBDT(v3.NumpyMapeGBDT):
    """Pure-NumPy Pinball-Loss (Quantile) Histogram GBDT fallback for sandbox verification."""
    def __init__(self, alpha=0.5, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha

    def _w_quantile(self, vals, weights):
        if len(vals) == 0:
            return 0.0
        order = np.argsort(vals)
        v, w = vals[order], weights[order]
        cw = np.cumsum(w)
        idx = np.searchsorted(cw, self.alpha * cw[-1])
        return float(v[min(idx, len(v) - 1)])

    def _build_tree(self, Xb, resid, grad, weights, idx, feat_subset, depth):
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return {"leaf": True, "val": self._w_quantile(resid[idx], weights[idx])}
        g_sub, w_sub = grad[idx], weights[idx]
        total_g, total_w = float(g_sub.sum()), float(w_sub.sum())
        if total_w <= 1e-12:
            return {"leaf": True, "val": 0.0}
        base = (total_g * total_g) / (total_w + 1e-9)
        best_gain, best_feat, best_bin = 0.0, -1, -1
        for f in feat_subset:
            bins = Xb[idx, f]
            n_b = len(self.bin_edges[f]) + 1
            if n_b <= 1: continue
            g_l = np.cumsum(np.bincount(bins, weights=g_sub, minlength=n_b)[:-1])
            w_l = np.cumsum(np.bincount(bins, weights=w_sub, minlength=n_b)[:-1])
            c_l = np.cumsum(np.bincount(bins, minlength=n_b)[:-1])
            valid = (c_l >= self.min_samples_leaf) & ((len(idx) - c_l) >= self.min_samples_leaf)
            if not np.any(valid): continue
            g_r, w_r = total_g - g_l, total_w - w_l
            gains = np.where(valid, (g_l * g_l) / (w_l + 1e-9) + (g_r * g_r) / (w_r + 1e-9) - base, -1.0)
            bi = int(np.argmax(gains))
            if gains[bi] > best_gain:
                best_gain, best_feat, best_bin = float(gains[bi]), int(f), bi
        if best_feat == -1 or best_gain <= 1e-9:
            return {"leaf": True, "val": self._w_quantile(resid[idx], weights[idx])}
        lm = Xb[idx, best_feat] <= best_bin
        return {
            "leaf": False, "feat": best_feat, "bin": best_bin,
            "left": self._build_tree(Xb, resid, grad, weights, idx[lm], feat_subset, depth + 1),
            "right": self._build_tree(Xb, resid, grad, weights, idx[~lm], feat_subset, depth + 1),
        }

    def fit(self, X, y, sample_weight, X_val=None, y_val=None, anchor_val=None, early_stopping_rounds=25):
        rng = np.random.default_rng(self.random_state)
        Xb = self._fit_bins(X)
        n, p = X.shape
        self.init_val = self._w_quantile(y, sample_weight)
        pred = np.full(n, self.init_val, dtype=float)
        self.trees = []
        n_sub, n_col, all_idx = max(1, int(n * self.subsample)), max(1, int(p * self.colsample)), np.arange(n)
        for _ in range(self.n_estimators):
            resid = y - pred
            # Pinball negative gradient: alpha if resid > 0 else (alpha - 1)
            grad = sample_weight * np.where(resid > 0, self.alpha, self.alpha - 1.0)
            tree = self._build_tree(
                Xb, resid, grad, sample_weight,
                rng.choice(all_idx, size=n_sub, replace=False),
                rng.choice(p, size=n_col, replace=False), 0,
            )
            step = np.zeros(n, dtype=float)
            self._predict_tree(tree, Xb, all_idx, step)
            pred += self.learning_rate * step
            self.trees.append(tree)
        return self


def fit_v5_bayes_quantile_bag(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    feature_cols: List[str],
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    X_all = tr_df[feature_cols].fillna(-999.0).values.astype(float)
    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.15, 5.50))

    # Keep Multiweight rows alive (gentle 0.35 weight on <$5) so lower quantiles learn real downside risk!
    w_q = np.where(y_raw < 5.0, 0.35, 1.0)
    w_asym = np.clip(anc_all / np.maximum(y_raw, 5.0), 0.25, 5.0) * np.where(y_raw < 5.0, 0.25, 1.0)
    w_asym = w_asym / np.mean(w_asym)

    X_ev = ev_df[feature_cols].fillna(-999.0).values.astype(float)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)

    fold_ids = np.arange(len(tr_df)) % n_folds
    fold_log_preds = np.zeros(len(X_ev), dtype=float)
    model_accum: Dict[str, np.ndarray] = {}

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        preds_ev, weights = {}, {}

        # 1. LightGBM: 7-Quantile Bayes-Optimal MAPE + Asymmetric L1
        try:
            import lightgbm as lgb

            q_mat = np.zeros((len(X_ev), len(QUANTILES)), dtype=float)
            for qi, q in enumerate(QUANTILES):
                mq = lgb.LGBMRegressor(
                    objective="quantile", alpha=q, n_estimators=1200, learning_rate=0.03,
                    num_leaves=31, max_depth=6, min_child_samples=35,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                    reg_alpha=1.0, reg_lambda=5.0, random_state=seed + 31 * qi + 13 * f, verbose=-1,
                )
                mq.fit(
                    X_all[tr_m], y_log_all[tr_m], sample_weight=w_q[tr_m],
                    eval_set=[(X_all[va_m], y_log_all[va_m])],
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                q_mat[:, qi] = np.clip(anc_ev * np.exp(np.clip(mq.predict(X_ev), -1.8, 1.8)), 0.80, None)
            preds_ev["lgbm_bayes_q"] = bayes_optimal_mape_from_quantiles(q_mat)
            weights["lgbm_bayes_q"] = 0.30

            m_la = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1500, learning_rate=0.025,
                num_leaves=31, max_depth=6, min_child_samples=35,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, random_state=seed + 13 * f, verbose=-1,
            )
            m_la.fit(
                X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_all[va_m], y_log_all[va_m])],
                eval_sample_weight=[w_asym[va_m]],
                callbacks=[lgb.early_stopping(65, verbose=False)],
            )
            preds_ev["lgbm_asym_l1"] = np.clip(anc_ev * np.exp(np.clip(m_la.predict(X_ev), -1.8, 1.8)), 0.80, None)
            weights["lgbm_asym_l1"] = 0.20
        except ImportError:
            pass

        # 2. CatBoost: MultiQuantile (all 7 quantiles in 1 model!) + Asymmetric MAE
        try:
            from catboost import CatBoostRegressor

            q_str = ",".join(f"{q:.2f}" for q in QUANTILES)
            m_cmq = CatBoostRegressor(
                loss_function=f"MultiQuantile:alpha={q_str}",
                iterations=1600, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
                random_seed=seed + 13 * f, verbose=0,
            )
            m_cmq.fit(
                X_all[tr_m], y_log_all[tr_m], sample_weight=w_q[tr_m],
                eval_set=(X_all[va_m], y_log_all[va_m]), early_stopping_rounds=70,
            )
            q_mat_cat = np.clip(anc_ev[:, None] * np.exp(np.clip(m_cmq.predict(X_ev), -1.8, 1.8)), 0.80, None)
            preds_ev["cat_bayes_q"] = bayes_optimal_mape_from_quantiles(q_mat_cat)
            weights["cat_bayes_q"] = 0.25

            m_ca = CatBoostRegressor(
                loss_function="MAE", iterations=1600, learning_rate=0.03,
                depth=6, l2_leaf_reg=8.0, random_seed=seed + 201 + 13 * f, verbose=0,
            )
            m_ca.fit(
                X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=(X_all[va_m], y_log_all[va_m]), early_stopping_rounds=70,
            )
            preds_ev["cat_asym_mae"] = np.clip(anc_ev * np.exp(np.clip(m_ca.predict(X_ev), -1.8, 1.8)), 0.80, None)
            weights["cat_asym_mae"] = 0.15
        except ImportError:
            pass

        # 3. XGBoost Asymmetric L1
        try:
            import xgboost as xgb

            m_xa = xgb.XGBRegressor(
                objective="reg:absoluteerror", n_estimators=1500, learning_rate=0.025,
                max_depth=5, min_child_weight=35, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, tree_method="hist",
                random_state=seed + 13 * f, early_stopping_rounds=65,
            )
            m_xa.fit(
                X_all[tr_m], y_log_all[tr_m], sample_weight=w_asym[tr_m],
                eval_set=[(X_all[va_m], y_log_all[va_m])], verbose=False,
            )
            preds_ev["xgb_asym_l1"] = np.clip(anc_ev * np.exp(np.clip(m_xa.predict(X_ev), -1.8, 1.8)), 0.80, None)
            weights["xgb_asym_l1"] = 0.10
        except ImportError:
            pass

        # 4. Sandbox Fallback: Pure-NumPy 5-Quantile Bayes-Optimal MAPE + Asymmetric GBDT
        if not preds_ev:
            sub_qs = [0.15, 0.30, 0.45, 0.60, 0.78]
            sub_probs = np.array([0.225, 0.15, 0.15, 0.165, 0.31], dtype=float)
            q_mat_np = np.zeros((len(X_ev), len(sub_qs)), dtype=float)
            for qi, q in enumerate(sub_qs):
                mq = NumpyQuantileGBDT(
                    alpha=q, n_estimators=45, learning_rate=0.08, max_depth=4,
                    min_samples_leaf=30, max_bins=32, subsample=0.8, colsample=0.75,
                    random_state=seed + 29 * qi + 13 * f,
                )
                mq.fit(X_all[tr_m], y_log_all[tr_m], w_q[tr_m])
                q_mat_np[:, qi] = np.clip(anc_ev * np.exp(np.clip(mq.predict(X_ev), -1.8, 1.8)), 0.80, None)
            preds_ev["numpy_bayes_q"] = bayes_optimal_mape_from_quantiles(q_mat_np, sub_probs)
            weights["numpy_bayes_q"] = 0.55

            m_na = v3.NumpyMapeGBDT(
                n_estimators=90, learning_rate=0.07, max_depth=5,
                min_samples_leaf=28, max_bins=32, subsample=0.8, colsample=0.75, random_state=seed + 13 * f,
            )
            m_na.fit(X_all[tr_m], y_log_all[tr_m], w_asym[tr_m],
                     X_val=X_all[va_m], y_val=y_raw[va_m], anchor_val=anc_all[va_m], early_stopping_rounds=25)
            preds_ev["numpy_asym"] = np.clip(anc_ev * np.exp(np.clip(m_na.predict(X_ev), -1.8, 1.8)), 0.80, None)
            weights["numpy_asym"] = 0.45

        tot_w = sum(weights.values())
        fold_lp = np.zeros(len(X_ev), dtype=float)
        for k, p in preds_ev.items():
            fold_lp += (weights[k] / tot_w) * np.log(np.maximum(p, 0.80))
            model_accum[k] = model_accum.get(k, np.zeros(len(X_ev))) + np.log(np.maximum(p, 0.80)) / n_folds
        fold_log_preds += fold_lp / n_folds

    return np.clip(np.exp(fold_log_preds), 0.80, None), {k: np.exp(v) for k, v in model_accum.items()}


def main(data_dir: Path, output_csv: Path, allow_download: bool = True, scale: float = 1.0):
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

    uz_df = try_fetch_uszips(external_dir, allow_download=allow_download)
    if uz_df is not None:
        print(f"[External] Loaded US ZIP demographics: {len(uz_df):,} ZIPs (population & density)")

    feat_df = v3.build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips)
    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    # Validation 1: Strict Temporal Holdout (ID 9,601-12,000)
    print("\n=== Validation 1: Strict Temporal Holdout (ID 9,601-12,000) ===")
    tr1, va1, fcols = add_v5_features_and_oof_te(
        feat_df,
        train_full[train_full["ID"] <= 9600].reset_index(drop=True),
        train_full[train_full["ID"] > 9600].reset_index(drop=True),
        uz_df=uz_df,
    )
    y1 = va1["Actual Shipping cost (FedEx)"].values
    p1, m1 = fit_v5_bayes_quantile_bag(tr1, va1, fcols, n_folds=5)
    for mn, mp in m1.items():
        print(f"  [{mn:16s}] 5-Fold Bag MAPE: {v3.mape(y1, mp):.2f}%")
    print(f"  >>> V5 BAYES-QUANTILE Holdout 1 (All):    {v3.mape(y1, p1):.2f}%")
    print(f"  >>> V5 BAYES-QUANTILE Holdout 1 (Normal): {v3.mape(y1[y1 >= 8.0], p1[y1 >= 8.0]):.2f}%")

    # Validation 2: Post-Contract-Shift Holdout (ID 10,801-12,000)
    print("\n=== Validation 2: Post-Contract-Shift Holdout (ID 10,801-12,000) ===")
    tr2, va2, _ = add_v5_features_and_oof_te(
        feat_df,
        train_full[train_full["ID"] <= 10800].reset_index(drop=True),
        train_full[train_full["ID"] > 10800].reset_index(drop=True),
        uz_df=uz_df,
    )
    y2 = va2["Actual Shipping cost (FedEx)"].values
    p2, m2 = fit_v5_bayes_quantile_bag(tr2, va2, fcols, n_folds=5)
    for mn, mp in m2.items():
        print(f"  [{mn:16s}] 5-Fold Bag MAPE: {v3.mape(y2, mp):.2f}%")
    print(f"  >>> V5 BAYES-QUANTILE Holdout 2 (All):    {v3.mape(y2, p2):.2f}%")
    print(f"  >>> V5 BAYES-QUANTILE Holdout 2 (Normal): {v3.mape(y2[y2 >= 8.0], p2[y2 >= 8.0]):.2f}%")

    # Final Production 5-Fold Bayes-Quantile Ensemble on All Train -> Test
    print(f"\n=== Training Final v5 Bayes-Quantile Ensemble on All {len(train_full):,} Train Rows (scale={scale:.3f}) ===")
    tr_all, te_all, _ = add_v5_features_and_oof_te(feat_df, train_full, test_full, uz_df=uz_df)
    test_pred, test_models = fit_v5_bayes_quantile_bag(tr_all, te_all, fcols, n_folds=5)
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
    print(f"\nSaved verified v5 submission to: {output_csv}")
    print(sub.describe().to_string())
    print("\nFirst 5 rows:")
    print(sub.head(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v5.csv"))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    main(args.data_dir, args.output_csv, allow_download=not args.no_download, scale=args.scale)