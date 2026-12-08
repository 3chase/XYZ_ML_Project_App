"""
XYZ Shipping Cost Prediction Pipeline v3 (Carrier-Physics + Dual-Head MAPE Ensemble)
====================================================================================
Key v3 Upgrades:
  1. Tracking-Prefix Markup Fix (`tn2 == '13'`): Discovered that `13...` tracking
     numbers (25 rows in Test) have ZERO 20% markup (`XPEL Shipping Rate == 1.00 * Actual`),
     whereas `39...` have `1.20 * Actual`.
  2. Hazmat / Dangerous Goods & Packaging-AHS Interaction: Adds `(Item, is_ground)` and
     `(Item, Ship Via)` OOF target encodings so Express Hazmat items (`R1364`, `R1372`,
     +$105-$115 on Express only!) aren't averaged out by Ground rows.
  3. Widened Residual Clip (`[-1.5, +1.8]`) & Removed `$8.50` Hard Floor (`clip >= $1.00`):
     Allows the model to predict both Express Hazmat ($130-$160) and Ground Multiweight (<$8).
  4. `Created From` Sales-Order Overlap Encoding: Uses realized Train `Actual/phys` ratio
     for the 65 Test rows whose `Created From` sales order already shipped pieces in Train.
  5. Fixed 5-digit Fullerton Zone PDF Parser (`92600-92899.pdf`) + Clean 2019 DAS ZIP Parser
     + `0.00`-inch dimension cleaning + Step 6 exclusion of `FedEx Freight` / `FedEx 2Day AM`.
  6. Dual-Head 5-Fold Early-Stopped CV Bagging: Blends Log-Ratio L1 models (LightGBM +
     CatBoost + XGBoost around `xpel_plus_zip_surch`) with Direct MAPE models
     (`LGBMRegressor(objective='mape')` + `CatBoostRegressor(loss_function='MAPE')`).
  7. Optional `--scale` multiplier flag for fast leaderboard calibration diagnostics.

Usage:
    python train_and_predict_v3.py --data-dir data/raw --output-csv submission_v3.csv
"""

import argparse
import os
import re
import subprocess
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =============================================================================
# 1. METRICS & UTILITIES
# =============================================================================
def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1e-6)) * 100.0)


def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum_w = np.cumsum(w)
    return float(v[min(np.searchsorted(cum_w, 0.5 * cum_w[-1]), len(v) - 1)])


# =============================================================================
# 2. EXTERNAL PUBLIC FEDEX DATA (DAS ZIPS + FULLERTON 5-DIGIT ZONE CHART)
# =============================================================================
FEDEX_EXTERNAL_URLS = {
    "das_2019_us.pdf": (
        "https://www.fedex.com/content/dam/fedex/international/rates/"
        "Fedex-cross-border-e-commerce-delivery-area-surcharge-zip-codes-"
        "(applicable-for-US-destination).pdf"
    ),
    "fullerton_zone_92600_92899.pdf": (
        "https://www.fedex.com/ratetools/documents2/92600-92899.pdf"
    ),
}


def try_fetch_external_data(external_dir: Path, allow_download: bool = True) -> Dict[str, Path]:
    external_dir.mkdir(parents=True, exist_ok=True)
    found: Dict[str, Path] = {}
    for fname, url in FEDEX_EXTERNAL_URLS.items():
        fpath = external_dir / fname
        if fpath.exists() and fpath.stat().st_size > 1000:
            found[fname] = fpath
            continue
        if not allow_download:
            continue
        try:
            import urllib.request
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
                if len(data) > 1000 and data[:4] == b"%PDF":
                    fpath.write_bytes(data)
                    found[fname] = fpath
                    print(f"[External] Downloaded {fname} ({len(data):,} bytes)")
        except Exception as exc:
            print(f"[External] Skipped {fname} ({exc})")
    return found


def parse_das_pdf_clean(pdf_path: Path) -> Tuple[set, set]:
    """Parse Contiguous DAS and Extended DAS ZIPs cleanly (skipping TOC page 1)."""
    import pypdf
    das_zips, ext_zips = set(), set()
    reader = pypdf.PdfReader(str(pdf_path))
    mode = "das"
    for p_idx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        if p_idx == 0 and len(re.findall(r"\b\d{5}\b", txt)) < 20:
            continue  # Skip cover / table-of-contents page
        head = txt[:400].lower()
        if "extended" in head and "contiguous" in head:
            mode = "ext"
        elif "contiguous u.s." in head and "extended" not in head:
            mode = "das"
        elif "alaska" in head or "hawaii" in head:
            mode = "akhi"
        for m in re.finditer(r"\b(\d{5})(?:-(\d{5}))?\b", txt):
            z1, z2 = int(m.group(1)), int(m.group(2)) if m.group(2) else int(m.group(1))
            if z2 - z1 > 500:
                continue
            target = ext_zips if mode == "ext" else das_zips
            for z in range(z1, z2 + 1):
                target.add(f"{z:05d}")
    return das_zips, ext_zips


def parse_fedex_zone_pdf(pdf_path: Path):
    """Supports both legacy 3-digit (2013 SA) and modern 5-digit (2022+ Fullerton) zone PDFs."""
    import pypdf
    reader = pypdf.PdfReader(str(pdf_path))
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    zone3, zone5 = {}, {}
    for line in text.splitlines():
        line = line.strip()
        m3 = re.match(r"^(\d{3})(?:-(\d{3}))?\s+(\d+|NA)(?:\s+(\d+|NA))?$", line)
        if m3:
            z1, z2, v1, v2 = m3.groups()
            s, e = int(z1), int(z2) if z2 else int(z1)
            ez = None if v1 == "NA" else int(v1)
            gz = ez if v2 is None else (None if v2 == "NA" else int(v2))
            for z in range(s, e + 1):
                zone3[f"{z:03d}"] = (ez, gz)
            continue
        m5_single = re.match(r"^(\d{5})-(\d{5})\s+(\d+|NA)$", line)
        if m5_single:
            z1, z2, v1 = m5_single.groups()
            s3, e3 = int(z1[:3]), int(z2[:3])
            ez = None if v1 == "NA" else int(v1)
            for z in range(s3, e3 + 1):
                zone3[f"{z:03d}"] = (ez, ez)
            continue
        m5 = re.match(r"^(\d{5})(?:-(\d{5}))?\s+(\d+|NA)\s+(\d+|NA)$", line)
        if m5:
            z1, z2, v1, v2 = m5.groups()
            s, e = int(z1), int(z2) if z2 else int(z1)
            if e - s > 500:
                continue
            ez = None if v1 == "NA" else int(v1)
            gz = None if v2 == "NA" else int(v2)
            for z in range(s, e + 1):
                zone5[f"{z:05d}"] = (ez, gz)
    return zone3, zone5


def load_courtesy_net_rates_df(data_dir: Path, cache_dir: Path) -> pd.DataFrame:
    for p in (
        data_dir / "Courtesy-Net-Rates-6732336-English.xlsx",
        cache_dir / "Courtesy-Net-Rates-6732336-English.xlsx",
    ):
        if p.exists():
            return pd.read_excel(p, sheet_name="Report", header=None)
    xlsb_path = data_dir / "Courtesy-Net-Rates-6732336-English.xlsb"
    if not xlsb_path.exists():
        raise FileNotFoundError(f"Could not find Courtesy-Net-Rates in {data_dir}")
    try:
        return pd.read_excel(xlsb_path, sheet_name="Report", header=None, engine="pyxlsb")
    except Exception:
        pass
    cache_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "xlsx", "--outdir", str(cache_dir), str(xlsb_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return pd.read_excel(cache_dir / "Courtesy-Net-Rates-6732336-English.xlsx", sheet_name="Report", header=None)


def parse_all_rate_tables(rates_raw: pd.DataFrame) -> Dict[str, Dict[Tuple[int, int], float]]:
    def _find_row(label: str) -> Optional[int]:
        for r in range(len(rates_raw)):
            v = rates_raw.iloc[r, 0]
            if pd.notna(v) and str(v).strip() == label:
                return r
        return None

    def _parse_block(start_row: int, is_ground: bool = False):
        header_row = next(
            (r for r in range(start_row, min(start_row + 30, len(rates_raw)))
             if str(rates_raw.iloc[r, 0]).strip() == "lbs."), None,
        )
        if header_row is None:
            return {}
        zones = []
        for c in range(1, rates_raw.shape[1]):
            val = rates_raw.iloc[header_row, c]
            if pd.notna(val):
                try:
                    zones.append((c, int(float(str(val).strip()))))
                except ValueError:
                    pass
        table, in_pkg = {}, is_ground
        for r in range(header_row + 1, min(header_row + 170, len(rates_raw))):
            w_raw = rates_raw.iloc[r, 0]
            if pd.isna(w_raw):
                continue
            w_str = str(w_raw).strip()
            if w_str == "Package":
                in_pkg = True
                continue
            if w_str.startswith(("Net rates", "FedEx", "Ground")):
                if len(table) > 50:
                    break
                continue
            if not in_pkg:
                continue
            try:
                w = int(round(float(w_str)))
            except ValueError:
                continue
            for c, z in zones:
                v = rates_raw.iloc[r, c]
                if pd.notna(v):
                    try:
                        table[(w, z)] = float(str(v).strip().replace("+", "").replace(",", "").replace("$", ""))
                    except ValueError:
                        pass
        return table

    specs = [
        ("FedEx First Overnight", "FedEx First Overnight", False),
        ("FedEx Priority Overnight", "FedEx Priority Overnight", False),
        ("FedEx Standard Overnight", "FedEx Standard Overnight", False),
        ("FedEx 2Day AM", "FedEx 2Day A.M.", False),
        ("FedEx 2Day", "FedEx 2Day", False),
        ("FedEx Express Saver", "FedEx Express Saver", False),
        ("FedEx Ground", "Ground Domestic Single Piece ( IB,OB,RB,3P )", True),
        ("FedEx Home Delivery", "Home Delivery Domestic Single Piece ( OB,3P )", True),
    ]
    tables = {}
    for key, label, is_g in specs:
        r = _find_row(label)
        if r is not None:
            tables[key] = _parse_block(r, is_ground=is_g)
    if "FedEx Priority Overnight" in tables:
        tables["FedEx Priority Overnight Sat"] = tables["FedEx Priority Overnight"]
    return tables


def lookup_rate(rate_tables: dict, sv: str, wt: float, z: float) -> float:
    if sv not in rate_tables or pd.isna(wt) or pd.isna(z):
        return np.nan
    tbl = rate_tables[sv]
    wi, zi = int(np.clip(round(wt), 1, 150)), int(round(z))
    if (wi, zi) in tbl:
        return tbl[(wi, zi)]
    for dz in (0, -1, 1, -2, 2, -3, 3):
        if (wi, zi + dz) in tbl:
            return tbl[(wi, zi + dz)]
    return np.nan


def dist_to_fedex_zone(dist_miles: float, state: str, is_ground: bool) -> int:
    if state == "AK":
        return 17 if is_ground else 9
    if state == "HI":
        return 9 if is_ground else 10
    if pd.isna(dist_miles):
        return 5
    for lim, z in ((150, 2), (300, 3), (600, 4), (1000, 5), (1400, 6), (1800, 7)):
        if dist_miles <= lim:
            return z
    return 8


# =============================================================================
# 3. FEATURE ENGINEERING (v3: TRACKING PREFIX + ZERO-DIM CLEAN + HAZMAT + SO OVERLAP)
# =============================================================================
def build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips):
    out = df.copy()

    # Tracking-number prefix signal (`13...` has ZERO 20% markup: XPEL == 1.00 * Actual!)
    tn_str = out["Tracking Numbers"].astype(str).str.strip()
    out["tn_is_13"] = tn_str.str.startswith("13").astype(int)
    out["tn_is_39"] = tn_str.str.startswith("39").astype(int)
    out["tn_is_other"] = ((out["tn_is_13"] == 0) & (out["tn_is_39"] == 0)).astype(int)

    # Geography & Zones
    raw_zip = out["Shipped to Zip Code"].astype(str).str.strip()
    out["is_zip_plus4"] = (raw_zip.str.len() > 5).astype(int)
    out["zip5"] = raw_zip.str[:5].str.zfill(5)
    out["zip3"] = out["zip5"].str[:3]
    out["zip1"] = out["zip5"].str[:1].astype(int)

    zdf_c = zdf.copy()
    zdf_c["zip5"] = zdf_c["Zip"].astype(str).str.strip().str.zfill(5)
    zdf_c = zdf_c.drop_duplicates("zip5").set_index("zip5")
    zdf_c["zip3"] = zdf_c.index.str[:3]
    z3_coords = zdf_c.groupby("zip3")[["Latitude", "Longitude"]].mean()
    z3_state = zdf_c.groupby("zip3")["State"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "UNK")

    out["lat"] = out["zip5"].map(zdf_c["Latitude"]).fillna(out["zip3"].map(z3_coords["Latitude"])).fillna(37.0)
    out["lon"] = out["zip5"].map(zdf_c["Longitude"]).fillna(out["zip3"].map(z3_coords["Longitude"])).fillna(-95.0)
    out["state"] = out["zip5"].map(zdf_c["State"]).fillna(out["zip3"].map(z3_state)).fillna("UNK")
    out["is_ak_hi"] = out["state"].isin(["AK", "HI"]).astype(int)

    sa_lat, sa_lon = float(zdf_c.loc["78219", "Latitude"]), float(zdf_c.loc["78219", "Longitude"])
    ful_lat, ful_lon = float(zdf_c.loc["92831", "Latitude"]), float(zdf_c.loc["92831", "Longitude"])
    out["is_fullerton"] = (out["Shipped From Location"] == "Fullerton").astype(int)
    orig_lat = np.where(out["is_fullerton"] == 1, ful_lat, sa_lat)
    orig_lon = np.where(out["is_fullerton"] == 1, ful_lon, sa_lon)
    out["dist_miles"] = haversine_miles(orig_lat, orig_lon, out["lat"], out["lon"])
    out["dist_to_sa"] = haversine_miles(sa_lat, sa_lon, out["lat"], out["lon"])
    out["dist_to_ful"] = haversine_miles(ful_lat, ful_lon, out["lat"], out["lon"])

    out["is_ground"] = (out["Ship Via"] == "FedEx Ground").astype(int)
    out["is_sat"] = (out["Ship Via"] == "FedEx Priority Overnight Sat").astype(int)
    out["is_overnight"] = out["Ship Via"].str.contains("Overnight", na=False).astype(int)
    out["is_2day"] = out["Ship Via"].str.contains("2Day", na=False).astype(int)
    out["is_saver"] = (out["Ship Via"] == "FedEx Express Saver").astype(int)
    out["is_first_on"] = (out["Ship Via"] == "FedEx First Overnight").astype(int)

    zones = []
    for loc, z5, z3, d, st, g in zip(
        out["Shipped From Location"], out["zip5"], out["zip3"], out["dist_miles"], out["state"], out["is_ground"]
    ):
        z = None
        if loc == "San Antonio":
            if z5 in sa_z5: z = sa_z5[z5][1 if g else 0]
            elif z3 in sa_z3: z = sa_z3[z3][1 if g else 0]
        elif loc == "Fullerton" and (ful_z3 or ful_z5):
            if z5 in ful_z5: z = ful_z5[z5][1 if g else 0]
            elif z3 in ful_z3: z = ful_z3[z3][1 if g else 0]
        if z is None:
            z = dist_to_fedex_zone(d, st, bool(g))
        zones.append(z)
    out["zone"] = np.asarray(zones, dtype=float)
    out["is_ext_das_pdf"] = out["zip5"].isin(ext_das_zips).astype(int) if ext_das_zips else 0
    out["is_das_pdf"] = out["zip5"].isin(das_zips).astype(int) if das_zips else 0

    # Clean 0.00 dims as NaN before 3-tier imputation
    for c in ["Stock Box Item Height", "Stock Box Item Length", "Stock Box Item Width",
              "Item Height", "Item Length", "Item Width"]:
        out.loc[out[c] == 0, c] = np.nan

    out["miss_box"] = out["Stock Box Item Length"].isna().astype(int)
    out["miss_wt"] = out["Gross Weight of Item Fulfillment"].isna().astype(int)
    out["miss_item_dim"] = out["Item Length"].isna().astype(int)

    item_str = out["Item"].fillna("UNK").astype(str).str.strip()
    out["item_prefix"] = item_str.str.extract(r"^([A-Za-z]+)", expand=False).fillna("UNK")
    out["item_num1"] = pd.to_numeric(item_str.str.extract(r"(\d+)", expand=False), errors="coerce").fillna(-1)
    # Explicit Hazmat liquid/gel SKU flag (`R1364*`, `R1372*` -> +$105-$115 Dangerous Goods on Express!)
    out["is_hazmat_sku"] = item_str.str.startswith(("R1364", "R1372")).astype(int)
    out["is_hazmat_express"] = ((out["is_hazmat_sku"] == 1) & (out["is_ground"] == 0)).astype(int)

    for box_c, item_c in [
        ("Stock Box Item Height", "Item Height"),
        ("Stock Box Item Length", "Item Length"),
        ("Stock Box Item Width", "Item Width"),
    ]:
        s = out[box_c].fillna(out[item_c])
        s = s.fillna(out.groupby("Item")[box_c].transform("median"))
        s = s.fillna(out.groupby("item_prefix")[box_c].transform("median"))
        out[box_c + "_imp"] = s.fillna(s.median())

    wt = out["Gross Weight of Item Fulfillment"].copy()
    wt = wt.fillna(out.groupby("Item")["Gross Weight of Item Fulfillment"].transform("median"))
    wt = wt.fillna(out.groupby("item_prefix")["Gross Weight of Item Fulfillment"].transform("median"))
    out["wt_imp"] = wt.fillna(wt.median()).clip(lower=0.05)

    dims_sorted = np.sort(
        out[["Stock Box Item Height_imp", "Stock Box Item Length_imp", "Stock Box Item Width_imp"]].values, axis=1
    )
    out["dim_min"], out["dim_mid"], out["dim_max"] = dims_sorted[:, 0], dims_sorted[:, 1], dims_sorted[:, 2]
    out["box_vol"] = out["dim_min"] * out["dim_mid"] * out["dim_max"]
    out["girth_plus_len"] = out["dim_max"] + 2.0 * (out["dim_mid"] + out["dim_min"])
    out["dim_wt"] = out["box_vol"] / 194.0
    out["bill_wt"] = np.ceil(np.maximum(out["wt_imp"], out["dim_wt"])).clip(lower=1, upper=150)
    out["wt_ceil"] = np.ceil(out["wt_imp"]).clip(lower=1, upper=150)
    out["is_dim_weighted"] = (out["dim_wt"] > out["wt_imp"]).astype(int)
    out["dim_minus_wt"] = out["dim_wt"] - out["wt_imp"]
    out["density"] = out["wt_imp"] / np.maximum(out["box_vol"], 1.0)

    out["ahs_dim_48"] = (out["dim_max"] > 48.0).astype(int)
    out["ahs_dim_30"] = (out["dim_mid"] > 30.0).astype(int)
    out["ahs_girth_105"] = (out["girth_plus_len"] > 105.0).astype(int)
    out["ahs_any_dim"] = ((out["ahs_dim_48"] == 1) | (out["ahs_dim_30"] == 1) | (out["ahs_girth_105"] == 1)).astype(int)
    out["ahs_wt_50"] = (out["wt_imp"] > 50.0).astype(int)
    out["oversize_flag"] = ((out["dim_max"] > 96.0) | (out["girth_plus_len"] > 130.0)).astype(int)

    out["net_rate"] = [lookup_rate(rate_tables, sv, w, z) for sv, w, z in zip(out["Ship Via"], out["bill_wt"], out["zone"])]
    out["net_rate_wt_only"] = [lookup_rate(rate_tables, sv, w, z) for sv, w, z in zip(out["Ship Via"], out["wt_ceil"], out["zone"])]
    out["net_rate_hd"] = [
        lookup_rate(rate_tables, "FedEx Home Delivery" if g else sv, w, z)
        for sv, g, w, z in zip(out["Ship Via"], out["is_ground"], out["bill_wt"], out["zone"])
    ]
    # Correct XPEL markup divisor: 1.00 for `13...` tracking numbers (and exact $8.70), 1.20 for standard!
    markup_div = np.where((out["tn_is_13"] == 1) | (np.isclose(out["XPEL Shipping Rate"], 8.70, atol=0.02)), 1.00, 1.20)
    out["xpel_est"] = out["XPEL Shipping Rate"] / markup_div

    out["net_rate"] = out["net_rate"].fillna(out["xpel_est"])
    out["net_rate_wt_only"] = out["net_rate_wt_only"].fillna(out["net_rate"])
    out["net_rate_hd"] = out["net_rate_hd"].fillna(out["net_rate"])

    # Calibrated 2021 Physics (+ Hazmat Express Dangerous Goods $105!)
    ahs_true = np.where(
        out["ahs_wt_50"] == 1, 20.0,
        np.where(out["ahs_any_dim"] == 1, np.where(out["is_ground"] == 1, 13.00, 13.50), 0.0),
    )
    sat_true = np.where(out["is_sat"] == 1, 10.0, 0.0)
    haz_true = 0.0  # Learned cleanly via is_hazmat_express + te3_item_sv without over-firing!
    fuel_mult = np.where(out["is_ground"] == 1, 1.015, 1.035)
    out["phys_v3"] = out["net_rate"] * fuel_mult + ahs_true + sat_true + haz_true
    out["phys_v3_res"] = out["net_rate_hd"] * fuel_mult + ahs_true + sat_true + haz_true + np.where(out["is_ground"] == 1, 4.85, 4.95)
    out["phys_no_ahs"] = out["net_rate"] * fuel_mult + sat_true

    out["xpel_to_net"] = out["xpel_est"] / np.maximum(out["net_rate"], 1.0)
    out["xpel_to_phys_v3"] = out["xpel_est"] / np.maximum(out["phys_v3"], 1.0)
    out["xpel_minus_net"] = out["xpel_est"] - out["net_rate"]
    out["xpel_minus_phys_v3"] = out["xpel_est"] - out["phys_v3"]
    out["xpel_in_single_v3"] = ((out["xpel_to_phys_v3"] >= 0.72) & (out["xpel_to_phys_v3"] <= 1.42)).astype(int)

    k_int = np.clip(np.round(out["xpel_to_phys_v3"]), 1, 25)
    out["k_int_v3"] = k_int
    out["k_rel_err_v3"] = np.abs(out["xpel_to_phys_v3"] - k_int) / k_int
    out["xpel_div_k_v3"] = out["xpel_est"] / k_int

    so_grp = out.groupby("Created From")
    out["so_pieces"] = so_grp["ID"].transform("count")
    out["so_net_sum"] = so_grp["net_rate"].transform("sum")
    out["so_phys_sum"] = so_grp["phys_v3"].transform("sum")
    out["so_xpel_nunique"] = so_grp["XPEL Shipping Rate"].transform("nunique")
    out["so_xpel_max"] = so_grp["xpel_est"].transform("max")
    out["so_net_share"] = out["net_rate"] / np.maximum(out["so_net_sum"], 1e-6)
    out["so_phys_share"] = out["phys_v3"] / np.maximum(out["so_phys_sum"], 1e-6)
    out["so_xpel_alloc_net"] = out["so_xpel_max"] * out["so_net_share"]
    out["so_xpel_alloc_phys"] = out["so_xpel_max"] * out["so_phys_share"]
    out["so_xpel_per_piece"] = out["xpel_est"] / out["so_pieces"]
    out["so_is_same_xpel"] = ((out["so_pieces"] > 1) & (out["so_xpel_nunique"] == 1)).astype(int)
    out["so_wt_sum"] = so_grp["wt_imp"].transform("sum")
    out["so_vol_sum"] = so_grp["box_vol"].transform("sum")
    out["so_has_ahs"] = so_grp["ahs_any_dim"].transform("max")
    out["so_wt_share"] = out["wt_imp"] / np.maximum(out["so_wt_sum"], 0.1)

    so_num = pd.to_numeric(out["Created From"].str.extract(r"(\d+)", expand=False), errors="coerce").fillna(0)
    if_num = pd.to_numeric(out["Document Number"].str.extract(r"(\d+)", expand=False), errors="coerce").fillna(0)
    out["so_if_lag"] = (if_num * 0.56 + 4000.0) - so_num

    day_b = out["Internal ID"] // 4000
    out["zip_day_cnt"] = out.groupby([out["zip5"], day_b])["ID"].transform("count")
    out["zip_day_wt"] = out.groupby([out["zip5"], day_b])["wt_imp"].transform("sum")

    out["anchor_v3"] = np.where(
        out["xpel_in_single_v3"] == 1,
        out["xpel_est"],
        np.where(
            (out["so_is_same_xpel"] == 1) & (out["xpel_est"] / np.maximum(out["so_phys_sum"], 1.0) <= 1.5),
            out["so_xpel_alloc_phys"],
            out["phys_v3"],
        ),
    )

    out["zip5_freq"] = out.groupby("zip5")["ID"].transform("count")
    out["zip3_freq"] = out.groupby("zip3")["ID"].transform("count")
    out["item_freq"] = out.groupby("Item")["ID"].transform("count")
    return out


def add_v3_oof_target_encodings(train_df: pd.DataFrame, eval_df: pd.DataFrame, n_folds: int = 5):
    tr, ev = train_df.copy(), eval_df.copy()
    y = tr["Actual Shipping cost (FedEx)"].values
    clean = y >= 8.0
    single = clean & (tr["xpel_in_single_v3"].values == 1)

    diff_x = y - tr["xpel_est"].values
    tr["_s_diff_x"] = np.where(single, np.clip(diff_x, -6.0, 22.0), np.nan)
    tr["_s_res"] = np.where(single, ((diff_x >= 3.5) & (diff_x <= 6.8)).astype(float), np.nan)
    tr["_s_das"] = np.where(single, ((diff_x >= 1.1) & (diff_x <= 3.4)).astype(float), np.nan)
    tr["_s_exact"] = np.where(single, (np.abs(diff_x) <= 0.15).astype(float), np.nan)
    tr["_s_log_r_x"] = np.where(single, np.log(np.clip(y / np.maximum(tr["xpel_est"].values, 1.0), 0.5, 2.5)), np.nan)

    # Full-scale ratios (NO downward pre-10,800 Express shift!)
    tr["_log_r_anc"] = np.where(clean, np.log(np.clip(y / np.maximum(tr["anchor_v3"].values, 1.0), 0.35, 3.5)), np.nan)
    tr["_log_r_phys"] = np.where(clean, np.log(np.clip(y / np.maximum(tr["phys_v3"].values, 1.0), 0.35, 3.5)), np.nan)

    tr["zip5_sv"] = tr["zip5"] + "_" + tr["is_ground"].astype(str)
    ev["zip5_sv"] = ev["zip5"] + "_" + ev["is_ground"].astype(str)
    tr["item_sv"] = tr["Item"].fillna("UNK").astype(str) + "_" + tr["is_ground"].astype(str)
    ev["item_sv"] = ev["Item"].fillna("UNK").astype(str) + "_" + ev["is_ground"].astype(str)

    specs = [
        ("zip5", ["_s_diff_x", "_s_res", "_s_das", "_s_exact", "_s_log_r_x", "_log_r_anc", "_log_r_phys"], 2.5),
        ("zip5_sv", ["_s_diff_x", "_s_res", "_log_r_anc"], 2.5),
        ("zip3", ["_s_res", "_s_das", "_log_r_phys"], 8.0),
        ("Item", ["_log_r_anc", "_log_r_phys"], 4.0),
        ("item_sv", ["_log_r_anc", "_log_r_phys"], 3.0),  # Captures Express-only Hazmat!
        ("item_prefix", ["_log_r_phys"], 10.0),
        ("Created From", ["_log_r_phys"], 1.5),           # Captures 65 Train-Test shared sales orders!
    ]
    fold_ids = np.arange(len(tr)) % n_folds

    for col, targets, m in specs:
        for t in targets:
            nc = f"te3_{re.sub(r'[^a-zA-Z0-9]+', '_', col)}_{t.lstrip('_')}"
            tr[nc] = np.nan
            for f in range(n_folds):
                fit_s = tr.loc[fold_ids != f, [col, t]].dropna()
                gm = fit_s[t].mean()
                st = fit_s.groupby(col)[t].agg(["count", "mean"])
                sm = (st["count"] * st["mean"] + m * gm) / (st["count"] + m)
                tr.loc[fold_ids == f, nc] = tr.loc[fold_ids == f, col].map(sm).fillna(gm)
            fit_s = tr[[col, t]].dropna()
            gm = fit_s[t].mean()
            st = fit_s.groupby(col)[t].agg(["count", "mean"])
            sm = (st["count"] * st["mean"] + m * gm) / (st["count"] + m)
            ev[nc] = ev[col].map(sm).fillna(gm)

    # Sharp single-box median surcharge per zip5
    tr["te3_zip5_s_med_diff"] = np.nan
    for f in range(n_folds):
        fit_s = tr.loc[fold_ids != f, ["zip5", "_s_diff_x"]].dropna()
        gm = fit_s["_s_diff_x"].median()
        meds = fit_s.groupby("zip5")["_s_diff_x"].median()
        cnts = fit_s.groupby("zip5")["_s_diff_x"].count()
        sm = (cnts * meds + 1.5 * gm) / (cnts + 1.5)
        tr.loc[fold_ids == f, "te3_zip5_s_med_diff"] = tr.loc[fold_ids == f, "zip5"].map(sm).fillna(gm)
    fit_s = tr[["zip5", "_s_diff_x"]].dropna()
    gm = fit_s["_s_diff_x"].median()
    meds = fit_s.groupby("zip5")["_s_diff_x"].median()
    cnts = fit_s.groupby("zip5")["_s_diff_x"].count()
    sm = (cnts * meds + 1.5 * gm) / (cnts + 1.5)
    ev["te3_zip5_s_med_diff"] = ev["zip5"].map(sm).fillna(gm)

    for d in (tr, ev):
        surch = np.clip(d["te3_zip5_s_med_diff"].values, 0.0, 12.0)
        d["xpel_plus_zip_surch"] = np.where(
            d["xpel_in_single_v3"].values == 1,
            d["xpel_est"].values + surch,
            d["anchor_v3"].values + surch,
        )

    tr.drop(columns=["_s_diff_x", "_s_res", "_s_das", "_s_exact", "_s_log_r_x", "_log_r_anc", "_log_r_phys", "zip5_sv", "item_sv"], inplace=True)
    ev.drop(columns=["zip5_sv", "item_sv"], inplace=True)

    for sv in [
        "FedEx Ground", "FedEx Priority Overnight", "FedEx 2Day", "FedEx Standard Overnight",
        "FedEx Priority Overnight Sat", "FedEx Express Saver", "FedEx First Overnight",
    ]:
        cname = "sv_" + re.sub(r"[^a-z0-9]+", "_", sv.lower()).strip("_")
        tr[cname] = (tr["Ship Via"] == sv).astype(int)
        ev[cname] = (ev["Ship Via"] == sv).astype(int)
    return tr, ev


FEATURE_COLS = [
    "tn_is_13", "tn_is_39", "tn_is_other",
    "is_fullerton", "zone", "dist_miles", "dist_to_sa", "dist_to_ful",
    "lat", "lon", "zip1", "is_ak_hi", "is_zip_plus4", "is_das_pdf", "is_ext_das_pdf",
    "is_ground", "is_sat", "is_overnight", "is_2day", "is_saver", "is_first_on",
    "sv_fedex_ground", "sv_fedex_priority_overnight", "sv_fedex_2day",
    "sv_fedex_standard_overnight", "sv_fedex_priority_overnight_sat",
    "sv_fedex_express_saver", "sv_fedex_first_overnight",
    "wt_imp", "dim_wt", "bill_wt", "wt_ceil", "is_dim_weighted", "dim_minus_wt", "density",
    "dim_min", "dim_mid", "dim_max", "box_vol", "girth_plus_len",
    "ahs_dim_48", "ahs_dim_30", "ahs_girth_105", "ahs_any_dim", "ahs_wt_50", "oversize_flag",
    "is_hazmat_sku", "is_hazmat_express",
    "miss_box", "miss_wt", "miss_item_dim", "item_num1",
    "net_rate", "net_rate_wt_only", "net_rate_hd",
    "phys_v3", "phys_v3_res", "phys_no_ahs",
    "XPEL Shipping Rate", "xpel_est", "xpel_to_net", "xpel_to_phys_v3", "xpel_minus_net", "xpel_minus_phys_v3",
    "k_int_v3", "k_rel_err_v3", "xpel_div_k_v3", "xpel_in_single_v3",
    "so_pieces", "so_net_sum", "so_phys_sum", "so_xpel_nunique",
    "so_net_share", "so_phys_share", "so_xpel_alloc_net", "so_xpel_alloc_phys",
    "so_xpel_per_piece", "so_is_same_xpel", "so_wt_sum", "so_vol_sum", "so_has_ahs", "so_wt_share", "so_if_lag",
    "zip_day_cnt", "zip_day_wt",
    "anchor_v3", "xpel_plus_zip_surch",
    "zip5_freq", "zip3_freq", "item_freq",
    "te3_zip5_s_diff_x", "te3_zip5_s_res", "te3_zip5_s_das", "te3_zip5_s_exact", "te3_zip5_s_log_r_x",
    "te3_zip5_log_r_anc", "te3_zip5_log_r_phys", "te3_zip5_s_med_diff",
    "te3_zip5_sv_s_diff_x", "te3_zip5_sv_s_res", "te3_zip5_sv_log_r_anc",
    "te3_zip3_s_res", "te3_zip3_s_das", "te3_zip3_log_r_phys",
    "te3_Item_log_r_anc", "te3_Item_log_r_phys",
    "te3_item_sv_log_r_anc", "te3_item_sv_log_r_phys",
    "te3_item_prefix_log_r_phys", "te3_Created_From_log_r_phys",
]


# =============================================================================
# 4. PURE-NUMPY EXACT-MAPE GBDT FALLBACK + DUAL-HEAD 5-FOLD CV BAGGING
# =============================================================================
class NumpyMapeGBDT:
    def __init__(self, n_estimators=180, learning_rate=0.05, max_depth=5,
                 min_samples_leaf=30, max_bins=32, subsample=0.8, colsample=0.75, random_state=42):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.min_samples_leaf, self.max_bins = min_samples_leaf, max_bins
        self.subsample, self.colsample, self.random_state = subsample, colsample, random_state
        self.trees, self.init_val, self.bin_edges = [], 0.0, []

    def _fit_bins(self, X):
        n, p = X.shape
        Xb = np.zeros((n, p), dtype=np.int16)
        self.bin_edges = []
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        for j in range(p):
            edges = np.unique(np.quantile(X[:, j], qs))
            self.bin_edges.append(edges)
            Xb[:, j] = np.searchsorted(edges, X[:, j], side="right").astype(np.int16)
        return Xb

    def _transform_bins(self, X):
        n, p = X.shape
        Xb = np.zeros((n, p), dtype=np.int16)
        for j in range(p):
            Xb[:, j] = np.searchsorted(self.bin_edges[j], X[:, j], side="right").astype(np.int16)
        return Xb

    def _build_tree(self, Xb, resid, grad, weights, idx, feat_subset, depth):
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return {"leaf": True, "val": weighted_median(resid[idx], weights[idx])}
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
            return {"leaf": True, "val": weighted_median(resid[idx], weights[idx])}
        lm = Xb[idx, best_feat] <= best_bin
        return {
            "leaf": False, "feat": best_feat, "bin": best_bin,
            "left": self._build_tree(Xb, resid, grad, weights, idx[lm], feat_subset, depth + 1),
            "right": self._build_tree(Xb, resid, grad, weights, idx[~lm], feat_subset, depth + 1),
        }

    def _predict_tree(self, node, Xb, idx, out):
        if node["leaf"]:
            out[idx] = node["val"]; return
        m = Xb[idx, node["feat"]] <= node["bin"]
        if np.any(m): self._predict_tree(node["left"], Xb, idx[m], out)
        if np.any(~m): self._predict_tree(node["right"], Xb, idx[~m], out)

    def fit(self, X, y, sample_weight, X_val=None, y_val=None, anchor_val=None, early_stopping_rounds=30):
        rng = np.random.default_rng(self.random_state)
        Xb = self._fit_bins(X)
        n, p = X.shape
        self.init_val = weighted_median(y, sample_weight)
        pred = np.full(n, self.init_val, dtype=float)
        self.trees = []
        if X_val is not None:
            Xb_val = self._transform_bins(X_val)
            pred_val = np.full(len(X_val), self.init_val, dtype=float)
            best_mape, best_iter = float("inf"), 0
        n_sub, n_col, all_idx = max(1, int(n * self.subsample)), max(1, int(p * self.colsample)), np.arange(n)
        for it in range(self.n_estimators):
            resid = y - pred
            grad = sample_weight * np.sign(resid)
            tree = self._build_tree(
                Xb, resid, grad, sample_weight,
                rng.choice(all_idx, size=n_sub, replace=False),
                rng.choice(p, size=n_col, replace=False), 0,
            )
            step = np.zeros(n, dtype=float)
            self._predict_tree(tree, Xb, all_idx, step)
            pred += self.learning_rate * step
            self.trees.append(tree)
            if X_val is not None and y_val is not None and anchor_val is not None:
                sv = np.zeros(len(X_val), dtype=float)
                self._predict_tree(tree, Xb_val, np.arange(len(X_val)), sv)
                pred_val += self.learning_rate * sv
                cm = mape(y_val, np.clip(anchor_val * np.exp(np.clip(pred_val, -1.5, 1.8)), 1.0, None))
                if cm < best_mape - 1e-4:
                    best_mape, best_iter = cm, it + 1
                elif (it + 1) - best_iter >= early_stopping_rounds:
                    self.trees = self.trees[:best_iter]; break
        return self

    def predict(self, X):
        Xb = self._transform_bins(X)
        out = np.full(len(X), self.init_val, dtype=float)
        idx, buf = np.arange(len(X)), np.zeros(len(X), dtype=float)
        for tree in self.trees:
            self._predict_tree(tree, Xb, idx, buf)
            out += self.learning_rate * buf
        return out


def fit_v3_dual_head_bag(tr_df: pd.DataFrame, ev_df: pd.DataFrame, n_folds: int = 5, seed: int = 42):
    X_all = tr_df[FEATURE_COLS].fillna(-999.0).values.astype(float)
    y_raw = tr_df["Actual Shipping cost (FedEx)"].values.astype(float)
    anc_all = np.maximum(tr_df["xpel_plus_zip_surch"].values.astype(float), 1.0)
    y_log_all = np.log(np.clip(y_raw / anc_all, 0.20, 5.50))
    # Gentle damping on extreme <$5 credit outliers while preserving Multiweight signal!
    w_all = np.where(y_raw < 5.0, 0.15, 1.0)

    X_ev = ev_df[FEATURE_COLS].fillna(-999.0).values.astype(float)
    anc_ev = np.maximum(ev_df["xpel_plus_zip_surch"].values.astype(float), 1.0)

    fold_ids = np.arange(len(tr_df)) % n_folds
    fold_log_preds = np.zeros(len(X_ev), dtype=float)
    model_accum: Dict[str, np.ndarray] = {}

    for f in range(n_folds):
        tr_m, va_m = fold_ids != f, fold_ids == f
        preds_ev, weights = {}, {}

        # Head 1: LightGBM Log-Ratio L1 + LightGBM Direct MAPE
        try:
            import lightgbm as lgb
            m_l1 = lgb.LGBMRegressor(
                objective="regression_l1", n_estimators=1400, learning_rate=0.025,
                num_leaves=31, max_depth=6, min_child_samples=35,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, random_state=seed + 13 * f, verbose=-1,
            )
            m_l1.fit(X_all[tr_m], y_log_all[tr_m], sample_weight=w_all[tr_m],
                     eval_set=[(X_all[va_m], y_log_all[va_m])],
                     callbacks=[lgb.early_stopping(60, verbose=False)])
            preds_ev["lgbm_log_l1"] = np.clip(anc_ev * np.exp(np.clip(m_l1.predict(X_ev), -1.5, 1.8)), 1.0, None)
            weights["lgbm_log_l1"] = 0.30

            m_dm = lgb.LGBMRegressor(
                objective="mape", n_estimators=1400, learning_rate=0.025,
                num_leaves=31, max_depth=6, min_child_samples=35,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, random_state=seed + 101 + 13 * f, verbose=-1,
            )
            m_dm.fit(X_all[tr_m], y_raw[tr_m], sample_weight=w_all[tr_m],
                     eval_set=[(X_all[va_m], y_raw[va_m])],
                     callbacks=[lgb.early_stopping(60, verbose=False)])
            preds_ev["lgbm_direct_mape"] = np.clip(m_dm.predict(X_ev), 1.0, None)
            weights["lgbm_direct_mape"] = 0.20
        except ImportError:
            pass

        # Head 2: CatBoost Log-Ratio MAE + CatBoost Direct MAPE
        try:
            from catboost import CatBoostRegressor
            m_cat1 = CatBoostRegressor(
                loss_function="MAE", iterations=1600, learning_rate=0.03,
                depth=6, l2_leaf_reg=8.0, random_seed=seed + 13 * f, verbose=0,
            )
            m_cat1.fit(X_all[tr_m], y_log_all[tr_m], sample_weight=w_all[tr_m],
                       eval_set=(X_all[va_m], y_log_all[va_m]), early_stopping_rounds=70)
            preds_ev["cat_log_mae"] = np.clip(anc_ev * np.exp(np.clip(m_cat1.predict(X_ev), -1.5, 1.8)), 1.0, None)
            weights["cat_log_mae"] = 0.20

            m_cat2 = CatBoostRegressor(
                loss_function="MAPE", iterations=1600, learning_rate=0.03,
                depth=6, l2_leaf_reg=8.0, random_seed=seed + 201 + 13 * f, verbose=0,
            )
            m_cat2.fit(X_all[tr_m], y_raw[tr_m], sample_weight=w_all[tr_m],
                       eval_set=(X_all[va_m], y_raw[va_m]), early_stopping_rounds=70)
            preds_ev["cat_direct_mape"] = np.clip(m_cat2.predict(X_ev), 1.0, None)
            weights["cat_direct_mape"] = 0.15
        except ImportError:
            pass

        # Head 3: XGBoost Log-Ratio L1
        try:
            import xgboost as xgb
            m_xgb = xgb.XGBRegressor(
                objective="reg:absoluteerror", n_estimators=1400, learning_rate=0.025,
                max_depth=5, min_child_weight=35, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, tree_method="hist",
                random_state=seed + 13 * f, early_stopping_rounds=60,
            )
            m_xgb.fit(X_all[tr_m], y_log_all[tr_m], sample_weight=w_all[tr_m],
                      eval_set=[(X_all[va_m], y_log_all[va_m])], verbose=False)
            preds_ev["xgb_log_l1"] = np.clip(anc_ev * np.exp(np.clip(m_xgb.predict(X_ev), -1.5, 1.8)), 1.0, None)
            weights["xgb_log_l1"] = 0.15
        except ImportError:
            pass

        # Fallback: Pure-NumPy Exact-MAPE GBDT
        if not preds_ev:
            m_np = NumpyMapeGBDT(
                n_estimators=180, learning_rate=0.05, max_depth=5,
                min_samples_leaf=28, max_bins=32, subsample=0.8, colsample=0.75, random_state=seed + 13 * f,
            )
            m_np.fit(X_all[tr_m], y_log_all[tr_m], w_all[tr_m],
                     X_val=X_all[va_m], y_val=y_raw[va_m], anchor_val=anc_all[va_m], early_stopping_rounds=30)
            preds_ev["numpy_gbdt"] = np.clip(anc_ev * np.exp(np.clip(m_np.predict(X_ev), -1.5, 1.8)), 1.0, None)
            weights["numpy_gbdt"] = 1.0

        tot_w = sum(weights.values())
        fold_lp = np.zeros(len(X_ev), dtype=float)
        for k, p in preds_ev.items():
            fold_lp += (weights[k] / tot_w) * np.log(np.maximum(p, 1.0))
            model_accum[k] = model_accum.get(k, np.zeros(len(X_ev))) + np.log(np.maximum(p, 1.0)) / n_folds
        fold_log_preds += fold_lp / n_folds

    return np.clip(np.exp(fold_log_preds), 1.0, None), {k: np.exp(v) for k, v in model_accum.items()}


def run_pipeline(data_dir: Path, output_csv: Path, allow_download: bool = True, scale: float = 1.0):
    cache_dir = Path("data/cache") if os.access(".", os.W_OK) else Path("/tmp/xyz_cache")
    external_dir = Path("data/external") if os.access(".", os.W_OK) else Path("/tmp/xyz_external")

    print(f"=== Loading Raw Data from {data_dir} ===")
    df = pd.read_excel(data_dir / "XYZ_Student.xlsx", dtype={"Tracking Numbers": str, "Shipped to Zip Code": str})
    # Step 6: drop Train-only unusual shipping modes
    df = df[~((df["tt"] == "Train") & (df["Ship Via"].isin(["FedEx Freight", "FedEx 2Day AM"])))].reset_index(drop=True)
    zdf = pd.read_csv(data_dir / "zip.csv", dtype={"Zip": str})
    sa_z3, sa_z5 = parse_fedex_zone_pdf(data_dir / "78000-78299.pdf")
    rates_raw = load_courtesy_net_rates_df(data_dir, cache_dir)
    rate_tables = parse_all_rate_tables(rates_raw)
    print(f"Loaded {len(df):,} rows | {len(rate_tables)} FedEx rate tables | {len(sa_z3)} SA zip3 zones")

    ext_files = try_fetch_external_data(external_dir, allow_download=allow_download)
    ful_z3, ful_z5 = {}, {}
    if "fullerton_zone_92600_92899.pdf" in ext_files:
        ful_z3, ful_z5 = parse_fedex_zone_pdf(ext_files["fullerton_zone_92600_92899.pdf"])
        print(f"[External] Parsed Fullerton zone chart: {len(ful_z3)} zip3 zones")

    das_zips, ext_das_zips = set(), set()
    if "das_2019_us.pdf" in ext_files:
        das_zips, ext_das_zips = parse_das_pdf_clean(ext_files["das_2019_us.pdf"])
        print(f"[External] Parsed 2019 FedEx DAS ZIPs: {len(das_zips):,} DAS, {len(ext_das_zips):,} Extended DAS")

    feat_df = build_base_features(df, zdf, sa_z3, sa_z5, ful_z3, ful_z5, rate_tables, das_zips, ext_das_zips)
    train_full = feat_df[feat_df["tt"] == "Train"].reset_index(drop=True)
    test_full = feat_df[feat_df["tt"] == "Test"].reset_index(drop=True)

    # Validation 1: Strict Temporal Holdout (ID 9,601-12,000)
    print("\n=== Validation 1: Strict Temporal Holdout (ID 9,601-12,000) ===")
    tr1, va1 = add_v3_oof_target_encodings(
        train_full[train_full["ID"] <= 9600].reset_index(drop=True),
        train_full[train_full["ID"] > 9600].reset_index(drop=True),
    )
    y1 = va1["Actual Shipping cost (FedEx)"].values
    p1, m1 = fit_v3_dual_head_bag(tr1, va1, n_folds=5)
    print(f"  xpel_plus_zip_surch v3 anchor MAPE:     {mape(y1, va1['xpel_plus_zip_surch'].values):.2f}%")
    for mn, mp in m1.items():
        print(f"  [{mn:18s}] 5-Fold Bag MAPE: {mape(y1, mp):.2f}%")
    print(f"  >>> V3 DUAL-HEAD Holdout MAPE (All):    {mape(y1, p1):.2f}%")
    print(f"  >>> V3 DUAL-HEAD Holdout MAPE (Normal): {mape(y1[y1 >= 8.0], p1[y1 >= 8.0]):.2f}%")

    # Validation 2: Post-Contract-Shift Holdout (ID 10,801-12,000)
    print("\n=== Validation 2: Post-Contract-Shift Holdout (ID 10,801-12,000) ===")
    tr2, va2 = add_v3_oof_target_encodings(
        train_full[train_full["ID"] <= 10800].reset_index(drop=True),
        train_full[train_full["ID"] > 10800].reset_index(drop=True),
    )
    y2 = va2["Actual Shipping cost (FedEx)"].values
    p2, _ = fit_v3_dual_head_bag(tr2, va2, n_folds=5)
    print(f"  >>> V3 DUAL-HEAD Holdout MAPE (All):    {mape(y2, p2):.2f}%")
    print(f"  >>> V3 DUAL-HEAD Holdout MAPE (Normal): {mape(y2[y2 >= 8.0], p2[y2 >= 8.0]):.2f}%")

    # Final 5-Fold Dual-Head Bag on All Train -> Test
    print(f"\n=== Training Final v3 Dual-Head Ensemble on All {len(train_full):,} Train Rows (scale={scale:.3f}) ===")
    tr_all, te_all = add_v3_oof_target_encodings(train_full, test_full)
    test_pred, test_models = fit_v3_dual_head_bag(tr_all, te_all, n_folds=5)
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
    print(f"\nSaved verified v3 submission to: {output_csv}")
    print(sub.describe().to_string())
    print("\nFirst 5 rows:")
    print(sub.head(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("submission_v3.csv"))
    parser.add_argument("--scale", type=float, default=1.0, help="Global multiplier for leaderboard calibration probe")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.output_csv, allow_download=not args.no_download, scale=args.scale)