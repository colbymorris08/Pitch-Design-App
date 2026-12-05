#!/usr/bin/env python3
"""
Build positive-RV pitch clusters from 2026 MLB Statcast (cached or live).

Parameters (confirmed):
  • Source: Statcast pitch-level via pybaseball cache / pull (game_type R when live)
  • RV filter: pitcher-perspective RV/100 = -100 * mean(delta_run_exp) > 0
  • Features for k-means (per pitch type): IVB (pfx_z*12), HB (pfx_x*12, LHP mirrored),
    VAA (chord/kinematic), velo
  • Bands: 3″ width on IVB & HB (mean ± 1.5″); ~1° VAA band (mean ± 0.5°)
  • KNCT XGB: if stuff_xgb_model.json found, score centroids (location-independent);
    else RF pitch_value_model_download.pkl fallback
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "docs" / "data" / "clusters.json"
CACHE_DIR = ROOT / "data" / "statcast_cache"
PYBASEBALL_CACHE = Path.home() / ".pybaseball" / "cache"
KNCT_MODEL = Path("/Users/colbymorris/knctdashboard/app/static/data/stuff_xgb_model.json")
KNCT_META = Path("/Users/colbymorris/knctdashboard/app/static/data/mlb_model_meta.json")
RF_MODEL = ROOT / "pitch_value_model_download.pkl"

KEEP_TYPES = ["FF", "SI", "FT", "FC", "SL", "ST", "SV", "CH", "FS", "CU", "KC", "FA"]
COLS = [
    "pitch_type",
    "release_speed",
    "pfx_x",
    "pfx_z",
    "release_pos_x",
    "release_pos_z",
    "release_extension",
    "plate_x",
    "plate_z",
    "delta_run_exp",
    "p_throws",
    "player_name",
    "pitcher",
    "game_type",
    "game_date",
    "release_spin_rate",
    "spin_axis",
    "stand",
    "vx0",
    "vy0",
    "vz0",
    "ax",
    "ay",
    "az",
    "release_pos_y",
]


def chord_vaa(rz, ext, pz=2.5) -> float:
    dy = max(60.5 - float(ext or 6.0) - 17.0 / 12.0, 0.25)
    dz = float(pz) - float(rz)
    return math.degrees(math.atan2(dz, dy))


def load_from_pybaseball_cache(year: int = 2026) -> pd.DataFrame:
    import pyarrow.parquet as pq

    files = sorted(PYBASEBALL_CACHE.glob("get_statcast*.parquet"))
    if not files:
        raise FileNotFoundError("No pybaseball Statcast parquet cache found")
    chunks = []
    for i, f in enumerate(files):
        try:
            schema_names = set(pq.read_schema(f).names)
            have = [c for c in COLS if c in schema_names]
            if "game_date" not in have or "delta_run_exp" not in have:
                continue
            df = pd.read_parquet(f, columns=have)
            df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
            df = df[df["game_date"].dt.year == year]
            if df.empty:
                continue
            if "game_type" in df.columns:
                df = df[df["game_type"].isin(["R", "F", "D", "L", "W"]) | df["game_type"].isna()]
            chunks.append(df)
        except Exception as e:
            print(f"skip {f.name}: {e}", file=sys.stderr)
        if i % 50 == 0:
            print(f"  cached files {i}/{len(files)} …", flush=True)
    if not chunks:
        raise RuntimeError("No 2026 rows in cache")
    out = pd.concat(chunks, ignore_index=True)
    print(f"Loaded {len(out):,} pitches from cache")
    return out


def try_live_pull(year: int = 2026) -> pd.DataFrame | None:
    """Optional live pull via pybaseball (monthly). Returns None on failure."""
    try:
        from pybaseball import cache, statcast

        cache.enable()
        frames = []
        # Sample months for speed if full season too heavy — prefer cache path
        for month in range(3, 11):
            start = f"{year}-{month:02d}-01"
            if month == 10:
                end = f"{year}-10-05"
            else:
                end = f"{year}-{month+1:02d}-01"
            print(f"Pulling {start} → {end} …", flush=True)
            try:
                df = statcast(start_dt=start, end_dt=end)
                if df is not None and len(df):
                    frames.append(df)
            except Exception as e:
                print(f"  month fail: {e}", file=sys.stderr)
        if not frames:
            return None
        return pd.concat(frames, ignore_index=True)
    except Exception as e:
        print(f"live pull unavailable: {e}", file=sys.stderr)
        return None


def aggregate_arsenal(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["pitch_type", "release_speed", "pfx_x", "pfx_z", "delta_run_exp"])
    df = df[df["pitch_type"].isin(KEEP_TYPES)].copy()
    df["ivb"] = df["pfx_z"].astype(float) * 12.0
    df["hb_raw"] = df["pfx_x"].astype(float) * 12.0
    # Mirror LHP horizontals to RHP scale
    throws = df.get("p_throws", pd.Series(["R"] * len(df)))
    df["hb"] = np.where(throws.astype(str).str.upper().str.startswith("L"), -df["hb_raw"], df["hb_raw"])
    # VAA: chord estimate release → plate (vectorized)
    if "release_extension" not in df.columns:
        df["release_extension"] = 6.2
    if "plate_z" not in df.columns:
        df["plate_z"] = 2.5
    rz = df["release_pos_z"].astype(float)
    ext = df["release_extension"].fillna(6.2).astype(float)
    pz = df["plate_z"].fillna(2.5).astype(float)
    dy = (60.5 - ext - 17.0 / 12.0).clip(lower=0.25)
    df["vaa"] = np.degrees(np.arctan2(pz - rz, dy))

    group_cols = ["pitcher", "pitch_type"]
    if "player_name" in df.columns:
        name_col = "player_name"
    else:
        df["player_name"] = df["pitcher"].astype(str)
        name_col = "player_name"

    if "release_extension" not in df.columns:
        df["release_extension"] = 6.2
    if "release_pos_x" not in df.columns:
        df["release_pos_x"] = -1.5
    if "release_spin_rate" not in df.columns:
        df["release_spin_rate"] = 2200.0
    if "p_throws" not in df.columns:
        df["p_throws"] = "R"

    agg = (
        df.groupby(group_cols, as_index=False)
        .agg(
            player_name=(name_col, "first"),
            n=("delta_run_exp", "size"),
            mean_dre=("delta_run_exp", "mean"),
            mean_velo=("release_speed", "mean"),
            mean_ivb=("ivb", "mean"),
            mean_hb=("hb", "mean"),
            mean_vaa=("vaa", "mean"),
            mean_ext=("release_extension", "mean"),
            mean_rz=("release_pos_z", "mean"),
            mean_rx=("release_pos_x", "mean"),
            mean_spin=("release_spin_rate", "mean"),
            p_throws=("p_throws", "first"),
        )
    )
    # Pitcher-perspective RV/100 (positive = good)
    agg["rv100"] = -100.0 * agg["mean_dre"]
    agg = agg[agg["n"] >= 50].copy()
    print(f"Arsenal rows (≥50 pitches): {len(agg):,}")
    return agg


def score_knct(centroids: list[dict], meta: dict | None) -> None:
    """Attach knct_pred_rv to centroid dicts if model loads."""
    if not KNCT_MODEL.is_file():
        print("KNCT model not found — will use RF/cluster RV fallback")
        return
    try:
        import xgboost as xgb

        reg = xgb.XGBRegressor(enable_categorical=True)
        reg.load_model(str(KNCT_MODEL))
        try:
            reg.set_params(enable_categorical=True)
        except Exception:
            pass
        knct_meta = json.loads(KNCT_META.read_text()) if KNCT_META.is_file() else {}
        features = knct_meta.get(
            "features",
            [
                "release_speed",
                "release_spin_rate",
                "release_extension",
                "pfx_x_in",
                "pfx_z_in",
                "move_in",
                "release_pos_x",
                "release_pos_z",
                "vaa_deg",
                "haa_deg",
                "spin_axis",
                "stand_R",
                "pitch_type",
            ],
        )
        med = knct_meta.get("feature_medians_for_trackman", {})
        rows = []
        for c in centroids:
            row = {
                "release_speed": c["mean_velo"],
                "release_spin_rate": med.get("release_spin_rate", 2200),
                "release_extension": c.get("mean_ext", med.get("release_extension", 6.2)),
                "pfx_x_in": c["mean_hb"],
                "pfx_z_in": c["mean_ivb"],
                "move_in": math.hypot(c["mean_hb"], c["mean_ivb"]),
                "release_pos_x": c.get("mean_rx", med.get("release_pos_x", -1.5)),
                "release_pos_z": c.get("mean_rz", med.get("release_pos_z", 5.8)),
                "vaa_deg": c["mean_vaa"],
                "haa_deg": med.get("haa_deg", 0.0),
                "spin_axis": med.get("spin_axis", 210.0),
                "stand_R": 1,
                "pitch_type": str(c["pitch_type"]),
            }
            rows.append(row)
        X = pd.DataFrame(rows, columns=features)
        if "pitch_type" in X.columns:
            cats = knct_meta.get("pitch_type_categories") or sorted(X["pitch_type"].astype(str).unique())
            X["pitch_type"] = pd.Categorical(X["pitch_type"].astype(str), categories=cats)
        preds = reg.predict(X)
        # Label = mean(delta_run_exp|bucket) (batter +). Stuff+ matches knctdashboard /
        # FanGraphs 100/10: Stuff+ = clip(100 − 10·z, 40, 160), z=(pred−μ)/σ.
        # Centroids are scored as one synthetic pitch → use per-pitch σ (not bucket σ).
        mu = float(knct_meta.get("league_mean_pred_rv", 0.0) or 0.0)
        sd = float(
            knct_meta.get("league_sd_pred_rv_per_pitch")
            or knct_meta.get("league_sd_pred_rv")
            or 0.0
        ) or 1e-9
        slope = float(knct_meta.get("stuff_plus_slope", 10.0) or 10.0)
        for c, p in zip(centroids, preds):
            p = float(p)
            c["knct_pred_rv"] = p
            c["knct_rv100"] = float(-100.0 * (p - mu))  # runs prevented / 100 (debug)
            z = (p - mu) / sd
            # 100 = league avg; 90 ≈ 1 SD (slope) below avg
            c["stuff_plus"] = float(min(160.0, max(40.0, 100.0 - slope * z)))
        print(
            f"Scored {len(centroids)} centroids with KNCT XGB "
            f"(μ={mu:.5f}, σ_pitch={sd:.5f}, Stuff+ slope={slope})"
        )
    except Exception as e:
        print(f"KNCT scoring failed ({e}) — RF/cluster fallback", file=sys.stderr)


def score_rf(centroids: list[dict]) -> None:
    if not RF_MODEL.is_file():
        return
    try:
        import joblib

        model = joblib.load(RF_MODEL)
        for c in centroids:
            pred = float(model.predict([[c["mean_velo"], c["mean_ivb"], c["mean_hb"]]])[0])
            c["rf_rv100_raw"] = pred
            # test.py treats pred < 0 as good; store pitcher-positive as -pred
            c["rf_rv100"] = float(-pred)
        print("Scored centroids with RF fallback model")
    except Exception as e:
        print(f"RF scoring failed: {e}", file=sys.stderr)


def cluster_positive(agg: pd.DataFrame) -> dict:
    pos = agg[agg["rv100"] > 0].copy()
    print(f"Positive RV/100 arsenal rows: {len(pos):,}")

    # FB groups: k-means on FF/SI/FT, then assign each pitcher a FB group
    fb = pos[pos["pitch_type"].isin(["FF", "SI", "FT", "FA"])].copy()
    fb_groups = {}
    if len(fb) >= 8:
        Xfb = fb[["mean_ivb", "mean_hb", "mean_vaa", "mean_velo"]].to_numpy()
        k_fb = min(6, max(2, len(fb) // 40))
        km_fb = KMeans(n_clusters=k_fb, random_state=42, n_init=10)
        fb = fb.copy()
        fb["fb_group_id"] = [f"FB{g}" for g in km_fb.fit_predict(StandardScaler().fit_transform(Xfb))]
        for _, r in fb.iterrows():
            fb_groups[int(r["pitcher"])] = r["fb_group_id"]
    else:
        for pid in pos["pitcher"].unique():
            fb_groups[int(pid)] = "FB0"

    pos = pos.copy()
    pos["fb_group_id"] = pos["pitcher"].map(lambda p: fb_groups.get(int(p), "FB0"))

    clusters_by_type: dict[str, list] = {}
    all_centroids: list[dict] = []

    for ptype, g in pos.groupby("pitch_type"):
        if len(g) < 6:
            # single cluster
            c = _centroid_from_group(g, ptype, 0)
            clusters_by_type[ptype] = [c]
            all_centroids.append(c)
            continue
        feats = g[["mean_ivb", "mean_hb", "mean_vaa", "mean_velo"]].to_numpy()
        k = min(8, max(2, len(g) // 25))
        scaler = StandardScaler()
        Xs = scaler.fit_transform(feats)
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
        g = g.copy()
        g["label"] = labels
        clist = []
        for lab, sub in g.groupby("label"):
            c = _centroid_from_group(sub, ptype, int(lab))
            clist.append(c)
            all_centroids.append(c)
        clusters_by_type[ptype] = clist
        print(f"  {ptype}: {len(g)} pitches → {len(clist)} clusters")

    score_knct(all_centroids, None)
    score_rf(all_centroids)

    # Re-attach scored fields into clusters_by_type (same object refs)

    meta = {
        "season": 2026,
        "source": "Statcast pitch-level (pybaseball local cache), aggregated pitcher×pitch_type",
        "rv_definition": (
            "Pitcher-perspective RV/100 = -100 * mean(delta_run_exp). "
            "Positive = above-average / pitcher-good. Filter: rv100 > 0."
        ),
        "cluster_features": ["ivb_in", "hb_in_rhp_mirrored", "vaa_deg_chord", "velo_mph"],
        "band_ivb_hb_in": "3-inch width = cluster mean ± 1.5 in",
        "band_vaa_deg": "~1° width = cluster mean ± 0.5°",
        "knct_location_independent": True,
        "knct_evidence": (
            "KNCT Stuff+ XGB features are pure physics (velo, spin, extension, pfx, release pos, "
            "VAA/HAA, spin axis, stand, pitch_type). Explicitly excludes plate_x/plate_z. "
            "Label = denoised mean(delta_run_exp | outcome_bucket)."
        ),
        "knct_model_path": str(KNCT_MODEL) if KNCT_MODEL.is_file() else None,
        "fallback_model": str(RF_MODEL.name),
        "n_positive_arsenal_rows": int(len(pos)),
        "n_clusters": len(all_centroids),
        "min_pitches_per_arsenal_row": 50,
    }
    return {"meta": meta, "clusters_by_type": clusters_by_type}


def _centroid_from_group(sub: pd.DataFrame, ptype: str, lab: int) -> dict:
    # Dominant FB group among members
    fb_mode = sub["fb_group_id"].mode().iloc[0] if "fb_group_id" in sub.columns else "FB0"
    compat = sorted(sub["fb_group_id"].unique().tolist()) if "fb_group_id" in sub.columns else [fb_mode]
    comps = []
    top = sub.nlargest(12, "rv100")
    for _, r in top.iterrows():
        # Store HB in pitcher-view (+arm) = −Savant / RHP-mirrored corpus HB
        comps.append(
            {
                "name": str(r.get("player_name", r["pitcher"])),
                "velo": round(float(r["mean_velo"]), 1),
                "ivb": round(float(r["mean_ivb"]), 1),
                "hb": round(float(-r["mean_hb"]), 1),
                "rv100": round(float(r["rv100"]), 2),
            }
        )
    return {
        "cluster_id": f"{ptype}_{lab}",
        "pitch_type": ptype,
        "n": int(len(sub)),
        "mean_velo": round(float(sub["mean_velo"].mean()), 2),
        "mean_ivb": round(float(sub["mean_ivb"].mean()), 2),
        "mean_hb": round(float(sub["mean_hb"].mean()), 2),
        "mean_vaa": round(float(sub["mean_vaa"].mean()), 3),
        "mean_ext": round(float(sub["mean_ext"].mean()), 2) if "mean_ext" in sub.columns else 6.2,
        "mean_rz": round(float(sub["mean_rz"].mean()), 2) if "mean_rz" in sub.columns else 5.8,
        "mean_rx": round(float(sub["mean_rx"].mean()), 2) if "mean_rx" in sub.columns else -1.5,
        "rv100": round(float(sub["rv100"].mean()), 3),
        "band_ivb": [
            round(float(sub["mean_ivb"].mean()) - 1.5, 2),
            round(float(sub["mean_ivb"].mean()) + 1.5, 2),
        ],
        "band_hb": [
            round(float(sub["mean_hb"].mean()) - 1.5, 2),
            round(float(sub["mean_hb"].mean()) + 1.5, 2),
        ],
        "band_vaa": [
            round(float(sub["mean_vaa"].mean()) - 0.5, 3),
            round(float(sub["mean_vaa"].mean()) + 0.5, 3),
        ],
        "fb_group_id": fb_mode,
        "compatible_fb_groups": compat,
        "comps": comps,
    }


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    agg_cache = CACHE_DIR / "arsenal_agg_2026.parquet"
    if agg_cache.is_file():
        print(f"Using cached aggregate {agg_cache}")
        agg = pd.read_parquet(agg_cache)
    else:
        print("Loading 2026 Statcast from pybaseball cache…")
        try:
            raw = load_from_pybaseball_cache(2026)
        except Exception as e:
            print(f"Cache load failed ({e}); trying live pull…")
            raw = try_live_pull(2026)
            if raw is None:
                raise SystemExit("No Statcast data available")
        # subsample if huge for memory — but aggregate is fine on 2M rows if we drop cols
        agg = aggregate_arsenal(raw)
        agg.to_parquet(agg_cache, index=False)
        # also keep a slim csv for inspection
        agg.to_csv(CACHE_DIR / "arsenal_agg_2026.csv", index=False)

    payload = cluster_positive(agg)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # mirror for Streamlit
    (ROOT / "data" / "clusters.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Clusters: {payload['meta']['n_clusters']}")


if __name__ == "__main__":
    main()
