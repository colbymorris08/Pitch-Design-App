"""
Recommendation engine: cluster match + retained Streamlit guardrails.

RV convention (documented):
  • Cluster filter uses pitcher-perspective Savant-style RV/100 =
    -100 * mean(delta_run_exp). Positive = above-average / pitcher-good.
  • Grades prefer KNCT XGB pred_rv (batter-perspective, lower better) when
    present on clusters; else fall back to RF (velo, ivb, hb) or cluster RV/100.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .vaa import classify_vaa_high_low, project_vaa_middle_middle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTERS = ROOT / "docs" / "data" / "clusters.json"

# Pitch-type families
FB_FAMILY = {"FF", "SI", "FT", "FA"}
OFFSPEED_CODES = {"SL", "ST", "SV", "CH", "FS", "FC", "CU", "KC", "CS", "KN", "EP", "FO", "SC"}

PITCH_NAME_TO_CODE = {
    "Four-Seam": "FF",
    "Four-Seam Fastball": "FF",
    "Two-Seam": "SI",
    "Two-Seam Fastball": "SI",
    "Sinker": "SI",
    "Cutter": "FC",
    "Slider": "SL",
    "Sweeper": "ST",
    "Gyro Slider": "SL",
    "Changeup": "CH",
    "Splitter": "FS",
    "Curveball": "CU",
    "Knuckle Curve": "KC",
}

CODE_TO_DISPLAY = {
    "FF": "Four-Seam",
    "SI": "Sinker / Two-Seam",
    "FT": "Two-Seam",
    "FC": "Cutter",
    "SL": "Slider",
    "ST": "Sweeper",
    "SV": "Slurve",
    "CH": "Changeup",
    "FS": "Splitter",
    "CU": "Curveball",
    "KC": "Knuckle Curve",
}

GRIPS = {
    "Four-Seam Fastball": "Traditional four-seam grip; fingers across seams and parallel",
    "Two-Seam Fastball": "Two-seam grip with fingers along the seams (parallel)",
    "Sweeper": "Yankees Whirly or fingers inside horseshoe",
    "Slider": "Spike grip or two-seam orientation with neutral wrist",
    "Gyro Slider": "Spike grip or two-seam orientation with neutral hand",
    "Changeup": "Two-seam changeup grip or circle grip",
    "Splitter": "Fork grip over two-seam or four-seam",
    "Curveball": "Spike grip, stay supinated",
    "Cutter": "Offset four-seam or two-seam; middle finger pressure",
}

# Hardcoded guardrails retained from pdcode.py / test.py / README
GUARDRAILS = {
    "spin_eff_pronator_threshold": 87,
    "ssw_spin_eff_range": (60, 87),
    "shape_duplicate_tolerance_in": 3.0,
    "slider_to_sweeper_hb_abs": 10.0,
    "sweeper_to_curve_ivb": -10.0,
    "no_splitter_if_command_poor": True,
    "never_suggest_both_ch_and_fs": True,
    "reliever_prioritize_slider": True,
    "cluster_band_width_in": 3.0,  # center ± 1.5"
    "cluster_vaa_band_deg": 1.0,  # ~±0.5° around mean documented as ~1° band
}


def _load_clusters(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_CLUSTERS
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _euclid(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _shape_exists(existing: list[dict], hb: float, ivb: float, tol: float = 3.0) -> bool:
    for p in existing:
        if abs(p["hb"] - hb) <= tol and abs(p["ivb"] - ivb) <= tol:
            return True
    return False


def _grade_pitch(
    velo: float,
    ivb: float,
    hb: float,
    *,
    cluster_rv100: float | None = None,
    knct_pred_rv: float | None = None,
    rf_model=None,
) -> dict[str, float | str]:
    """
    Grade a pitch. Prefer KNCT pred_rv (lower better); else RF RV/100
    (test.py convention: lower/negative better); else cluster RV/100
    (higher better for pitcher — inverted for ranking).
    """
    if knct_pred_rv is not None:
        # Convert to pitcher-good RV/100-ish for display
        rv100_display = -100.0 * float(knct_pred_rv)
        return {
            "rv100": rv100_display,
            "raw_knct_pred_rv": float(knct_pred_rv),
            "source": "knct_xgb",
        }
    if rf_model is not None:
        pred = float(rf_model.predict([[velo, ivb, hb]])[0])
        return {"rv100": -pred if pred > 0 and False else pred, "source": "rf_fallback", "raw_rf": pred}
    if cluster_rv100 is not None:
        return {"rv100": float(cluster_rv100), "source": "cluster_savant_rv100"}
    return {"rv100": 0.0, "source": "none"}


def _rf_predict(rf_model, velo, ivb, hb) -> float | None:
    if rf_model is None:
        return None
    try:
        return float(rf_model.predict([[velo, ivb, hb]])[0])
    except Exception:
        return None


def recommend_arsenal(
    *,
    handedness: str = "RHP",
    level: str = "MiLB",
    role: str = "Starter",
    command: str = "Medium",
    release_height: float = 5.5,
    extension: float = 6.5,
    fb_velocity: float = 94.0,
    fb_spin_eff: float = 90.0,
    fb_spin_rate: float = 2400.0,
    fb_type: str = "Four-Seam",
    fb_ivb: float = 17.0,
    fb_hb: float = 6.0,
    existing: list[dict] | None = None,
    clusters_path: Path | None = None,
    rf_model=None,
    top_n: int = 5,
) -> dict[str, Any]:
    """
    Full recommendation pipeline for one pitcher input set.
    `existing` items: {name, hb, ivb, velo?}
    """
    existing = existing or []
    data = _load_clusters(clusters_path)
    clusters_by_type: dict[str, list] = data.get("clusters_by_type", {})
    meta = data.get("meta", {})

    ssw = "Yes" if (60 < fb_spin_eff < 87) else "No"
    vaa_class = classify_vaa_high_low(fb_ivb, release_height)
    arm_action = "Pronator" if fb_spin_eff >= 87 else "Supinator"
    projected_vaa = project_vaa_middle_middle(release_height, extension)

    fb_code = PITCH_NAME_TO_CODE.get(fb_type, "FF")
    if fb_code not in FB_FAMILY:
        fb_code = "FF"

    # Match nearest FB-family cluster using IVB, HB, VAA (+ optional velo)
    fb_candidates = []
    for code in ("FF", "SI", "FT", "FA", fb_code):
        for c in clusters_by_type.get(code, []):
            fb_candidates.append(c)

    def fb_dist(c: dict) -> float:
        # fb_hb is pitcher-view (+arm); cluster mean_hb is Savant-mirrored
        cluster_hb_pitcher_view = -float(c["mean_hb"])
        feat = [
            (fb_ivb - c["mean_ivb"]) / 3.0,
            (fb_hb - cluster_hb_pitcher_view) / 3.0,
            (projected_vaa - c["mean_vaa"]) / 1.0,
            (fb_velocity - c["mean_velo"]) / 8.0,
        ]
        return _euclid(feat, [0, 0, 0, 0])

    nearest_fb = min(fb_candidates, key=fb_dist) if fb_candidates else None
    fb_group = nearest_fb.get("fb_group_id") if nearest_fb else "default"

    # Grade existing arsenal (inputs are pitcher-view HB: +arm / −glove)
    grades = []
    for p in existing:
        code = PITCH_NAME_TO_CODE.get(p["name"], p.get("code"))
        # Convert pitcher-view HB → corpus Savant-mirrored for cluster match
        hb_corpus = -float(p["hb"])
        nearest = None
        if code and code in clusters_by_type:
            nearest = min(
                clusters_by_type[code],
                key=lambda c: _euclid(
                    [p["ivb"], hb_corpus, p.get("velo", 85)],
                    [c["mean_ivb"], c["mean_hb"], c["mean_velo"]],
                ),
            )
        rf_raw = _rf_predict(rf_model, p.get("velo", 85), p["ivb"], p["hb"])
        if nearest and nearest.get("stuff_plus") is not None:
            g = {
                "rv100": float(nearest["stuff_plus"]),
                "stuff_plus": float(nearest["stuff_plus"]),
                "knct_rv100": float(nearest["knct_rv100"]) if nearest.get("knct_rv100") is not None else None,
                "savant_rv100": float(nearest["rv100"]),
                "source": "knct_xgb",
            }
        elif nearest and nearest.get("knct_rv100") is not None:
            g = {
                "rv100": float(nearest["knct_rv100"]),
                "knct_rv100": float(nearest["knct_rv100"]),
                "savant_rv100": float(nearest["rv100"]),
                "source": "knct_xgb",
            }
        elif nearest:
            g = {"rv100": float(nearest["rv100"]), "savant_rv100": float(nearest["rv100"]), "source": "cluster_savant_rv100"}
        elif rf_raw is not None:
            g = {"rv100": float(-rf_raw), "source": "rf_fallback", "raw_rf": rf_raw}
        else:
            g = {"rv100": 0.0, "source": "none"}
        grades.append({**p, **g, "cluster_id": nearest.get("cluster_id") if nearest else None})

    # Worst = lowest pitcher-perspective grade
    worst = sorted(grades, key=lambda g: g.get("rv100", 0))[:1] if grades else []

    # Candidate offspeed clusters compatible with this FB group
    compatible = []
    for code, clist in clusters_by_type.items():
        if code in FB_FAMILY:
            continue
        for c in clist:
            compat = c.get("compatible_fb_groups") or []
            if not compat or fb_group in compat or c.get("fb_group_id") == fb_group:
                compatible.append(c)

    # Deduplicate by cluster_id
    seen = set()
    uniq = []
    for c in compatible:
        cid = c["cluster_id"]
        if cid in seen:
            continue
        seen.add(cid)
        uniq.append(c)

    # Apply guardrails + score
    has = {p["name"]: True for p in existing}
    recommendations = []

    # Decision-tree fastball shape tips (retained)
    if fb_type == "Two-Seam" and release_height < 5.5 and fb_spin_eff > 70:
        recommendations.append(
            {
                "action": "add",
                "pitch": "Four-Seam Fastball",
                "code": "FF",
                "why": "Low release height + sufficient spin efficiency → potential High VAA four-seam",
                "grip": GRIPS["Four-Seam Fastball"],
                "target_ivb": None,
                "target_hb": None,
                "target_velo": fb_velocity,
                "rv100": None,
                "band_ivb": None,
                "band_hb": None,
                "band_vaa": None,
                "source": "guardrail_tree",
            }
        )
    if ssw == "Yes" and fb_type == "Four-Seam":
        recommendations.append(
            {
                "action": "add",
                "pitch": "Two-Seam Fastball",
                "code": "SI",
                "why": "Spin efficiency suggests seam-shifted wake potential",
                "grip": GRIPS["Two-Seam Fastball"],
                "target_ivb": None,
                "target_hb": None,
                "target_velo": fb_velocity - 1,
                "rv100": None,
                "band_ivb": None,
                "band_hb": None,
                "band_vaa": None,
                "source": "guardrail_tree",
            }
        )

    for c in uniq:
        code = c["pitch_type"]
        display = CODE_TO_DISPLAY.get(code, code)
        # CH/FS mutual exclusion
        if code == "CH" and has.get("Splitter"):
            continue
        if code == "FS" and has.get("Changeup"):
            continue
        if code == "FS" and command == "Poor":
            continue
        # Skip if pitcher already has nearly identical shape
        # Clusters: Savant pfx on RHP-mirrored scale. Display: pitcher-view (+arm / −glove).
        hb_out = -float(c["mean_hb"])
        ivb_out = c["mean_ivb"]
        velo_out = c["mean_velo"]

        if _shape_exists(existing, hb_out, ivb_out, GUARDRAILS["shape_duplicate_tolerance_in"]):
            continue

        already = next((p for p in existing if PITCH_NAME_TO_CODE.get(p["name"]) == code), None)

        # Inclusion already gated at build (Savant pitcher RV/100 > 0).
        # Rank/display: prefer KNCT mapped RV/100 when present; else Savant cluster RV/100.
        savant_rv100 = float(c.get("rv100") or 0.0)
        stuff_plus = float(c["stuff_plus"]) if c.get("stuff_plus") is not None else None
        knct_rv100 = float(c["knct_rv100"]) if c.get("knct_rv100") is not None else None
        if stuff_plus is not None:
            grade_rv100 = stuff_plus
            grade_src = "knct_xgb"
        elif knct_rv100 is not None:
            grade_rv100 = knct_rv100
            grade_src = "knct_xgb"
        elif rf_model is not None:
            raw = _rf_predict(rf_model, velo_out, ivb_out, hb_out)
            grade_rv100 = float(-raw) if raw is not None else savant_rv100
            grade_src = "rf_fallback"
        else:
            grade_rv100 = savant_rv100
            grade_src = "cluster_savant_rv100"

        band = 1.5
        action = "reshape" if already else "add"
        why_bits = [
            f"Matched to positive-RV {code} cluster {c['cluster_id']} (FB group {fb_group})",
            f"Observed Savant RV/100={savant_rv100:.2f}",
        ]
        if stuff_plus is not None:
            why_bits.append(f"Stuff+ (loc-independent)={stuff_plus:.1f}")
        if knct_rv100 is not None:
            why_bits.append(f"Stuff runs/100={knct_rv100:.2f}")
        why_bits += [
            f"3″ band: IVB {ivb_out:.1f}±{band}, HB {hb_out:.1f}±{band} (+arm)",
            f"VAA band ~{c['mean_vaa']:.2f}° ± 0.5°",
        ]
        if arm_action == "Pronator" and code in ("ST", "FS", "SL"):
            why_bits.append("Fits pronator arm-action guardrail")
        if arm_action == "Supinator" and code in ("FC", "ST", "CU"):
            why_bits.append("Fits supinator arm-action guardrail")

        recommendations.append(
            {
                "action": action,
                "pitch": display,
                "code": code,
                "why": " · ".join(why_bits),
                "grip": GRIPS.get(display, GRIPS.get(CODE_TO_DISPLAY.get(code, ""), "See pitching coach")),
                "target_ivb": round(ivb_out, 1),
                "target_hb": round(hb_out, 1),
                "target_velo": round(velo_out, 1),
                "rv100": round(grade_rv100, 2),
                "stuff_plus": round(stuff_plus, 1) if stuff_plus is not None else None,
                "knct_rv100": round(knct_rv100, 2) if knct_rv100 is not None else None,
                "savant_rv100": round(savant_rv100, 2),
                "band_ivb": [round(ivb_out - band, 1), round(ivb_out + band, 1)],
                "band_hb": [round(hb_out - band, 1), round(hb_out + band, 1)],
                "band_vaa": [round(c["mean_vaa"] - 0.5, 2), round(c["mean_vaa"] + 0.5, 2)],
                "cluster_id": c["cluster_id"],
                "comps": c.get("comps", [])[:12],
                "source": grade_src,
            }
        )

    # Soft priority from arm action / role (retained spirit of decision tree)
    def sort_key(r):
        # Prefer highest Savant (observed positive) RV; break ties with grade
        score = -(r.get("savant_rv100") if r.get("savant_rv100") is not None else r.get("rv100") or 0)
        if role == "Reliever" and "Slider" in (r.get("pitch") or ""):
            score -= 5
        if arm_action == "Pronator" and r.get("code") in ("ST", "FS"):
            score -= 1
        if arm_action == "Supinator" and r.get("code") in ("FC", "CU"):
            score -= 1
        if r.get("source") == "guardrail_tree":
            score -= 0.5
        return score

    ranked = sorted(recommendations, key=sort_key)
    # Prefer diversity: best cluster per pitch code first, then fill to top_n
    diversified: list[dict] = []
    seen_codes: set[str] = set()
    for r in ranked:
        code = r.get("code") or r.get("pitch")
        if code in seen_codes and r.get("source") != "guardrail_tree":
            continue
        seen_codes.add(code)
        diversified.append(r)
        if len(diversified) >= top_n:
            break
    if len(diversified) < top_n:
        for r in ranked:
            if r in diversified:
                continue
            diversified.append(r)
            if len(diversified) >= top_n:
                break
    recommendations = diversified

    # Classification warnings
    warnings = []
    for p in existing:
        if p["name"] == "Slider" and abs(p["hb"]) > GUARDRAILS["slider_to_sweeper_hb_abs"]:
            warnings.append(f"Slider HB {p['hb']}\" → reclassify to Sweeper (|HB|>10).")
        if p["name"] == "Sweeper" and p["ivb"] < GUARDRAILS["sweeper_to_curve_ivb"]:
            warnings.append(f"Sweeper IVB {p['ivb']}\" → reclassify to Curveball (IVB<-10).")

    return {
        "traits": {
            "ssw": ssw,
            "vaa_class": vaa_class,
            "projected_vaa_deg": round(projected_vaa, 2),
            "arm_action": arm_action,
            "fb_code": fb_code,
            "nearest_fb_cluster": nearest_fb.get("cluster_id") if nearest_fb else None,
            "fb_group_id": fb_group,
        },
        "grades": grades,
        "worst": worst,
        "recommendations": recommendations,
        "warnings": warnings,
        "meta": meta,
        "guardrails": GUARDRAILS,
    }
