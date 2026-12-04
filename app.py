"""Streamlit entry — upgraded cluster engine + retained guardrails."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import streamlit as st

from engine.recommend import GUARDRAILS, recommend_arsenal

ROOT = Path(__file__).resolve().parent
CLUSTERS = ROOT / "data" / "clusters.json"
RF_PATH = ROOT / "pitch_value_model_download.pkl"

st.set_page_config(page_title="Pitch Design Automation", layout="wide")
st.title("Pitch Design Automation")
st.caption("2026 Statcast positive-RV clusters · KNCT / RF grading · Streamlit guardrails retained")

rf_model = None
if RF_PATH.is_file():
    try:
        rf_model = joblib.load(RF_PATH)
    except Exception as e:
        st.warning(f"RF fallback model not loaded: {e}")

st.sidebar.header("Pitcher Inputs")
handedness = st.sidebar.selectbox("Handedness", ["RHP", "LHP"])
level = st.sidebar.selectbox("Level", ["MLB", "NPB", "MiLB", "Other Pro", "College", "High School"])
role = st.sidebar.selectbox("Role", ["Starter", "Reliever"])
command = st.sidebar.selectbox("Command", ["Good", "Medium", "Poor"])
release_height = st.sidebar.slider("Release Height (ft)", 4.0, 7.0, 5.5, 0.1)
extension = st.sidebar.slider("Extension (ft)", 4.0, 8.0, 6.5, 0.1)
fb_velocity = st.sidebar.slider("Fastball Velocity (mph)", 85, 102, 94)
fb_spin_eff = st.sidebar.slider("Fastball Spin Efficiency (%)", 60, 100, 90)
fb_spin_rate = st.sidebar.slider("Fastball Spin Rate (rpm)", 1800, 3500, 2400)
fb_type = st.sidebar.selectbox("Fastball Type", ["Four-Seam", "Two-Seam"])
fb_ivb = st.sidebar.slider("Fastball IVB (in)", 0.0, 25.0, 17.0, 0.5)
fb_hb = st.sidebar.slider("Fastball HB (in, +arm)", -20.0, 20.0, 6.0, 0.5)

st.header("Existing Offspeed Pitches")
pitch_types = ["Slider", "Sweeper", "Changeup", "Splitter", "Cutter", "Curveball"]
existing = []
for p in pitch_types:
    if st.selectbox(f"Has {p}?", ["No", "Yes"], key=f"has_{p}") == "Yes":
        c1, c2, c3 = st.columns(3)
        hb = c1.slider(f"{p} HB (+arm)", -20.0, 20.0, -6.0 if p == "Slider" else 0.0, 0.5, key=f"hb_{p}")
        ivb = c2.slider(f"{p} IVB", -20.0, 20.0, 3.0, 0.5, key=f"ivb_{p}")
        velo = c3.slider(f"{p} Velo", 70.0, 95.0, 84.0, 0.5, key=f"velo_{p}")
        existing.append({"name": p, "hb": hb, "ivb": ivb, "velo": velo})

if not CLUSTERS.is_file():
    st.error("Missing data/clusters.json — run: python scripts/build_clusters.py")
    st.stop()

result = recommend_arsenal(
    handedness=handedness,
    level=level,
    role=role,
    command=command,
    release_height=release_height,
    extension=extension,
    fb_velocity=float(fb_velocity),
    fb_spin_eff=float(fb_spin_eff),
    fb_spin_rate=float(fb_spin_rate),
    fb_type=fb_type,
    fb_ivb=float(fb_ivb),
    fb_hb=float(fb_hb),
    existing=existing,
    clusters_path=CLUSTERS,
    rf_model=rf_model,
    top_n=5,
)

t = result["traits"]
st.subheader("Derived traits")
st.write(
    f"**Arm:** {t['arm_action']} · **VAA class:** {t['vaa_class']} · "
    f"**Projected VAA:** {t['projected_vaa_deg']}° · **SSW:** {t['ssw']} · "
    f"**FB group:** {t['fb_group_id']} · **FB cluster:** {t['nearest_fb_cluster']}"
)
for w in result["warnings"]:
    st.warning(w)

st.header("Top 5 positive-RV recommendations")
if not result["recommendations"]:
    st.info("No recommendations under current inputs/guardrails.")
else:
    for i, r in enumerate(result["recommendations"], 1):
        st.subheader(f"{i}. {r['action'].upper()} · {r['pitch']}")
        if r.get("savant_rv100") is not None:
            st.markdown(f"**Savant RV/100:** `{r['savant_rv100']}` · **Grade:** `{r.get('rv100')}` ({r.get('source')})")
        st.markdown(f"**Why:** {r['why']}")
        st.markdown(f"**Grip:** {r.get('grip')}")
        if r.get("target_ivb") is not None:
            st.markdown(
                f"**Target:** {r['target_velo']} mph · IVB {r['target_ivb']} {r['band_ivb']} · "
                f"HB {r['target_hb']} {r['band_hb']} · VAA {r['band_vaa']}"
            )
        for e in r.get("comps") or []:
            st.markdown(f"- {e['name']} — {e['velo']} mph, {e['ivb']} IVB, {e['hb']} HB (RV/100 {e['rv100']})")

st.header("Arsenal grades")
for g in result["grades"]:
    st.write(f"**{g['name']}** — grade `{g.get('rv100', 0):.2f}` ({g.get('source')})")

st.header("Arsenal map")
fig, ax = plt.subplots(figsize=(5, 5))
ax.axhline(0, color="gray", lw=0.5)
ax.axvline(0, color="gray", lw=0.5)
ax.set_xlim(-20, 20)
ax.set_ylim(-20, 20)
ax.scatter(fb_hb, fb_ivb, c="red", s=150, marker="*", label="Fastball")
for p in existing:
    ax.scatter(p["hb"], p["ivb"], label=p["name"])
for r in result["recommendations"]:
    if r.get("target_hb") is not None:
        ax.scatter(r["target_hb"], r["target_ivb"], marker="s", facecolors="none", edgecolors="green", s=120)
ax.set_xlabel("Horizontal Break (in, +arm)")
ax.set_ylabel("Induced Vertical Break (in)")
ax.legend()
st.pyplot(fig)

with st.expander("Confirmed parameters / guardrails"):
    st.json({"meta": result.get("meta"), "guardrails": GUARDRAILS})
