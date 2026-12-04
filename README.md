# Pitch Design Automation

Cluster-based pitch design assistant for coaches and PD staff. Public site mirrors Colby’s PreFlight-style static GitHub Pages apps; Streamlit remains available for local/ML workflows.

## Live site

**https://colbymorris08.github.io/Pitch-Design-App/**

Published from the `gh-pages` branch (static export of `/docs`). Pushing `main` can refresh that branch via `.github/workflows/pages.yml`. Legacy Streamlit Cloud URL may still exist separately.

Local Streamlit:

```bash
pip install -r requirements.txt
python scripts/build_clusters.py   # if clusters missing
streamlit run app.py
```

Legacy entrypoints: `pdcode.py` (decision-tree only), `test.py` (RF RV/100 + comps).

---

## Interview parameter card (confirmed)

- **Data:** 2026 MLB Statcast pitch-level (pybaseball local cache / live pull), aggregated to pitcher × pitch_type (≥50 pitches).
- **RV filter:** Pitcher-perspective **RV/100 = −100 × mean(`delta_run_exp`)**. Keep rows with **RV/100 > 0** (above-average / pitcher-good). Documented in `docs/data/clusters.json` → `meta.rv_definition`.
- **Clustering:** K-means **within each pitch type** (FF, SI, FC, SL, ST, CH, CU, FS, …) on **IVB, HB (LHP mirrored to RHP Savant scale), VAA (chord), velo**.
- **Bands:** **3″ width** on IVB & HB = cluster mean **± 1.5″**; **~1° VAA band** = mean **± 0.5°**.
- **VAA projection:** Middle-middle chord VAA from release height + extension (`engine/vaa.py`); also retain High/Low VAA tree from `pdcode.py`.
- **Matching:** Nearest **primary FB-family** cluster → `fb_group_id` → recommend offspeed clusters compatible with that FB group.
- **Output:** Grade arsenal; surface **top 5** positive-RV add/reshape targets inside bands.
- **Grading model:** **KNCT XGBoost** (`stuff_xgb_model.json`) scored on centroids when available; else **`pitch_value_model_download.pkl`** RF (velo, IVB, HB). Inclusion still uses Savant RV/100 > 0.

### KNCT XGBoost — location-independent RV? **YES**

Evidence (`knctdashboard/docs/STUFF_METHODOLOGY.md`, `mlb_model_meta.json`):

- Label = denoised `mean(delta_run_exp | outcome_bucket)`.
- Features = pure physics (velo, spin, extension, pfx, release pos, plate-plane VAA/HAA, spin axis, batter hand, pitch type).
- **Explicitly excludes `plate_x` / `plate_z`** (and count/leverage). Stuff = shape, not location.

### Hardcoded guardrails retained

- Pronator if FB spin efficiency ≥ **87%**; else Supinator.
- SSW flag if spin efficiency **60–87%**.
- High/Low VAA thresholds from release height × IVB (`pdcode.py`).
- **No Splitter** if command = Poor.
- **Never suggest both Changeup and Splitter**.
- Duplicate-shape skip within **±3″** IVB/HB.
- Slider `|HB| > 10` → reclassify Sweeper; Sweeper `IVB < −10` → Curveball.
- Reliever soft-priority for Slider; tree tips for 4S/2S from release + SSW.

### HB convention

Coach UI uses **pitcher-view HB (+ = arm side, − = glove side)**. Cluster corpus stores Savant pfx (RHP-mirrored); engine flips for display/match.

---

## Paths

| Path | Role |
|------|------|
| `docs/` | GitHub Pages site (HTML/JS + `data/clusters.json`) |
| `docs/js/app.js` | Client recommender |
| `engine/recommend.py` | Python recommendation engine |
| `engine/vaa.py` | Middle-middle VAA projection |
| `scripts/build_clusters.py` | Statcast → clusters + KNCT/RF scoring |
| `app.py` | Streamlit UI (upgraded) |
| `pdcode.py` / `test.py` | Original Streamlit baselines |
| `pitch_value_model_download.pkl` | RF RV/100 fallback |
| `data/clusters.json` | Engine copy of cluster bundle |

## Known limitations (functional, not perfect)

- VAA is a **chord** estimate, not full 9-param integration.
- KNCT scores centroids with **median-filled** spin/HAA when arsenal aggregates lack them — directional, not pitch-perfect Stuff+.
- Observed Savant RV/100 and KNCT stuff RV can disagree; inclusion uses Savant, grades show both.
- Full-season rebuild needs local pybaseball cache or a live pull (slow).
- Static site cannot load `.pkl`/XGBoost in-browser; grades use **pre-scored** cluster fields.
- K chosen heuristically (`n // 25`); not silhouette-tuned.
