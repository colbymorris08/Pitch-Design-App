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

## Steps

1. **Data:** Pull 2026 MLB Statcast pitch-level (pybaseball), aggregate to pitcher × pitch_type (≥50 pitches).
2. **RV filter:** Pitcher-perspective **RV/100 = −100 × mean(`delta_run_exp`)**. Keep **RV/100 > 0**.
3. **Clustering:** K-means **within each pitch type** on **IVB, HB (LHP mirrored), VAA (chord), velo**.
4. **Bands:** **3″** IVB/HB = mean **± 1.5″**; **~1° VAA** = mean **± 0.5°**.
5. **VAA projection:** Middle-middle chord VAA from release height + extension; also High/Low VAA tree from `pdcode.py`.
6. **Matching:** Nearest primary FB-family cluster → `fb_group_id` → compatible offspeed clusters.
7. **Grade arsenal** with **Colby's Stuff+ Model** (see below); fallback RF `pitch_value_model_download.pkl` if needed. Inclusion still uses Savant RV/100 > 0.
8. **Output:** Top **5** positive-RV add/reshape targets inside bands, after guardrails.

### Colby's Stuff+ Model

A location-independent pitch-quality model (XGBoost) that maps pure physics features to MLB run value. It predicts expected run value from shape/release traits — **not** where the pitch was thrown.

- **Label:** denoised `mean(delta_run_exp | outcome_bucket)` (MLB Statcast).
- **Features:** velo, spin, extension, movement (pfx), release position, plate-plane VAA/HAA, spin axis, batter hand, pitch type.
- **Excludes** `plate_x` / `plate_z` (and count/leverage) so grades reflect **stuff**, not location or sequencing.
- Used here to score cluster centroids / arsenal shapes for ranking recommendations.

### Coaching guardrails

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
| `scripts/build_clusters.py` | Statcast → clusters + Stuff+/RF scoring |
| `app.py` | Streamlit UI (upgraded) |
| `pdcode.py` / `test.py` | Original Streamlit baselines |
| `pitch_value_model_download.pkl` | RF RV/100 fallback |
| `data/clusters.json` | Engine copy of cluster bundle |

## Known limitations (functional, not perfect)

- VAA is a **chord** estimate, not full 9-param integration.
- Stuff+ scores centroids with **median-filled** spin/HAA when arsenal aggregates lack them — directional, not pitch-perfect.
- Observed Savant RV/100 and Stuff+ RV can disagree; inclusion uses Savant, grades show both.
- Full-season rebuild needs local pybaseball cache or a live pull (slow).
- Static site cannot load `.pkl`/XGBoost in-browser; grades use **pre-scored** cluster fields.
- K chosen heuristically (`n // 25`); not silhouette-tuned.
