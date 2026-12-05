/* Pitch Design Automation — static cluster recommender (GH Pages) */

const PITCH_TYPES = ["Slider", "Sweeper", "Changeup", "Splitter", "Cutter", "Curveball"];
const NAME_TO_CODE = {
  "Four-Seam": "FF",
  "Two-Seam": "SI",
  Slider: "SL",
  Sweeper: "ST",
  Changeup: "CH",
  Splitter: "FS",
  Cutter: "FC",
  Curveball: "CU",
  "Gyro Slider": "SL",
};
const CODE_TO_DISPLAY = {
  FF: "Four-Seam",
  SI: "Sinker / Two-Seam",
  FT: "Two-Seam",
  FC: "Cutter",
  SL: "Slider",
  ST: "Sweeper",
  SV: "Slurve",
  CH: "Changeup",
  FS: "Splitter",
  CU: "Curveball",
  KC: "Knuckle Curve",
};
const GRIPS = {
  "Four-Seam Fastball": "Traditional four-seam grip; fingers across seams and parallel",
  "Two-Seam Fastball": "Two-seam grip with fingers along the seams (parallel)",
  Sweeper: "Yankees Whirly or fingers inside horseshoe",
  Slider: "Spike grip or two-seam orientation with neutral wrist",
  Changeup: "Two-seam changeup grip or circle grip",
  Splitter: "Fork grip over two-seam or four-seam",
  Curveball: "Spike grip, stay supinated",
  Cutter: "Offset four-seam or two-seam; middle finger pressure",
};
const FB_FAMILY = new Set(["FF", "SI", "FT", "FA"]);

let CLUSTER_DATA = null;

function projectVaa(releaseHeight, extension, plateZ = 2.5) {
  const dy = Math.max(60.5 - extension - 17 / 12, 0.25);
  const dz = plateZ - releaseHeight;
  return (Math.atan2(dz, dy) * 180) / Math.PI;
}

function classifyVaa(fbIvb, releaseHeight) {
  if (
    (fbIvb > 12 && releaseHeight < 5.0) ||
    (fbIvb > 14 && releaseHeight < 5.5) ||
    (fbIvb > 17 && releaseHeight >= 5.5 && releaseHeight <= 6.1) ||
    (fbIvb > 19 && releaseHeight > 6.1)
  )
    return "High";
  return "Low";
}

function euclid(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

function shapeExists(existing, hb, ivb, tol = 3) {
  return existing.some((p) => Math.abs(p.hb - hb) <= tol && Math.abs(p.ivb - ivb) <= tol);
}

function recommend(inputs) {
  const {
    handedness,
    level,
    role,
    command,
    releaseHeight,
    extension,
    fbVelocity,
    fbSpinEff,
    fbType,
    fbIvb,
    fbHb,
    existing,
  } = inputs;

  const byType = CLUSTER_DATA.clusters_by_type;
  const ssw = fbSpinEff > 60 && fbSpinEff < 87 ? "Yes" : "No";
  const vaaClass = classifyVaa(fbIvb, releaseHeight);
  const armAction = fbSpinEff >= 87 ? "Pronator" : "Supinator";
  const projectedVaa = projectVaa(releaseHeight, extension);
  let fbCode = NAME_TO_CODE[fbType] || "FF";

  const fbCandidates = [];
  for (const code of ["FF", "SI", "FT", "FA", fbCode]) {
    for (const c of byType[code] || []) fbCandidates.push(c);
  }
  const nearestFb = fbCandidates.length
    ? fbCandidates.reduce((best, c) => {
        const d = euclid(
          [
            (fbIvb - c.mean_ivb) / 3,
            (fbHb - -c.mean_hb) / 3, // pitcher-view vs −Savant
            (projectedVaa - c.mean_vaa) / 1,
            (fbVelocity - c.mean_velo) / 8,
          ],
          [0, 0, 0, 0]
        );
        return !best || d < best.d ? { c, d } : best;
      }, null).c
    : null;
  const fbGroup = nearestFb ? nearestFb.fb_group_id : "FB0";

  const grades = existing.map((p) => {
    const code = NAME_TO_CODE[p.name];
    const hbCorpus = -p.hb;
    let nearest = null;
    if (code && byType[code]) {
      nearest = byType[code].reduce((best, c) => {
        const d = euclid([p.ivb, hbCorpus, p.velo || 85], [c.mean_ivb, c.mean_hb, c.mean_velo]);
        return !best || d < best.d ? { c, d } : best;
      }, null).c;
    }
    if (nearest) {
      return {
        ...p,
        rv100: nearest.stuff_plus != null
          ? nearest.stuff_plus
          : nearest.knct_rv100 != null
            ? nearest.knct_rv100
            : nearest.rv100,
        savant_rv100: nearest.rv100,
        knct_rv100: nearest.knct_rv100,
        stuff_plus: nearest.stuff_plus,
        source: nearest.stuff_plus != null || nearest.knct_rv100 != null ? "knct_xgb" : "cluster_savant_rv100",
        cluster_id: nearest.cluster_id,
      };
    }
    return { ...p, rv100: 0, source: "none" };
  });
  const worst = [...grades].sort((a, b) => a.rv100 - b.rv100).slice(0, 1);

  const compatible = [];
  for (const [code, clist] of Object.entries(byType)) {
    if (FB_FAMILY.has(code)) continue;
    for (const c of clist) {
      const compat = c.compatible_fb_groups || [];
      if (!compat.length || compat.includes(fbGroup) || c.fb_group_id === fbGroup) compatible.push(c);
    }
  }

  const has = Object.fromEntries(existing.map((p) => [p.name, true]));
  const recs = [];

  if (fbType === "Two-Seam" && releaseHeight < 5.5 && fbSpinEff > 70) {
    recs.push({
      action: "add",
      pitch: "Four-Seam Fastball",
      why: "Low release height + sufficient spin efficiency → potential High VAA four-seam",
      grip: GRIPS["Four-Seam Fastball"],
      source: "guardrail_tree",
      savant_rv100: null,
      rv100: null,
    });
  }
  if (ssw === "Yes" && fbType === "Four-Seam") {
    recs.push({
      action: "add",
      pitch: "Two-Seam Fastball",
      why: "Spin efficiency suggests seam-shifted wake potential",
      grip: GRIPS["Two-Seam Fastball"],
      source: "guardrail_tree",
      savant_rv100: null,
      rv100: null,
    });
  }

  const seen = new Set();
  for (const c of compatible) {
    if (seen.has(c.cluster_id)) continue;
    seen.add(c.cluster_id);
    const code = c.pitch_type;
    const display = CODE_TO_DISPLAY[code] || code;
    if (code === "CH" && has.Splitter) continue;
    if (code === "FS" && has.Changeup) continue;
    if (code === "FS" && command === "Poor") continue;

    const hbOut = -c.mean_hb;
    const ivbOut = c.mean_ivb;
    const veloOut = c.mean_velo;
    if (shapeExists(existing, hbOut, ivbOut)) continue;

    const already = existing.find((p) => NAME_TO_CODE[p.name] === code);
    const savantRv = c.rv100;
    const stuffPlus = c.stuff_plus != null ? +Number(c.stuff_plus).toFixed(1) : null;
    const knctRv = c.knct_rv100 != null ? +Number(c.knct_rv100).toFixed(2) : null;
    const gradeRv = stuffPlus != null ? stuffPlus : knctRv != null ? knctRv : savantRv;
    const band = 1.5;
    const why = [
      `Matched to positive-RV ${code} cluster ${c.cluster_id} (FB group ${fbGroup})`,
      `Observed Savant RV/100=${savantRv.toFixed(2)}`,
      stuffPlus != null ? `Stuff+ (loc-independent)=${stuffPlus}` : null,
      knctRv != null ? `Stuff runs/100=${knctRv}` : null,
      `3″ band: IVB ${ivbOut.toFixed(1)}±${band}, HB ${hbOut.toFixed(1)}±${band} (+arm)`,
      `VAA band ~${c.mean_vaa.toFixed(2)}° ± 0.5°`,
    ].filter(Boolean);
    if (armAction === "Pronator" && ["ST", "FS", "SL"].includes(code)) why.push("Fits pronator arm-action guardrail");
    if (armAction === "Supinator" && ["FC", "ST", "CU"].includes(code)) why.push("Fits supinator arm-action guardrail");

    recs.push({
      action: already ? "reshape" : "add",
      pitch: display,
      code,
      why: why.join(" · "),
      grip: GRIPS[display] || "See pitching coach",
      target_ivb: +ivbOut.toFixed(1),
      target_hb: +hbOut.toFixed(1),
      target_velo: +veloOut.toFixed(1),
      rv100: +Number(gradeRv).toFixed(2),
      stuff_plus: stuffPlus,
      knct_rv100: knctRv,
      savant_rv100: +savantRv.toFixed(2),
      band_ivb: [+(ivbOut - band).toFixed(1), +(ivbOut + band).toFixed(1)],
      band_hb: [+(hbOut - band).toFixed(1), +(hbOut + band).toFixed(1)],
      comps: (c.comps || []).slice(0, 12),
      source: stuffPlus != null || knctRv != null ? "knct_xgb" : "cluster_savant_rv100",
      cluster_id: c.cluster_id,
    });
  }

  recs.sort((a, b) => {
    let sa = -(a.savant_rv100 ?? a.rv100 ?? 0);
    let sb = -(b.savant_rv100 ?? b.rv100 ?? 0);
    if (role === "Reliever" && (a.pitch || "").includes("Slider")) sa -= 5;
    if (role === "Reliever" && (b.pitch || "").includes("Slider")) sb -= 5;
    return sa - sb;
  });

  // Diversify: best per pitch code, then fill to 5
  const diversified = [];
  const seenCodes = new Set();
  for (const r of recs) {
    const code = r.code || r.pitch;
    if (seenCodes.has(code) && r.source !== "guardrail_tree") continue;
    seenCodes.add(code);
    diversified.push(r);
    if (diversified.length >= 5) break;
  }
  for (const r of recs) {
    if (diversified.length >= 5) break;
    if (!diversified.includes(r)) diversified.push(r);
  }

  const warnings = [];
  for (const p of existing) {
    if (p.name === "Slider" && Math.abs(p.hb) > 10) warnings.push(`Slider HB ${p.hb}" → reclassify to Sweeper (|HB|>10).`);
    if (p.name === "Sweeper" && p.ivb < -10) warnings.push(`Sweeper IVB ${p.ivb}" → reclassify to Curveball (IVB<-10).`);
  }

  return {
    traits: { ssw, vaaClass, projectedVaa: +projectedVaa.toFixed(2), armAction, fbCode, fbGroup, nearestFb: nearestFb?.cluster_id },
    grades,
    worst,
    recommendations: diversified,
    warnings,
    meta: CLUSTER_DATA.meta,
  };
}

function val(id) {
  return document.getElementById(id).value;
}
function num(id) {
  return parseFloat(val(id));
}

function collectExisting() {
  const out = [];
  for (const name of PITCH_TYPES) {
    const on = document.getElementById(`has_${name}`)?.checked;
    if (!on) continue;
    out.push({
      name,
      hb: num(`hb_${name}`),
      ivb: num(`ivb_${name}`),
      velo: num(`velo_${name}`),
    });
  }
  return out;
}

function gradeLabel(source) {
  if (!source) return "Colby's Stuff+ Model";
  const s = String(source).toLowerCase();
  if (s.includes("knct") || s.includes("xgb") || s.includes("stuff")) return "Colby's Stuff+ Model";
  if (s.includes("cluster") || s.includes("savant")) return "cluster Savant RV/100";
  if (s.includes("guardrail") || s.includes("tree")) return "coaching guardrail";
  return "Colby's Stuff+ Model";
}

function drawMap(fbHb, fbIvb, existing, recs) {
  const canvas = document.getElementById("map");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const pad = 36;
  ctx.clearRect(0, 0, W, H);
  // Matplotlib-style white plot (matches Streamlit st.pyplot)
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);
  const toX = (hb) => pad + ((hb + 20) / 40) * (W - 2 * pad);
  const toY = (ivb) => H - pad - ((ivb + 20) / 40) * (H - 2 * pad);

  ctx.strokeStyle = "#b0b0b0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, toY(0));
  ctx.lineTo(W - pad, toY(0));
  ctx.moveTo(toX(0), pad);
  ctx.lineTo(toX(0), H - pad);
  ctx.stroke();

  ctx.strokeStyle = "#222222";
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);

  ctx.fillStyle = "#222222";
  ctx.font = "12px 'Source Sans 3', sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Horizontal Break (in, +arm)", W / 2, H - 10);
  ctx.save();
  ctx.translate(12, H / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Induced Vertical Break (in)", 0, 0);
  ctx.restore();

  // Fastball — red star like Streamlit matplotlib
  const fx = toX(fbHb);
  const fy = toY(fbIvb);
  ctx.fillStyle = "#d62728";
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? 10 : 4;
    const a = (-Math.PI / 2) + (i * Math.PI) / 5;
    const x = fx + Math.cos(a) * r;
    const y = fy + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fill();

  const palette = ["#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"];
  existing.forEach((p, i) => {
    ctx.fillStyle = palette[i % palette.length];
    ctx.beginPath();
    ctx.arc(toX(p.hb), toY(p.ivb), 5.5, 0, Math.PI * 2);
    ctx.fill();
  });
  (recs || []).forEach((r) => {
    if (r.target_hb == null) return;
    ctx.strokeStyle = "#2ca02c";
    ctx.lineWidth = 2;
    ctx.strokeRect(toX(r.target_hb) - 7, toY(r.target_ivb) - 7, 14, 14);
  });
}

function render(result) {
  const t = result.traits;
  document.getElementById("traits").innerHTML = [
    ["Arm", t.armAction],
    ["VAA class", t.vaaClass],
    ["Proj VAA", `${t.projectedVaa}°`],
    ["SSW", t.ssw],
    ["FB group", t.fbGroup],
    ["FB cluster", t.nearestFb || "—"],
  ]
    .map(([k, v]) => `<span class="chip"><strong>${k}</strong> ${v}</span>`)
    .join("");

  const warnEl = document.getElementById("warnings");
  warnEl.innerHTML = result.warnings
    .map((w) => `<div class="card warning">⚠️ ${w}</div>`)
    .join("");

  const gradeEl = document.getElementById("grades");
  if (!result.grades.length) gradeEl.innerHTML = `<p class="empty">No existing offspeed entered.</p>`;
  else {
    gradeEl.innerHTML = result.grades
      .map(
        (g) => `<div class="card"><h3>${g.name}</h3>
        <div class="meta">${g.velo} mph · IVB ${g.ivb} · HB ${g.hb} (+arm) · Stuff+ <span class="rv">${(g.stuff_plus ?? g.rv100 ?? 0).toFixed(1)}</span> · Savant RV/100 ${(g.savant_rv100 ?? 0).toFixed(2)} (${gradeLabel(g.source)})</div></div>`
      )
      .join("");
  }

  const recEl = document.getElementById("recs");
  if (!result.recommendations.length) {
    recEl.innerHTML = `<div class="card info">No recommendations under current inputs/guardrails.</div>`;
  } else {
    recEl.innerHTML = result.recommendations
      .map((r, i) => {
        const names = (r.comps || []).map((c) => c.name).filter(Boolean);
        const nameList = names.length
          ? `<div class="comp-names"><strong>MLB pitchers with similar ${r.pitch}:</strong> ${names.join(" · ")}</div>`
          : "";
        const comps = (r.comps || [])
          .map((c) => `<li>${c.name} — ${c.velo} mph, ${c.ivb} IVB, ${c.hb} HB (RV/100 ${c.rv100})</li>`)
          .join("");
        const tgt =
          r.target_ivb != null
            ? `<div class="meta"><strong>Target:</strong> ${r.target_velo} mph · IVB ${r.target_ivb} [${r.band_ivb}] · HB ${r.target_hb} [${r.band_hb}]</div>`
            : "";
        const rvBits = [];
        if (r.savant_rv100 != null) rvBits.push(`<strong>Observed Savant RV/100:</strong> ${r.savant_rv100}`);
        if (r.stuff_plus != null) rvBits.push(`<strong>Stuff+:</strong> ${r.stuff_plus}`);
        else if (r.rv100 != null) rvBits.push(`<strong>Grade:</strong> ${r.rv100}`);
        if (r.knct_rv100 != null) rvBits.push(`<strong>Stuff runs/100:</strong> ${r.knct_rv100}`);
        const rv = rvBits.length
          ? `<div class="meta">${rvBits.join(" · ")} (${gradeLabel(r.source)})</div>`
          : "";
        return `<div class="card success"><h3>${i + 1}. ${r.action.toUpperCase()} · ${r.pitch}</h3>
          ${rv}
          <p class="why"><strong>Why:</strong> ${r.why || ""}</p>
          <div class="meta">💡 <strong>Suggested Grip:</strong> ${r.grip || ""}</div>
          ${tgt}
          ${nameList}
          ${comps ? `<ul class="comp-detail">${comps}</ul>` : ""}
        </div>`;
      })
      .join("");
  }

  const inputs = readInputs();
  drawMap(inputs.fbHb, inputs.fbIvb, inputs.existing, result.recommendations);
}

function readInputs() {
  return {
    handedness: val("handedness"),
    level: val("level"),
    role: val("role"),
    command: val("command"),
    releaseHeight: num("release_height"),
    extension: num("extension"),
    fbVelocity: num("fb_velocity"),
    fbSpinEff: num("fb_spin_eff"),
    fbType: val("fb_type"),
    fbIvb: num("fb_ivb"),
    fbHb: num("fb_hb"),
    existing: collectExisting(),
  };
}

function run() {
  if (!CLUSTER_DATA) return;
  render(recommend(readInputs()));
}

function buildPitchControls() {
  const host = document.getElementById("arsenal");
  host.innerHTML = PITCH_TYPES.map(
    (name) => `<details class="pitch-block">
      <summary><label style="display:inline"><input type="checkbox" id="has_${name}"/> Has ${name}</label></summary>
      <div class="row2">
        <div><label>HB (in, +arm)</label><input type="number" id="hb_${name}" value="${name === "Slider" ? -6 : name === "Changeup" ? 12 : 0}" step="0.5"/></div>
        <div><label>IVB (in)</label><input type="number" id="ivb_${name}" value="${name === "Curveball" ? -12 : 4}" step="0.5"/></div>
      </div>
      <label>Velo</label><input type="number" id="velo_${name}" value="84" step="0.5"/>
    </details>`
  ).join("");
}

async function boot() {
  buildPitchControls();
  const res = await fetch("data/clusters.json");
  CLUSTER_DATA = await res.json();
  const m = CLUSTER_DATA.meta || {};
  document.getElementById("param-card").innerHTML = `
    <strong>Steps</strong><br/>
    Season: <code>${m.season}</code> · ${m.source}<br/>
    RV filter: <code>${m.rv_definition}</code><br/>
    Features: <code>${(m.cluster_features || []).join(", ")}</code><br/>
    Bands: <code>${m.band_ivb_hb_in}</code>; VAA <code>${m.band_vaa_deg}</code><br/>
    Grading: <code>Colby's Stuff+ Model</code> (location-independent physics → MLB RV)<br/>
    Clusters: <code>${m.n_clusters}</code> from <code>${m.n_positive_arsenal_rows}</code> positive-RV arsenal rows
  `;
  document.getElementById("run").addEventListener("click", run);
  run();
}

boot().catch((e) => {
  document.getElementById("recs").innerHTML = `<div class="card warning">Failed to load clusters: ${e}</div>`;
});
