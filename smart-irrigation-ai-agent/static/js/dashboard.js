let appState = null;
let selectedZoneId = "zone_a";

const ACTION_BADGE_CLASS = {
  NONE: "badge-none",
  LIGHT_DRIP: "badge-light",
  MODERATE_DRIP: "badge-mod",
  DEEP_IRRIGATION: "badge-deep",
  COOLING_MIST: "badge-mist",
};

async function fetchState() {
  const res = await fetch("/api/state");
  appState = await res.json();
  renderAll();
}

async function stepSim(hours) {
  const res = await fetch("/api/step", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ hours }),
  });
  appState = await res.json();
  renderAll();
}

async function injectWeather(regime) {
  const res = await fetch("/api/weather", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ regime, duration_hours: 12 }),
  });
  appState = await res.json();
  renderAll();
}

async function resetSim() {
  const res = await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  appState = await res.json();
  renderAll();
}

function selectZone(zoneId) {
  selectedZoneId = zoneId;
  renderZones();
  renderXaiPanel();
  renderTrajectoryChart();
}

function renderAll() {
  if (!appState) return;
  renderHeaderAndKpis();
  renderZones();
  renderXaiPanel();
  renderTrajectoryChart();
  renderPeasAndFeatures();
  renderDecisionLog();
}

function renderHeaderAndKpis() {
  const { clock, weather, kpis, ml_metrics } = appState;
  document.getElementById("clockPill").textContent = clock.formatted_time;
  const regimeLabel = weather.regime.charAt(0).toUpperCase() + weather.regime.slice(1);
  document.getElementById("weatherPill").textContent =
    `${regimeLabel} · ${weather.air_temp_c.toFixed(1)}°C · Rain ${Math.round(weather.rain_forecast_prob * 100)}%`;

  document.getElementById("envReadout").textContent =
    `ET₀: ${weather.et0_mm_hr.toFixed(2)} mm/hr · Solar: ${weather.solar_radiation.toFixed(0)} W/m² · ` +
    `Humidity: ${weather.humidity.toFixed(0)}% · Last Rain: ${weather.actual_rain_mm.toFixed(1)} mm`;

  document.getElementById("kpiWaterSaved").textContent = `${kpis.water_saved_pct.toFixed(1)}%`;
  document.getElementById("kpiWaterSub").textContent =
    `AI: ${kpis.total_ai_water_liters.toFixed(0)} L vs Timer: ${kpis.total_baseline_water_liters.toFixed(0)} L`;

  document.getElementById("kpiHealth").textContent = `${kpis.avg_ai_health.toFixed(1)}%`;
  document.getElementById("kpiHealthSub").textContent =
    `Timer: ${kpis.avg_baseline_health.toFixed(1)}% · Stress hrs: ${kpis.ai_stress_hours} vs ${kpis.baseline_stress_hours}`;

  document.getElementById("kpiMlR2").textContent = `R² ${ml_metrics.r2_score}`;
  document.getElementById("kpiMlSub").textContent =
    `RandomForest · MAE: ${ml_metrics.mae_pct}%/hr`;

  document.getElementById("kpiCalib").textContent = `${kpis.calibration_updates} updates`;
  document.getElementById("kpiEnergySub").textContent =
    `Total Pump Energy: ${kpis.total_energy_kwh.toFixed(2)} kWh`;
}

function renderZones() {
  const container = document.getElementById("zonesGrid");
  container.innerHTML = "";

  appState.zones.forEach((z) => {
    const d = z.decision;
    const bounds = z.crop_bounds;
    const isSelected = z.zone_id === selectedZoneId;
    const badgeClass = ACTION_BADGE_CLASS[d.selected_action] || "badge-none";

    let barColor = "#10b981";
    if (z.soil_moisture < bounds.wilting_point) barColor = "#f43f5e";
    else if (z.soil_moisture < bounds.optimal_min) barColor = "#f59e0b";
    else if (z.soil_moisture > bounds.field_capacity) barColor = "#38bdf8";

    const card = document.createElement("div");
    card.className = `zone-card ${isSelected ? "selected" : ""}`;
    card.onclick = () => selectZone(z.zone_id);

    card.innerHTML = `
      <div class="zone-top">
        <div>
          <div class="zone-title">${z.name}</div>
          <div class="zone-meta">${z.crop_type} (${z.growth_stage}) · ${z.soil_type} · ${z.area_sqm} m²</div>
        </div>
        <span class="badge ${badgeClass}">${d.selected_label}</span>
      </div>
      <div class="moisture-row">
        <span>Moisture: <strong>${z.soil_moisture.toFixed(1)}%</strong></span>
        <span class="zone-meta">Opt: ${bounds.optimal_min}-${bounds.optimal_max}%</span>
      </div>
      <div class="progress-track">
        <div class="optimal-band" style="left:${bounds.optimal_min}%;width:${bounds.optimal_max - bounds.optimal_min}%;"></div>
        <div class="progress-fill" style="width:${Math.min(100, z.soil_moisture)}%;background:${barColor};"></div>
      </div>
      <div class="zone-stats">
        <div>Urgency<strong>${d.fuzzy_urgency}/100</strong></div>
        <div>ML 6h Proj<strong>${d.ml_projected_6h}%</strong></div>
        <div>Health<strong>${z.crop_health.toFixed(1)}%</strong></div>
      </div>
    `;
    container.appendChild(card);
  });
}

function renderXaiPanel() {
  const zone = appState.zones.find((z) => z.zone_id === selectedZoneId) || appState.zones[0];
  if (!zone || !zone.decision) return;
  const d = zone.decision;

  document.getElementById("xaiZoneBadge").textContent = `${zone.name}`;
  document.getElementById("xaiSummary").textContent = d.reasoning_summary;

  document.getElementById("xaiMetricsRow").innerHTML = `
    <div class="mini-stat">Fuzzy Urgency<strong>${d.fuzzy_urgency}/100 (${d.fuzzy_label})</strong></div>
    <div class="mini-stat">ML 1h Drift<strong>${d.ml_predicted_delta_1h >= 0 ? "+" : ""}${d.ml_predicted_delta_1h}%/hr</strong></div>
    <div class="mini-stat">Adaptive Bias<strong>${d.adaptive_bias >= 0 ? "+" : ""}${d.adaptive_bias}%</strong></div>
    <div class="mini-stat">Confidence<strong>${Math.round(d.confidence * 100)}%</strong></div>
  `;

  const rulesList = document.getElementById("firedRulesList");
  rulesList.innerHTML = "";
  if (d.fired_rules.length === 0) {
    rulesList.innerHTML = `<div class="rule-item"><span>Default equilibrium (no deficit rules triggered)</span><span class="rule-strength">0.00</span></div>`;
  } else {
    d.fired_rules.forEach((r) => {
      const div = document.createElement("div");
      div.className = "rule-item";
      div.innerHTML = `<span>${r.rule}</span><span class="rule-strength">μ = ${Number(r.strength).toFixed(2)}</span>`;
      rulesList.appendChild(div);
    });
  }

  const tbody = document.getElementById("utilityTableBody");
  tbody.innerHTML = "";
  d.utility_rankings.forEach((u, idx) => {
    const tr = document.createElement("tr");
    if (idx === 0) tr.className = "best-action";
    tr.innerHTML = `
      <td>${u.action_label}</td>
      <td>${u.water_liters_per_sqm} L/m²</td>
      <td>${u.expected_moisture_1h}%</td>
      <td>${u.moisture_score}</td>
      <td>-${u.water_penalty}</td>
      <td>${u.total_utility}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderTrajectoryChart() {
  const container = document.getElementById("trajectoryChart");
  const zone = appState.zones.find((z) => z.zone_id === selectedZoneId) || appState.zones[0];
  const hist = zone ? zone.history : [];

  if (!hist || hist.length < 2) {
    container.innerHTML = `<span class="panel-hint">Click <strong>+6h Cycle</strong> or <strong>+24h Simulate</strong> to plot AI vs. Fixed Timer moisture history.</span>`;
    return;
  }

  const width = 620;
  const height = 220;
  const pad = { top: 16, right: 16, bottom: 26, left: 36 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const yMin = 10;
  const yMax = 95;
  const toX = (i) => pad.left + (i / (hist.length - 1)) * plotW;
  const toY = (val) => pad.top + plotH - ((Math.max(yMin, Math.min(yMax, val)) - yMin) / (yMax - yMin)) * plotH;

  const optTop = toY(zone.crop_bounds.optimal_max);
  const optBottom = toY(zone.crop_bounds.optimal_min);

  const aiPoints = hist.map((h, i) => `${toX(i).toFixed(1)},${toY(h.ai_moisture).toFixed(1)}`).join(" ");
  const basePoints = hist.map((h, i) => `${toX(i).toFixed(1)},${toY(h.baseline_moisture).toFixed(1)}`).join(" ");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="225">
      <rect x="${pad.left}" y="${optTop}" width="${plotW}" height="${Math.max(2, optBottom - optTop)}" fill="rgba(16,185,129,0.16)" />
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#334155" />
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${pad.left + plotW}" y2="${pad.top + plotH}" stroke="#334155" />
      <text x="6" y="${toY(80)}" fill="#93a7c2" font-size="10">80%</text>
      <text x="6" y="${toY(50)}" fill="#93a7c2" font-size="10">50%</text>
      <text x="6" y="${toY(20)}" fill="#93a7c2" font-size="10">20%</text>
      <text x="${pad.left}" y="${height - 6}" fill="#93a7c2" font-size="10">Step ${hist[0].step}</text>
      <text x="${width - 56}" y="${height - 6}" fill="#93a7c2" font-size="10">Step ${hist[hist.length - 1].step}</text>
      <polyline fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5,4" points="${basePoints}" />
      <polyline fill="none" stroke="#10b981" stroke-width="2.6" points="${aiPoints}" />
    </svg>
  `;
}

function renderPeasAndFeatures() {
  const { peas, ml_metrics } = appState;
  document.getElementById("peasGrid").innerHTML = `
    <div class="peas-box"><strong>Performance</strong>${peas.performance_measure[0]}; ${peas.performance_measure[1]}</div>
    <div class="peas-box"><strong>Environment</strong>${peas.environment[0]}</div>
    <div class="peas-box"><strong>Actuators</strong>${peas.actuators.join("; ")}</div>
    <div class="peas-box"><strong>Sensors</strong>${peas.sensors[0]}; ${peas.sensors[2]}</div>
  `;

  const featContainer = document.getElementById("featureBars");
  featContainer.innerHTML = "";
  const entries = Object.entries(ml_metrics.feature_importances || {}).slice(0, 6);
  const maxImp = entries.length ? Math.max(...entries.map((e) => e[1])) : 1;

  entries.forEach(([name, val]) => {
    const pct = Math.round((val / maxImp) * 100);
    const row = document.createElement("div");
    row.className = "feat-row";
    row.innerHTML = `
      <span>${name}</span>
      <div class="feat-track"><div class="feat-fill" style="width:${pct}%"></div></div>
      <span>${(val * 100).toFixed(1)}%</span>
    `;
    featContainer.appendChild(row);
  });
}

function renderDecisionLog() {
  const tbody = document.getElementById("decisionLogBody");
  tbody.innerHTML = "";
  if (!appState.decision_log.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="panel-hint">No steps logged yet. Click +1h Sense-Act above.</td></tr>`;
    return;
  }

  appState.decision_log.slice(0, 20).forEach((entry) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>D${entry.day} ${String(entry.hour).padStart(2, "0")}:00</td>
      <td>${entry.zone_name.split(" - ")[1] || entry.zone_name}</td>
      <td>${entry.action_label}</td>
      <td>${entry.fuzzy_urgency}</td>
      <td>${entry.ml_delta_1h >= 0 ? "+" : ""}${entry.ml_delta_1h}%</td>
      <td>${entry.rain_mm} mm</td>
    `;
    tbody.appendChild(tr);
  });
}

function updateWhatIfLabels() {
  document.getElementById("valMoisture").textContent = `${document.getElementById("wiMoisture").value}%`;
  document.getElementById("valTemp").textContent = `${document.getElementById("wiTemp").value}°C`;
  document.getElementById("valHum").textContent = `${document.getElementById("wiHum").value}%`;
  document.getElementById("valSolar").textContent = `${document.getElementById("wiSolar").value} W/m²`;
  document.getElementById("valRain").textContent = `${document.getElementById("wiRain").value}%`;
}

async function evaluateWhatIf() {
  const payload = {
    crop_type: document.getElementById("wiCrop").value,
    growth_stage: document.getElementById("wiStage").value,
    soil_type: document.getElementById("wiSoil").value,
    soil_moisture: Number(document.getElementById("wiMoisture").value),
    air_temp_c: Number(document.getElementById("wiTemp").value),
    humidity: Number(document.getElementById("wiHum").value),
    solar_radiation: Number(document.getElementById("wiSolar").value),
    rain_forecast_prob: Number(document.getElementById("wiRain").value) / 100.0,
  };

  const res = await fetch("/api/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  const d = data.decision;
  document.getElementById("whatIfResult").innerHTML = `
    <div><strong>Recommended Action:</strong> <span class="text-emerald">${d.selected_label}</span>
    (${d.water_liters_per_sqm} L/m² · Confidence ${Math.round(d.confidence * 100)}%)</div>
    <div style="margin-top:4px;"><strong>Reasoning:</strong> ${d.reasoning_summary}</div>
  `;
}

window.addEventListener("DOMContentLoaded", () => {
  updateWhatIfLabels();
  fetchState();
});
