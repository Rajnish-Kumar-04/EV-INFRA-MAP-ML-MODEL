// Interactive GIS map: chargers, proposed sites, gap surfaces, highways, heatmap.
const map = L.map("map", {preferCanvas: true}).setView([19.2, 76.2], 7);
L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
  maxZoom: 18, subdomains: "abcd",
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; CARTO',
}).addTo(map);

const TIER_COLOR = {"Tier 1": "#c8321e", "Tier 2": "#e8862a", "Tier 3": "#e3be2e"};
const layers = {};           // name -> Leaflet layer
let districtRows = {}, districtLayer, gridLayer, gridBreaks = [];
const state = {district: "All"};

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

// ---------------------------------------------------------------- loaders
async function getJSON(url) { const r = await fetch(url); return r.json(); }

async function init() {
  const [gj, rows, hw, gaps, grid] = await Promise.all([
    getJSON(GEO.districts), getJSON("/api/districts"), getJSON(GEO.highways), getJSON(GEO.gaps), getJSON(GEO.grid)]);
  rows.forEach(r => districtRows[r.district] = r);

  // district choropleth
  districtLayer = L.geoJSON(gj, {
    style: f => ({color: "#ffffff", weight: 1.2, fillOpacity: .55, fillColor: gapColor(districtRows[f.properties.district]?.gap_score)}),
    onEachFeature: (f, l) => {
      l.on("click", () => showDistrict(f.properties.district));
      l.bindTooltip(() => {
        const r = districtRows[f.properties.district] || {};
        return `<b>${esc(f.properties.district)}</b><br>Gap score ${r.gap_score ?? "-"} &middot; ${esc(r.priority_level)}`;
      }, {sticky: true});
    },
  }).addTo(map);
  map.fitBounds(districtLayer.getBounds());

  // Jinan-style unmet-demand grid (5 quantile classes)
  gridBreaks = grid.breaks || [];
  gridLayer = L.geoJSON(grid, {
    style: f => ({stroke: false, fillOpacity: .75, fillColor: GAP_COLORS[f.properties.cls - 1]}),
    onEachFeature: (f, l) => l.bindTooltip(`Unmet 2030 demand: ${fmt(f.properties.unmet)} weighted EVs<br>${esc(f.properties.district)}`),
  });

  layers.highways = L.geoJSON(hw, {style: {color: "#6b7a88", weight: 3, opacity: .8},
    onEachFeature: (f, l) => l.bindTooltip(`${esc(f.properties.name)} (${f.properties.length_km} km)`)}).addTo(map);
  layers.hwgaps = L.geoJSON(gaps, {style: {color: "#c8321e", weight: 6, opacity: .9},
    onEachFeature: (f, l) => l.bindPopup(`<h4>${esc(f.properties.corridor_name)}</h4>
      ${f.properties.gap_km} km with no DC charger near the road (km ${f.properties.from_km}-${f.properties.to_km}).<br>
      Needs <b>${f.properties.dc_chargers_needed}</b> DC charger(s) to meet the 25 km rule.`)}).addTo(map);

  await Promise.all([loadChargers(), loadRecommendations()]);
  const heat = await getJSON("/api/heat");
  layers.heat = L.heatLayer(heat, {radius: 18, blur: 22, maxZoom: 11,
    gradient: {0.2: "#2f5d9e", 0.5: "#fbf3b9", 0.8: "#f2a07b", 1: "#d7301f"}});
  drawScale("districts");
  syncCheckboxes();
}

async function loadChargers() {
  const q = state.district === "All" ? "" : `?district=${encodeURIComponent(state.district)}`;
  const rows = await getJSON("/api/chargers" + q);
  for (const k of ["verified", "synthetic", "coverage"]) if (layers[k]) map.removeLayer(layers[k]);
  layers.verified = L.markerClusterGroup({maxClusterRadius: 45,
    iconCreateFunction: c => L.divIcon({html: `<div style="background:#1e8c5a;color:#fff;border-radius:50%;width:34px;height:34px;display:grid;place-items:center;font-weight:700;border:3px solid #fff;box-shadow:0 0 0 1px #1e8c5a">${c.getChildCount()}</div>`, className: "", iconSize: [34, 34]})});
  layers.synthetic = L.layerGroup();
  layers.coverage = L.layerGroup();
  rows.forEach(r => {
    const verified = r.is_verified === 1;
    const m = L.circleMarker([r.latitude, r.longitude], {
      radius: verified ? 6 : 4, color: verified ? "#ffffff" : "#1e8c5a", weight: verified ? 1.5 : 1,
      fillColor: verified ? "#1e8c5a" : "#9fd3b7", fillOpacity: verified ? 1 : .7,
    }).bindPopup(`<h4>${esc(r.station_name)}</h4>
      <span class="pill ${verified ? "ver" : "syn"}">${verified ? "Verified" : "Synthetic estimate"}</span>
      <p>${esc(r.district)} &middot; ${esc(r.charger_type)} &middot; ${r.connector_count ?? "-"} connector(s)
      ${r.rated_power_kw ? "&middot; " + r.rated_power_kw + " kW" : ""}<br>
      Source: ${esc(r.source_names)}<br>Confidence ${r.confidence_score}${r.last_verified_date ? " &middot; verified " + esc(r.last_verified_date) : ""}</p>`);
    (verified ? layers.verified : layers.synthetic).addLayer(m);
    if (verified) layers.coverage.addLayer(L.circle([r.latitude, r.longitude], {radius: 5000, color: "#1e8c5a", weight: 1, fillOpacity: .04}));
  });
  syncCheckboxes();
}

async function loadRecommendations() {
  const q = state.district === "All" ? "" : `?district=${encodeURIComponent(state.district)}`;
  const rows = await getJSON("/api/recommendations" + q);
  for (const t of Object.keys(TIER_COLOR)) { if (layers[t]) map.removeLayer(layers[t]); layers[t] = L.layerGroup(); }
  if (layers.newcov) map.removeLayer(layers.newcov);
  layers.newcov = L.layerGroup();
  rows.forEach(r => {
    const tcls = {"Tier 1": "t1", "Tier 2": "t2", "Tier 3": "t3"}[r.tier];
    const m = L.circleMarker([r.latitude, r.longitude], {radius: 8, color: "#1c2b3a", weight: 1.5,
      fillColor: TIER_COLOR[r.tier], fillOpacity: 1})
      .bindPopup(`<h4>#${r.rank} ${esc(r.station_name)}</h4>
        <span class="pill ${tcls}">${r.tier}</span> <span class="muted">${esc(r.site_type)} &middot; ${esc(r.district)}</span>
        <p><b>Why this site:</b> ${esc(r.why_this_site)}</p>
        <p class="small">Suggested hardware: ${esc(r.recommended_hardware)}<br>
        Nearest verified charger ${r.nearest_verified_charger_km} km &middot; est. cost &#8377;${fmt(r.estimated_installation_cost)}<br>
        Dataset label: ${esc(r.action_recommendation)}</p>`);
    layers[r.tier].addLayer(m);
    layers.newcov.addLayer(L.circle([r.latitude, r.longitude], {radius: 5000, color: TIER_COLOR[r.tier], weight: 1, dashArray: "4 4", fillOpacity: .03}));
  });
  syncCheckboxes();
}

// ---------------------------------------------------------------- UI
function syncCheckboxes() {
  document.querySelectorAll("input[data-layer]").forEach(cb => {
    const names = cb.dataset.layer === "coverage" ? ["coverage", "newcov"] : [cb.dataset.layer];
    names.forEach(n => {
      const l = layers[n];
      if (!l) return;
      if (cb.checked && !map.hasLayer(l)) l.addTo(map);
      if (!cb.checked && map.hasLayer(l)) map.removeLayer(l);
    });
  });
  Object.keys(TIER_COLOR).forEach(t => layers[t] && map.hasLayer(layers[t]) && layers[t].eachLayer(m => m.bringToFront && m.bringToFront()));
}
document.querySelectorAll("input[data-layer]").forEach(cb => cb.addEventListener("change", syncCheckboxes));

document.querySelectorAll("input[name=surface]").forEach(r => r.addEventListener("change", e => {
  [districtLayer, gridLayer].forEach(l => map.hasLayer(l) && map.removeLayer(l));
  if (e.target.value === "districts") districtLayer.addTo(map).bringToBack();
  if (e.target.value === "grid") gridLayer.addTo(map).bringToBack();
  drawScale(e.target.value);
}));

function drawScale(kind) {
  const el = document.getElementById("scale"), title = document.getElementById("scale-title");
  if (kind === "grid") {
    title.textContent = "Unmet 2030 demand per cell (weighted EVs)";
    el.innerHTML = GAP_COLORS.map((c, i) => `<i style="background:${c}"></i><span>${fmt(gridBreaks[i])} - ${fmt(gridBreaks[i + 1])}</span>`).join("");
  } else if (kind === "districts") {
    title.textContent = "District gap score (0-100)";
    el.innerHTML = GAP_COLORS.map((c, i) => `<i style="background:${c}"></i><span>${i * 20} - ${i * 20 + 20}${i === 0 ? " (least need)" : i === 4 ? " (most need)" : ""}</span>`).join("");
  } else { title.textContent = "No shading"; el.innerHTML = ""; }
}

function showDistrict(name) {
  const r = districtRows[name];
  if (!r) return;
  document.getElementById("district-card").innerHTML = `
    <h3>${esc(name)} <span class="pill ${r.priority_level}">${r.priority_level}</span></h3>
    <p>Gap score <b>${r.gap_score}</b>/100</p>
    <table><tbody>
      <tr><td>EVs today</td><td class="num">${fmt(r.total_district_ev_registrations)}</td></tr>
      <tr><td>EVs 2030 (low / base / high)</td><td class="num">${lakh(r.ev_2030_low)} / ${lakh(r.ev_2030_base)} / ${lakh(r.ev_2030_high)}</td></tr>
      <tr><td>Chargers (verified)</td><td class="num">${fmt(r.chargers_in_analysis)} (${fmt(r.chargers_verified)})</td></tr>
      <tr><td>EVs per charger</td><td class="num">${fmt(r.evs_per_charger_district)}</td></tr>
      <tr><td>Required by 2030</td><td class="num">${fmt(r.required_chargers_2030)}</td></tr>
      <tr><td>Gap</td><td class="num">${fmt(r.gap)}</td></tr>
      <tr><td>Proposed sites</td><td class="num">${r.new_sites_recommended}</td></tr>
    </tbody></table>
    <p class="small">${esc(r.why_this_district)}</p>`;
}

document.getElementById("district").addEventListener("change", async e => {
  state.district = e.target.value;
  if (state.district === "All") map.fitBounds(districtLayer.getBounds());
  else {
    districtLayer.eachLayer(l => { if (l.feature.properties.district === state.district) map.fitBounds(l.getBounds()); });
    showDistrict(state.district);
  }
  await Promise.all([loadChargers(), loadRecommendations()]);
});

init();
