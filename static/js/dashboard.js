// Decision dashboard: KPIs, growth, top-10, type mix, need vs supply, district table.
Chart.defaults.font.family = "Archivo, system-ui, sans-serif";
Chart.defaults.color = "#3c4d5d";
const PRI = {Critical: "#d7301f", Moderate: "#e8862a", Adequate: "#2f5d9e"};
const charts = {};
let allDistricts = [];

function draw(id, cfg) { if (charts[id]) charts[id].destroy(); charts[id] = new Chart(document.getElementById(id), cfg); }
const opts = (extra = {}) => ({responsive: true, maintainAspectRatio: false, plugins: {legend: {position: "bottom"}}, ...extra});

async function refresh() {
  const district = document.getElementById("d-district").value;
  const syn = document.getElementById("d-synth").checked ? 1 : 0;
  const q = `?district=${encodeURIComponent(district)}&synthetic=${syn}`;
  const [s, g] = await Promise.all([fetch("/api/summary" + q).then(r => r.json()), fetch("/api/growth" + q).then(r => r.json())]);

  document.getElementById("k-evs").textContent = lakh(s.evs_today);
  document.getElementById("k-ch").textContent = fmt(s.chargers);
  document.getElementById("k-ch-l").textContent = syn ? `Chargers (${fmt(s.chargers_verified)} verified)` : "Verified chargers only";
  document.getElementById("k-epc").textContent = fmt(s.evs_per_charger);
  document.getElementById("k-crit").textContent = s.critical_districts;
  document.getElementById("k-req").textContent = lakh(s.required_2030);
  document.getElementById("k-gap").textContent = lakh(s.gap_2030);

  draw("c-growth", {type: "line", data: {labels: g.years, datasets: [
    {label: "High", data: g.high, borderColor: "#d7301f", borderDash: [5, 4], pointRadius: 0},
    {label: "Base", data: g.base, borderColor: "#1c2b3a", borderWidth: 3, pointRadius: 3},
    {label: "Low", data: g.low, borderColor: "#2f5d9e", borderDash: [5, 4], pointRadius: 0}]},
    options: opts({scales: {y: {ticks: {callback: v => lakh(v)}}}})});

  const mix = s.charger_type_mix;
  document.getElementById("mix-note").textContent = syn
    ? "Synthetic estimates copy the verified mix, so this mostly reflects the verified stations."
    : "Verified stations only.";
  draw("c-mix", {type: "doughnut", data: {labels: Object.keys(mix), datasets: [{data: Object.values(mix),
    backgroundColor: ["#1e8c5a", "#2f5d9e", "#e8862a", "#a9b4c2"], borderColor: "#fff", borderWidth: 2}]},
    options: opts({cutout: "58%"})});
}

async function loadDistricts() {
  allDistricts = await fetch("/api/districts").then(r => r.json());
  const top = allDistricts.slice(0, 10);
  draw("c-top", {type: "bar", data: {labels: top.map(d => d.district), datasets: [{label: "Gap score",
    data: top.map(d => d.gap_score), backgroundColor: top.map(d => PRI[d.priority_level])}]},
    options: opts({indexAxis: "y", plugins: {legend: {display: false},
      tooltip: {callbacks: {afterLabel: c => top[c.dataIndex].why_this_district}}}, scales: {x: {max: 100}}})});

  const levels = ["Critical", "Moderate", "Adequate"];
  const sum = (lvl, k) => allDistricts.filter(d => d.priority_level === lvl).reduce((a, d) => a + d[k], 0);
  draw("c-need", {type: "bar", data: {labels: levels, datasets: [
    {label: "Existing points", data: levels.map(l => sum(l, "existing_charging_points")), backgroundColor: "#1e8c5a"},
    {label: "Needed by 2030", data: levels.map(l => sum(l, "required_chargers_2030")), backgroundColor: "#c8321e"}]},
    options: opts({scales: {y: {ticks: {callback: v => lakh(v)}}}})});

  document.querySelector("#t-districts tbody").innerHTML = allDistricts.map(d => `<tr>
    <td>${d.district}${d.district_data_origin === "imputed" ? " *" : ""}</td>
    <td><span class="pill ${d.priority_level}">${d.priority_level}</span></td>
    <td class="num">${d.gap_score}</td><td class="num">${fmt(d.total_district_ev_registrations)}</td>
    <td class="num">${fmt(d.ev_2030_base)}</td><td class="num">${fmt(d.chargers_in_analysis)} (${fmt(d.chargers_verified)})</td>
    <td class="num">${fmt(d.evs_per_charger_district)}</td><td class="num">${fmt(d.required_chargers_2030)}</td>
    <td class="num">${fmt(d.gap)}</td><td class="num">${d.new_sites_recommended}</td></tr>`).join("")
    + `<tr><td colspan="10" class="small muted">* Mumbai Suburban is missing from the source dataset; its EV numbers are imputed from Mumbai City per-capita rates.</td></tr>`;
}

document.getElementById("d-district").addEventListener("change", refresh);
document.getElementById("d-synth").addEventListener("change", refresh);
loadDistricts();
refresh();
