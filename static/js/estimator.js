// Estimator: calls /api/estimate whenever an input changes (debounced while dragging).
const $ = (id) => document.getElementById(id);
let timer, seq = 0;

async function run() {
  const my = ++seq;
  $("e-year-v").textContent = $("e-year").value;
  $("e-ratio-v").textContent = $("e-ratio").value;
  const q = new URLSearchParams({district: $("e-district").value, year: $("e-year").value,
    ratio: $("e-ratio").value, scenario: $("e-scen").value, synthetic: $("e-synth").checked ? 1 : 0});
  const r = await fetch("/api/estimate?" + q).then(x => x.json());
  if (my !== seq) return;               // a newer request is on its way
  if (r.error) { $("r-expl").textContent = r.error; return; }
  $("r-scope").textContent = `${r.district}, ${r.year}, ${r.scenario} scenario`;
  $("r-gap").textContent = fmt(r.gap);
  $("r-req").textContent = fmt(r.required_chargers);
  $("r-exist").textContent = fmt(r.existing_charging_points);
  $("r-ac").textContent = fmt(r.recommended_new_ac);
  $("r-dc").textContent = fmt(r.recommended_new_dc);
  const tot = Math.max(1, r.recommended_new_ac + r.recommended_new_dc);
  $("b-ac").style.width = (100 * r.recommended_new_ac / tot) + "%";
  $("b-dc").style.width = (100 * r.recommended_new_dc / tot) + "%";
  $("r-evs").textContent = fmt(r.ev_total);
  const c = r.ev_by_class;
  $("r-cls").textContent = [c["2W"], c["3W"], c["4W"], c["Commercial"]].map(fmt).join(" / ");
  $("r-w").textContent = fmt(r.weighted_ev);
  $("r-corr").textContent = fmt(r.corridor_dc_needed);
  $("r-st").textContent = fmt(r.existing_stations);
  $("r-cov").textContent = r.coverage_pct + "%";
  $("r-expl").textContent = r.explanation;
}

const debounced = () => { clearTimeout(timer); timer = setTimeout(run, 120); };
["e-district", "e-scen", "e-synth"].forEach(id => $(id).addEventListener("change", run));
["e-year", "e-ratio"].forEach(id => $(id).addEventListener("input", debounced));
run();
