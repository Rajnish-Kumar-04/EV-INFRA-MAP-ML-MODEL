# 3-minute demo script (record with OBS / Loom -> save as docs/demo_video.mp4)

**0:00 Home.** "Maharashtra has 174 verified public chargers on record; the Government reports 3,842. By 2030 it needs about 1.6 lakh
charging points." Point at the district map and the 38% -> 84% coverage figure.

**0:25 The data problem.** Methodology page, section 3: candidates vs chargers, Mumbai Suburban missing, the priority score is a formula
(R² 0.99). "We fixed or disclosed every one of these."

**0:50 Map.** Toggle verified (green) and synthetic (pale green) stations. Switch the surface to "Unmet demand grid". Show red highway
stretches; click one: "Samruddhi Mahamarg - 25 km rule needs N DC chargers." Click a Tier 1 site: read the *why this site* sentence.
Pick "Nagpur" in the district filter.

**1:40 Dashboard.** KPIs; untick "Count synthetic estimates" and watch the gap grow. Top-10 underserved; growth scenarios; model checks:
"GroupKFold by district, Spearman 0.89 - and we tell you why R² is negative."

**2:20 Estimator.** Pune, 2030, base: drag the ratio from 20 to 10 - the gap and AC/DC split update live. Switch to high scenario.

**2:45 Scale.** Roadmap PDF: config-driven, a new state is a YAML file; upload page accepts monthly VAHAN and switches the forecast to
gradient boosting automatically.
