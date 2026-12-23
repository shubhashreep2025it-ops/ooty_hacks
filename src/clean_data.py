"""Write dataset/india_wildfire_cleaned_v3.xlsx (all 32,000 rows cleaned, with season and cleaning/audit logs)."""
import pandas as pd
from pipeline import ROOT, load, clean, violations, get_season

d = load()
before = violations(d)
c = clean(d)
after = violations(c)
c["season"] = c["date"].dt.month.map(get_season)

log = pd.DataFrame([
    ["Impossible values", "humidity, NDVI, EVI, fuel/soil moisture, dryness, temperatures, wind direction", "Clipped to physical range"],
    ["30-day rain below 7-day rain", "rainfall_prev_30d_mm", "Set to at least the 7-day value"],
    ["Thunderstorm flag disagreed with lightning count (synthetic rows)", "thunderstorm", "Set from lightning_count_prev_24h"],
    ["Dead fuel moisture above live (synthetic rows)", "fuel_moisture_dead_pct", "Capped at live moisture"],
    ["Elevation of exactly 0 m (20.5% of original rows, placeholder)", "elevation_m", "Set to missing"],
    ["Generated rows", "is_synthetic = 1", "Kept in file, excluded from training: randomized month (8.4% match) breaks seasonal alignment"],
    ["Coordinates (31% randomly re-sampled in source)", "latitude, longitude", "Kept in file, not used by the model"],
    ["State one-hot dummies", "state_*", "Excluded in v3 modeling: all 23 states share identical synthetic climate/target distributions"],
    ["Identifiers and split labels", "record_id, split, source_record_id, data_origin", "Never used as features"],
], columns=["issue", "columns", "action"])

counts = pd.DataFrame({
    "rule": list(before),
    "violations_before": list(before.values()),
    "violations_after": [after[k] for k in before],
})

out_path = ROOT / "dataset" / "india_wildfire_cleaned_v3.xlsx"
with pd.ExcelWriter(out_path) as w:
    c.drop(columns=["pdate"], errors="ignore").to_excel(w, sheet_name="features_clean", index=False)
    log.to_excel(w, sheet_name="cleaning_log", index=False)
    counts.to_excel(w, sheet_name="rule_checks", index=False)

print(f"Wrote {out_path}")
print(counts.to_string(index=False))
