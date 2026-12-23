"""Sentinel-2 vegetation index (NDVI, NDMI, EVI) interface with cloud & anti-leakage guards."""
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Sentinel2Observation:
    grid_cell_id: str
    acquisition_time_utc: datetime | None
    cloud_cover_pct: float | None
    ndvi: float | None = None
    ndmi: float | None = None
    evi: float | None = None
    source: str = "SENTINEL2_L2A"


def compute_spectral_indices(b02: float, b04: float, b08: float, b11: float) -> dict[str, float | None]:
    """Compute NDVI, NDMI, and EVI from Sentinel-2 surface reflectance bands (scaled 0-1)."""
    ndvi = (b08 - b04) / (b08 + b04) if (b08 + b04) != 0 else None
    ndmi = (b08 - b11) / (b08 + b11) if (b08 + b11) != 0 else None
    denom = b08 + 6.0 * b04 - 7.5 * b02 + 1.0
    evi = 2.5 * (b08 - b04) / denom if denom != 0 else None
    return {
        "ndvi": round(float(ndvi), 4) if ndvi is not None else None,
        "ndmi": round(float(ndmi), 4) if ndmi is not None else None,
        "evi": round(float(evi), 4) if evi is not None else None,
    }


def validate_sentinel2_observation(
    obs: Sentinel2Observation,
    prediction_cutoff_utc: datetime,
    max_cloud_pct: float = 30.0,
) -> dict:
    """Validate Sentinel-2 acquisition timestamp and cloud contamination; never fabricates missing imagery."""
    if obs.acquisition_time_utc is None:
        return {"status": "MISSING_IMAGERY", "usable": False, "ndvi": None, "ndmi": None, "evi": None}

    if obs.acquisition_time_utc.tzinfo is None or prediction_cutoff_utc.tzinfo is None:
        raise ValueError("Sentinel-2 acquisition_time_utc and prediction_cutoff_utc must be timezone-aware UTC.")

    if obs.acquisition_time_utc > prediction_cutoff_utc:
        raise ValueError("Temporal leakage: Sentinel-2 acquisition_time_utc is after prediction_cutoff_utc.")

    if obs.cloud_cover_pct is None or obs.cloud_cover_pct > max_cloud_pct:
        return {"status": "CLOUD_CONTAMINATED", "usable": False, "ndvi": None, "ndmi": None, "evi": None}

    return {
        "status": "VALID",
        "usable": True,
        "ndvi": obs.ndvi,
        "ndmi": obs.ndmi,
        "evi": obs.evi,
    }
