"""Open-Meteo weather forecast integration with strict issue/valid-time anti-leakage checks."""
from datetime import datetime, timezone
import requests

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
]


def validate_forecast_timestamps(
    issue_time_utc: datetime,
    valid_time_utc: datetime,
    prediction_cutoff_utc: datetime,
) -> dict:
    """Ensure forecast was issued at/before prediction cutoff and applies to future valid_time."""
    if issue_time_utc.tzinfo is None or valid_time_utc.tzinfo is None or prediction_cutoff_utc.tzinfo is None:
        raise ValueError("All forecast timestamps must be timezone-aware UTC datetimes.")
    if issue_time_utc > prediction_cutoff_utc:
        raise ValueError("Temporal leakage: forecast issue_time_utc is after prediction_cutoff_utc.")
    if valid_time_utc <= prediction_cutoff_utc:
        raise ValueError("Invalid forecast valid_time_utc: must be strictly after prediction_cutoff_utc.")
    return {
        "valid": True,
        "lead_hours": round((valid_time_utc - issue_time_utc).total_seconds() / 3600.0, 2),
    }


def fetch_open_meteo_forecast(
    latitude: float,
    longitude: float,
    forecast_days: int = 2,
    timeout: int = 8,
) -> dict:
    """Fetch Open-Meteo operational forecast; never substitutes reanalysis data on failure."""
    issue_utc = datetime.now(timezone.utc)
    params = {
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "hourly": ",".join(FORECAST_VARS),
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
        if resp.status_code != 200:
            return {
                "status": "UNAVAILABLE",
                "source": "OPEN_METEO_FORECAST",
                "issue_time_utc": issue_utc.isoformat(),
                "error": f"HTTP {resp.status_code}",
                "data": None,
            }
        payload = resp.json()
        return {
            "status": "AVAILABLE",
            "source": "OPEN_METEO_FORECAST",
            "issue_time_utc": issue_utc.isoformat(),
            "error": None,
            "data": payload.get("hourly"),
        }
    except Exception as exc:
        return {
            "status": "UNAVAILABLE",
            "source": "OPEN_METEO_FORECAST",
            "issue_time_utc": issue_utc.isoformat(),
            "error": str(exc),
            "data": None,
        }
