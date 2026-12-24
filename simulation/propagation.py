
import math


def calculate_wind_factor(
    wind_speed_mps: float,
    wind_direction_deg: float,
    spread_direction_deg: float
) -> float:

    if wind_speed_mps < 0:
        raise ValueError("Wind speed cannot be negative")

    if not 0 <= wind_direction_deg <= 360:
        raise ValueError("Invalid wind direction")

    if not 0 <= spread_direction_deg <= 360:
        raise ValueError("Invalid spread direction")

    angle_difference = math.radians(
        (wind_direction_deg - spread_direction_deg + 180) % 360 - 180
    )

    return math.exp(
        0.05 * wind_speed_mps * math.cos(angle_difference)
    )


def calculate_slope_factor(slope_degrees: float) -> float:

    if not 0 <= slope_degrees <= 90:
        raise ValueError("Slope must be between 0 and 90 degrees")

    return math.exp(0.069 * slope_degrees)


def calculate_fuel_factor(
    fuel_load_kg_m2: float,
    fuel_moisture: float
) -> float:

    if fuel_load_kg_m2 < 0:
        raise ValueError("Fuel load cannot be negative")

    if not 0 <= fuel_moisture <= 1:
        raise ValueError("Fuel moisture must be between 0 and 1")

    return fuel_load_kg_m2 * (1 - fuel_moisture)


def calculate_spread_score(
    wind_factor: float,
    slope_factor: float,
    fuel_factor: float
) -> float:

    if min(wind_factor, slope_factor, fuel_factor) < 0:
        raise ValueError("Factors cannot be negative")

    return wind_factor * slope_factor * fuel_factor
