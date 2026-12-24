
from dataclasses import dataclass


@dataclass
class TerrainCell:
    row: int
    col: int

    elevation_m: float | None = None
    slope_degrees: float | None = None
    aspect_degrees: float | None = None

    fuel_load_kg_m2: float | None = None
    fuel_moisture: float | None = None

    vegetation_type: str | None = None

    def validate(self):
        if self.row < 0 or self.col < 0:
            raise ValueError("Grid coordinates cannot be negative")

        if self.slope_degrees is not None:
            if not 0 <= self.slope_degrees <= 90:
                raise ValueError("Slope must be between 0 and 90 degrees")

        if self.aspect_degrees is not None:
            if not 0 <= self.aspect_degrees <= 360:
                raise ValueError("Aspect must be between 0 and 360 degrees")

        if self.fuel_load_kg_m2 is not None:
            if self.fuel_load_kg_m2 < 0:
                raise ValueError("Fuel load cannot be negative")

        if self.fuel_moisture is not None:
            if not 0 <= self.fuel_moisture <= 1:
                raise ValueError(
                    "Fuel moisture must be between 0 and 1"
                )

        return True


@dataclass
class TerrainGrid:
    rows: int
    cols: int
    cell_size_m: float

    def __post_init__(self):
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("Grid dimensions must be positive")

        if self.cell_size_m <= 0:
            raise ValueError("Cell size must be positive")
