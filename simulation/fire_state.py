
from dataclasses import dataclass
from enum import Enum


class FireStatus(str, Enum):
    UNBURNED = "unburned"
    BURNING = "burning"
    BURNED = "burned"


@dataclass
class FireCell:
    row: int
    col: int

    latitude: float | None = None
    longitude: float | None = None

    status: FireStatus = FireStatus.UNBURNED

    burning_probability: float = 0.0

    burn_duration_minutes: int = 0

    cumulative_burned: bool = False
    newly_affected: bool = False

    def __post_init__(self):
        if self.row < 0 or self.col < 0:
            raise ValueError("Grid row and column cannot be negative")

        if not 0.0 <= self.burning_probability <= 1.0:
            raise ValueError(
                "Burning probability must be between 0 and 1"
            )

    def ignite(self):
        self.status = FireStatus.BURNING
        self.burning_probability = 1.0
        self.newly_affected = not self.cumulative_burned
        self.cumulative_burned = True

    def mark_burned(self):
        self.status = FireStatus.BURNED
        self.burning_probability = 0.0
        self.newly_affected = False

    def update_duration(self, minutes: int):
        if minutes < 0:
            raise ValueError("Duration cannot be negative")

        if self.status == FireStatus.BURNING:
            self.burn_duration_minutes += minutes
