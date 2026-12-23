
import math

from simulation.fire_state import FireCell, FireStatus
from simulation.propagation import (
    calculate_wind_factor,
    calculate_slope_factor,
    calculate_fuel_factor,
)


class FireSimulation:

    def __init__(
        self,
        rows,
        cols,
        time_step_minutes=10,
        burn_duration_limit_minutes=30
    ):

        if rows <= 0 or cols <= 0:
            raise ValueError("Grid dimensions must be positive")

        if time_step_minutes <= 0:
            raise ValueError("Time step must be positive")

        if burn_duration_limit_minutes <= 0:
            raise ValueError("Burn duration limit must be positive")

        self.rows = rows
        self.cols = cols

        self.time_step_minutes = time_step_minutes
        self.burn_duration_limit_minutes = burn_duration_limit_minutes

        self.current_time_minutes = 0

        self.grid = [
            [FireCell(row, col) for col in range(cols)]
            for row in range(rows)
        ]

        # Temporary environmental values for testing
        self.wind_speed_mps = 3.0
        self.wind_direction_deg = 90.0

        self.terrain = {}

        for row in range(rows):
            for col in range(cols):
                self.terrain[(row, col)] = {
                    "slope": 10.0,
                    "fuel_load": 1.5,
                    "fuel_moisture": 0.2
                }

    def ignite_cell(self, row, col):

        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError("Cell is outside simulation grid")

        self.grid[row][col].ignite()

    def advance_step(self):

        self.current_time_minutes += self.time_step_minutes

        burning_cells = []

        for row in range(self.rows):
            for col in range(self.cols):

                cell = self.grid[row][col]

                cell.newly_affected = False

                if cell.status == FireStatus.BURNING:
                    burning_cells.append((row, col))

        new_ignitions = []

        for row, col in burning_cells:

            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:

                    if dr == 0 and dc == 0:
                        continue

                    nr = row + dr
                    nc = col + dc

                    if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                        continue

                    neighbour = self.grid[nr][nc]

                    if neighbour.status != FireStatus.UNBURNED:
                        continue

                    direction = (
                        math.degrees(math.atan2(dc, -dr)) % 360
                    )

                    terrain = self.terrain[(nr, nc)]

                    wind = calculate_wind_factor(
                        self.wind_speed_mps,
                        self.wind_direction_deg,
                        direction
                    )

                    slope = calculate_slope_factor(
                        terrain["slope"]
                    )

                    fuel = calculate_fuel_factor(
                        terrain["fuel_load"],
                        terrain["fuel_moisture"]
                    )

                    score = wind * slope * fuel

                    probability = min(0.95, score * 0.05)

                    neighbour.burning_probability = probability

                    if probability >= 0.10:
                        new_ignitions.append((nr, nc))

        # Update existing fire duration and lifecycle
        for row, col in burning_cells:

            cell = self.grid[row][col]

            cell.update_duration(self.time_step_minutes)

            if cell.burn_duration_minutes >= self.burn_duration_limit_minutes:
                cell.mark_burned()

        # Ignite newly affected cells
        for row, col in set(new_ignitions):
            self.grid[row][col].ignite()

        return self.get_fire_summary()

    def get_fire_summary(self):

        burning = 0
        burned = 0
        affected = 0

        for row in self.grid:
            for cell in row:

                if cell.status == FireStatus.BURNING:
                    burning += 1

                elif cell.status == FireStatus.BURNED:
                    burned += 1

                if cell.cumulative_burned:
                    affected += 1

        return {
            "simulation_time_minutes": self.current_time_minutes,
            "burning_cells": burning,
            "burned_cells": burned,
            "cumulative_affected_cells": affected
        }
