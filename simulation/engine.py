
from simulation.fire_state import FireCell, FireStatus


class FireSimulation:
    def __init__(self, rows: int, cols: int, time_step_minutes: int = 10):

        if rows <= 0 or cols <= 0:
            raise ValueError("Grid dimensions must be positive")

        if time_step_minutes <= 0:
            raise ValueError("Time step must be positive")

        self.rows = rows
        self.cols = cols
        self.time_step_minutes = time_step_minutes

        self.current_time_minutes = 0

        self.grid = [
            [FireCell(row, col) for col in range(cols)]
            for row in range(rows)
        ]

    def ignite_cell(self, row: int, col: int):

        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError("Cell is outside the simulation grid")

        self.grid[row][col].ignite()

    def advance_step(self):

        self.current_time_minutes += self.time_step_minutes

        for row in self.grid:
            for cell in row:
                cell.newly_affected = False

                if cell.status == FireStatus.BURNING:
                    cell.update_duration(self.time_step_minutes)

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
