import unittest

from simulation.engine import FireSimulation
from simulation.geography import coordinates_to_cell


class GeographyTests(unittest.TestCase):
    def test_bandipur_center_maps_to_center_cell(self):
        self.assertEqual(
            coordinates_to_cell(11.8, 76.75, 64, 64),
            (32, 32),
        )

    def test_coordinates_outside_study_window_are_rejected(self):
        with self.assertRaises(ValueError):
            coordinates_to_cell(45.0, 76.75, 64, 64)

    def test_adjacent_burned_cells_share_one_perimeter(self):
        simulation = FireSimulation(4, 4)
        simulation.ignite_cell(1, 1)
        simulation.ignite_cell(1, 2)

        perimeter = simulation.get_fire_perimeter()

        self.assertEqual(len(perimeter["features"]), 1)
        ring = perimeter["features"][0]["geometry"]["coordinates"][0]
        self.assertEqual(len(ring), 7)
        self.assertEqual(ring[0], ring[-1])

    def test_paused_simulation_does_not_advance(self):
        simulation = FireSimulation(4, 4)
        simulation.ignite_cell(1, 1)
        simulation.paused = True

        summary = simulation.advance_step()

        self.assertEqual(summary["simulation_time_minutes"], 0)
        self.assertTrue(summary["paused"])

    def test_environment_inputs_are_applied_and_bounded(self):
        simulation = FireSimulation(4, 4)
        simulation.set_environment(6.0, 270.0, 0.4)

        self.assertEqual(simulation.wind_speed_mps, 6.0)
        self.assertEqual(simulation.wind_direction_deg, 270.0)
        self.assertEqual(
            next(iter(simulation.terrain.values()))["fuel_moisture"],
            0.4,
        )
        with self.assertRaises(ValueError):
            simulation.set_environment(31.0, 270.0, 0.4)


if __name__ == "__main__":
    unittest.main()
