
import numpy as np

ROWS = 10
COLS = 10

TREE = 1
FIRE = 2
BURNED = 3

forest = None
simulation_step = 0


def reset_simulation():
    global forest, simulation_step

    forest = np.ones((ROWS, COLS), dtype=int)
    forest[5, 5] = FIRE

    simulation_step = 0

    return get_simulation_data()


def spread_fire():
    global forest, simulation_step

    new_forest = forest.copy()

    for i in range(ROWS):
        for j in range(COLS):

            if forest[i, j] == FIRE:

                new_forest[i, j] = BURNED

                neighbours = [
                    (i - 1, j),
                    (i + 1, j),
                    (i, j - 1),
                    (i, j + 1)
                ]

                for x, y in neighbours:

                    if 0 <= x < ROWS and 0 <= y < COLS:

                        if forest[x, y] == TREE:
                            new_forest[x, y] = FIRE

    forest = new_forest
    simulation_step += 1

    return get_simulation_data()


def get_simulation_data():

    return {
        "step": simulation_step,
        "forest": forest.tolist(),
        "active_fires": int(np.sum(forest == FIRE)),
        "burned_cells": int(np.sum(forest == BURNED)),
        "remaining_trees": int(np.sum(forest == TREE))
    }


# Initialize forest when backend starts
reset_simulation()
