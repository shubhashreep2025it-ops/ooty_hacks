
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from simulation.engine import FireSimulation


app = FastAPI(
    title="FIRELINE API",
    description="Wildfire Simulation and Decision Support Platform",
    version="1.0.0"
)

# Simulation configuration
GRID_ROWS = 64
GRID_COLS = 64
TIME_STEP_MINUTES = 10

simulation = FireSimulation(
    rows=GRID_ROWS,
    cols=GRID_COLS,
    time_step_minutes=TIME_STEP_MINUTES
)


class IgnitionRequest(BaseModel):
    row: int
    col: int


@app.get("/")
def home():
    return {
        "project": "FIRELINE",
        "message": "Wildfire Simulation API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/simulation/ignite")
def ignite_fire(request: IgnitionRequest):

    try:
        simulation.ignite_cell(request.row, request.col)

        return {
            "message": "Fire ignition registered",
            "row": request.row,
            "col": request.col
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.post("/simulation/step")
def advance_simulation():

    return simulation.advance_step()


@app.get("/simulation/summary")
def simulation_summary():

    return simulation.get_fire_summary()


@app.post("/simulation/reset")
def reset_simulation():

    global simulation

    simulation = FireSimulation(
        rows=GRID_ROWS,
        cols=GRID_COLS,
        time_step_minutes=TIME_STEP_MINUTES
    )

    return {
        "message": "Simulation reset successfully",
        "simulation": simulation.get_fire_summary()
    }
