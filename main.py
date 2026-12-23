
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from simulation.engine import FireSimulation


app = FastAPI(
    title="FIRELINE API",
    description="Wildfire Simulation and Decision Support Platform",
    version="1.0.0"
)

simulation = FireSimulation(
    rows=64,
    cols=64,
    time_step_minutes=10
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

    simulation.advance_step()

    return simulation.get_fire_summary()


@app.get("/simulation/summary")
def simulation_summary():

    return simulation.get_fire_summary()
