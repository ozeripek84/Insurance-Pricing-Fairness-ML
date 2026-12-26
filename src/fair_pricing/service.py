"""A small service: a car, its driver and its place go in, two prices and their reasons come out.

uv run pricing serve
"""

from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import product

NOTE = "A portfolio project. Not insurance advice, not financial advice, and not an offer."


def number(low: float, high: float):
    return Annotated[float, Field(ge=low, le=high, allow_inf_nan=False)]


class French(BaseModel):
    model_config = ConfigDict(extra="forbid")
    DrivAge: number(18, 110)
    BonusMalus: number(50, 350)
    VehAge: number(0, 120)
    VehPower: number(1, 60)
    Density: number(0, 60_000)
    VehBrand: str
    VehGas: Literal["Diesel", "Regular"]
    Region: str


class Belgian(BaseModel):
    """There is no field for the sex of the driver: it may not set the price."""

    model_config = ConfigDict(extra="forbid")
    ageph: number(18, 110)
    bm: number(0, 22)
    power: number(1, 1000)
    agec: number(0, 120)
    long: number(2.5, 6.5)
    lat: number(49.4, 51.6)
    coverage: Literal["TPL", "TPL+", "TPL++"]
    fuel: Literal["diesel", "gasoline"]
    use: Literal["private", "work"]
    fleet: Literal["0", "1"]
    zone: str


class Answer(BaseModel):
    glm: float
    boosting: float
    reasons: dict[str, dict[str, float | str]]
    outside_training_range: list[str]
    note: str = NOTE


def create(folder: Path = product.FOLDER) -> FastAPI:
    ours = {c: product.load(c, folder) for c in product.MARKETS if (folder / c).exists()}
    if not ours:
        raise SystemExit(f"There is no tariff in {folder}. Train one first: uv run pricing train")
    app = FastAPI(title="Motor insurance prices", description=NOTE)

    def price(country: str, body: BaseModel) -> Answer:
        if country not in ours:
            raise HTTPException(404, f"No tariff for {country} has been trained.")
        mine, one = ours[country], pd.DataFrame([body.model_dump()])
        for c, known in mine.about["levels"].items():
            if one[c][0] not in known:
                raise HTTPException(422, f"{c}: {one[c][0]!r} is not one of {', '.join(known)}")
        limits = mine.about["limits"]
        return Answer(
            glm=round(float(mine.glm(one)[0]), 2),
            boosting=round(float(mine.boosting(one)[0]), 2),
            reasons=mine.reasons(one),
            outside_training_range=[c for c, (a, b) in limits.items() if not a <= one[c][0] <= b],
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "policies": {c: p.about["policies"] for c, p in ours.items()}}

    @app.post("/france/price")
    def france(policy: French) -> Answer:
        return price("france", policy)

    @app.post("/belgium/price")
    def belgium(policy: Belgian) -> Answer:
        return price("belgium", policy)

    return app
