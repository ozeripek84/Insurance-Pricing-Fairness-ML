"""What each country's file offers to a price, and how the actuary groups it."""

from dataclasses import dataclass

import pandas as pd

from .data import AFTERWARDS


@dataclass(frozen=True)
class Market:
    name: str
    groups: dict[str, tuple]  # numbers, and where each group of the GLM begins
    names: tuple[str, ...]  # columns with names instead of numbers
    raw: tuple[str, ...]  # numbers that only the trees and the curves get
    up: tuple[str, ...]  # more of it never makes the price fall
    protected: str  # the feature that is forbidden in the fairness part

    @property
    def inputs(self) -> list[str]:
        return [*self.groups, *self.raw, *self.names]

    def without(self, *columns: str) -> "Market":
        return Market(
            self.name,
            {c: g for c, g in self.groups.items() if c not in columns},
            tuple(c for c in self.names if c not in columns),
            tuple(c for c in self.raw if c not in columns),
            tuple(c for c in self.up if c not in columns),
            self.protected,
        )

    def knowing(self, column: str) -> "Market":
        """The same market with one more column that holds names."""
        return Market(
            self.name, self.groups, (*self.names, column), self.raw, self.up, self.protected
        )


FRANCE = Market(
    "france",
    groups={
        "DrivAge": (21, 26, 31, 41, 51, 61, 71),
        "BonusMalus": (51, 57, 64, 72, 85, 100, 101, 126),
        "VehAge": (1, 2, 5, 11, 16),
        "VehPower": (5, 6, 7, 8, 9, 11),
        "Density": (50, 100, 300, 1000, 3000, 10000),
    },
    names=("VehBrand", "VehGas", "Region"),
    raw=(),
    up=("BonusMalus", "Density"),
    protected="65 or older",
)
BELGIUM = Market(
    "belgium",
    groups={
        "ageph": (22, 26, 31, 36, 41, 51, 61, 71),
        "bm": (1, 2, 3, 5, 7, 9, 11, 14),
        "power": (35, 45, 55, 65, 75, 90, 110),
        "agec": (2, 5, 10, 15),
    },
    names=("coverage", "fuel", "use", "fleet", "zone"),
    raw=("long", "lat"),
    up=("bm",),
    protected="sex",
)
MARKETS = {"france": FRANCE, "belgium": BELGIUM}


def check_known(market: Market) -> None:
    """A price is set before the year begins. What only the year brings must not be in it."""
    late = [c for c in market.inputs if c in AFTERWARDS]
    if late:
        raise ValueError(f"Known only after the year: {', '.join(late)}")


def with_protected(table: pd.DataFrame, market: Market) -> pd.DataFrame:
    """France has no sex; there, 65 or older is treated as if it were forbidden."""
    if market.protected in table:
        return table
    return table.assign(
        **{market.protected: (table["DrivAge"] >= 65).map({True: "yes", False: "no"})}
    )
