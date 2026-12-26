"""Two open files of motor insurers: France (freMTPL2, about 2011 to 2013) and Belgium (beMTPL97).

The data never enters the repository. `fetch` gets it from the publisher's repository (CASdatasets,
one fixed version), without an account, and checks that it is the version that was measured.
"""

import hashlib
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
VERSION = "a609b07b3a72acde087e2aba54544f5ad30fbb79"
SOURCE = f"https://raw.githubusercontent.com/dutangc/CASdatasets/{VERSION}/data"
SHA256 = {
    "freMTPL2freq": "82c8598513d9fa78226b6c7d271a9940eca4b8083e9e32320a75d377bdfe15a3",
    "freMTPL2sev": "78e6e5016ae046603b37e88ff8ad8ca327f5d59f827c1f75d140388de09b14b3",
    "beMTPL97": "955a821a7a693bf18076c425e4d5a5a99889f3c89e1fbd99eca6239c11e963a6",
}
FILES = {"france": ["freMTPL2freq", "freMTPL2sev"], "belgium": ["beMTPL97"]}
BY_HAND = """GitHub did not give {name}.rda ({reason}). No other data is used instead.
Get it by hand from https://github.com/dutangc/CASdatasets/tree/master/data, save it in {folder}
and start again."""

MOST_CLAIMS, LARGE = 4, 100_000.0
POLICY, KEY, YEARS = "policy", "driver", "years"
CLAIMS, PAID, LOSS, ALL = "claims", "paid", "loss", "loss, uncapped"
# Known only when the year is over. None of them may enter a price.
AFTERWARDS = [CLAIMS, PAID, LOSS, ALL]


def fetch(name: str) -> Path:
    file = DATA / f"{name}.rda"
    if not file.exists():
        DATA.mkdir(exist_ok=True)
        try:
            with urllib.request.urlopen(f"{SOURCE}/{name}.rda", timeout=120) as answer:
                body = answer.read()
        except (OSError, urllib.error.URLError) as e:
            raise SystemExit(BY_HAND.format(name=name, reason=e, folder=DATA)) from e
        file.write_bytes(body)
    if hashlib.sha256(file.read_bytes()).hexdigest() != SHA256[name]:
        raise SystemExit(f"{file} is not the version that was measured here. Delete it, try again.")
    return file


def read(name: str) -> pd.DataFrame:
    import rdata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rdata.read_rda(fetch(name))[name].reset_index(drop=True)


def _number(policy: pd.Series) -> pd.Series:
    return policy.astype(str).astype(float).astype(int)  # '1e+05' is among them


def france(policies: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """One row for each piece of a contract. A contract is cut when something changes, so the same
    car and driver come back; what stays the same over the years is their key."""
    amount = claims.assign(policy=_number(claims["IDpol"]))
    amount = amount.assign(small=amount["ClaimAmount"].clip(upper=LARGE)).groupby("policy")
    paid = amount[["small", "ClaimAmount"]].sum()
    policy = _number(policies["IDpol"])
    number = policies["ClaimNb"].astype(int)
    born = policies["DrivAge"].astype(int) - policies["VehAge"].astype(int)
    same = ["VehPower", "VehBrand", "VehGas", "Density", "Region"]
    key = policies[same].astype(str).assign(born=born.astype(str)).agg("|".join, axis=1)
    out = policies[["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]].astype(float)
    for c in ("VehBrand", "VehGas", "Region"):
        out[c] = policies[c].astype(str)
    return out.assign(
        **{
            POLICY: policy, KEY: key, YEARS: policies["Exposure"].clip(upper=1.0),
            CLAIMS: number.clip(upper=MOST_CLAIMS), PAID: number,
            LOSS: policy.map(paid["small"]).fillna(0.0),
            ALL: policy.map(paid["ClaimAmount"]).fillna(0.0),
        }
    )  # fmt: skip


def belgium(policies: pd.DataFrame) -> pd.DataFrame:
    number = policies["nclaims"].astype(int)
    out = policies[["ageph", "bm", "power", "agec", "long", "lat"]].astype(float)
    for c in ("coverage", "fuel", "use", "fleet", "sex"):
        out[c] = policies[c].astype(str)
    average = policies["average"].astype(float).fillna(0.0)
    return out.assign(
        **{
            "zone": policies["postcode"].astype(int) // 1000,
            POLICY: policies["id"].astype(int), KEY: "be" + policies["id"].astype(str),
            YEARS: policies["expo"].clip(upper=1.0),
            CLAIMS: number.clip(upper=MOST_CLAIMS), PAID: number,
            LOSS: average.clip(upper=LARGE) * number, ALL: average * number,
        }
    ).astype({"zone": str})  # fmt: skip


def load(country: str) -> pd.DataFrame:
    file = DATA / f"{country}.parquet"
    if not file.exists():
        make = {"france": france, "belgium": belgium}[country]
        make(*(read(name) for name in FILES[country])).to_parquet(file, index=False)
    return pd.read_parquet(file)


def part(table: pd.DataFrame) -> np.ndarray:
    """train (six in ten), tune (two), test (two): decided by car and driver, not by row."""
    code, keys = pd.factorize(table[KEY])
    tenth = np.array([int(hashlib.sha256(k.encode()).hexdigest(), 16) % 10 for k in keys])
    return np.array(["train"] * 6 + ["tune"] * 2 + ["test"] * 2)[tenth][code]


def take(table: pd.DataFrame, name: str) -> pd.DataFrame:
    return table[part(table) == name]
