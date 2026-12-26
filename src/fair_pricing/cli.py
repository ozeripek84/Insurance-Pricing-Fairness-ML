"""uv run pricing train | price | check | gate | serve"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import data, product
from .data import KEY, LOSS, POLICY, YEARS
from .markets import MARKETS


def policies(args) -> pd.DataFrame:
    """A CSV file with the columns of the country, or its test policies."""
    if not args.file:
        return data.take(data.load(args.country), "test")
    table = pd.read_csv(args.file, dtype=dict.fromkeys(MARKETS[args.country].names, str))
    missing = [c for c in MARKETS[args.country].inputs if c not in table]
    if missing:
        raise SystemExit(f"{args.file} has no column {', '.join(missing)}.")
    if LOSS in table and YEARS not in table:
        raise SystemExit(f"{args.file} has claims but no column {YEARS}.")
    return table


def train(args) -> None:
    for country in [args.country] if args.country else MARKETS:
        ours = product.train(data.load(country), country)
        product.save(ours, args.model)
        base = ours.about["glm"]["base"]
        print(f"{country}: {ours.about['policies']:,} policies, base price {base:.2f} euros a year")


def price(args) -> None:
    ours, table = product.load(args.country, args.model), policies(args)
    out = table[[c for c in (POLICY, KEY) if c in table][:1]].assign(
        glm=ours.glm(table), boosting=ours.boosting(table)
    )
    out.to_csv(args.out or sys.stdout, index=False, float_format="%.2f")


def check(args) -> None:
    print(
        json.dumps(product.check(product.load(args.country, args.model), policies(args)), indent=1)
    )


def gate(args) -> None:
    """Red when the order got worse or the premiums no longer meet the claims."""
    found = product.check(product.load(args.country, args.model), policies(args))["result"]
    mine = found["boosting"]
    print(f"Gini {mine['gini']}, floor {args.gini}; premiums over claims "
          f"{mine['premiums over claims']}, at most {args.off:.0%} off")  # fmt: skip
    if mine["gini"] < args.gini or abs(mine["premiums over claims"] - 1) > args.off:
        raise SystemExit("The tariff is worse than allowed.")


def serve(args) -> None:
    import uvicorn

    from .service import create

    uvicorn.run(create(args.model), host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pricing", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name: str, run, text: str) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=text)
        p.set_defaults(run=run)
        p.add_argument("--model", type=Path, default=product.FOLDER, help="folder of the tariffs")
        return p

    p = add("train", train, "get the data and train both tariffs")
    p.add_argument("--country", choices=list(MARKETS), help="only this one")
    for name, run, text in (
        ("price", price, "price every policy of a CSV file"),
        ("check", check, "what moved, and do the premiums cover the claims?"),
        ("gate", gate, "stop if the tariff is worse than allowed"),
    ):
        p = add(name, run, text)
        p.add_argument("file", nargs="?", type=Path, help="CSV file; else the test policies")
        p.add_argument("--country", choices=list(MARKETS), default="france")
        if name == "price":
            p.add_argument("--out", type=Path, help="CSV file; the screen if left out")
        if name == "gate":
            p.add_argument("--gini", type=float, required=True, help="the lowest Gini allowed")
            p.add_argument("--off", type=float, default=0.1, help="how far the total may be off")
    p = add("serve", serve, "start the service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
