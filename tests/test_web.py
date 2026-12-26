"""The prices in the browser are the same numbers as in Python."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from fair_pricing import models, webmodel
from fair_pricing.data import ROOT

R = np.random.default_rng(0)


@pytest.fixture(scope="module", params=["invented", "shipped"])
def model(request, france, belgium, tmp_path_factory):
    if request.param == "shipped":
        if not webmodel.FILE.exists():
            pytest.skip("web/model.json is not there yet")
        return webmodel.load(), webmodel.FILE
    file = tmp_path_factory.mktemp("web") / "model.json"
    with pytest.MonkeyPatch.context() as m:
        m.setattr(models, "tuned", lambda n: {"alpha": 1e-4})
        m.setattr(webmodel, "SETTINGS", webmodel.SETTINGS | {"min_child_samples": 50})
        ours = {
            "france": webmodel.train(france, "france"),
            "belgium": webmodel.train(belgium, "belgium"),
        }
    file.write_text(json.dumps(ours))
    return ours, file


def anyone(model: dict) -> dict:
    one = {
        c: float(R.integers(int(low), int(high) + 5))
        for c, (low, _, high) in model["limits"].items()
    }
    return one | {c: str(R.choice(names)) for c, names in model["names"].items()}


def run_js(file, body: str, payload) -> list:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    code = f"""import * as m from "{(ROOT / "web" / "model.js").as_uri()}";import fs from "fs";
      const model = JSON.parse(fs.readFileSync({json.dumps(str(file))}));
      const input = JSON.parse(fs.readFileSync(0));
      console.log(JSON.stringify(input.map((x) => {body})));"""
    r = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("country", ["france", "belgium"])
def test_javascript_and_python_agree(model, country):
    ours, file = model
    people = [anyone(ours[country]) for _ in range(300)]
    theirs = run_js(file, f"m.price(model.{country}, x)", people)
    assert len({round(t["boosting"], 2) for t in theirs}) > 50
    for one, other in zip(people, theirs, strict=True):
        mine = webmodel.price(ours[country], one)
        for k in ("glm", "boosting", "cheaper_than"):
            assert other[k] == pytest.approx(mine[k], rel=1e-12)
        assert other["factors"] == pytest.approx(mine["factors"], rel=1e-12)


def test_what_lies_outside_the_training_range_is_named(model):
    ours, file = model
    one = {c: middle for c, (_, middle, _) in ours["france"]["limits"].items()}
    odd = one | {"VehAge": 500}
    assert run_js(file, "m.outside(model.france, x)", [one, odd]) == [[], ["VehAge"]]


def test_sex_is_not_an_input_and_no_policy_is_in_the_file(model):
    ours, _ = model
    assert "sex" not in ours["belgium"]["inputs"]
    assert set(ours["france"]) == {
        "inputs", "groups", "names", "glm", "trees", "factor", "limits", "percent", "claims a year"
    }  # fmt: skip
