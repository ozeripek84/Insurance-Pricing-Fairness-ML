# Model card

**Not insurance advice, not financial advice, and not an offer.** No insurer and no actuary has tested or approved this.

**Model.** Two prices side by side, trained by `uv run pricing train` on the train policies of France or Belgium: a GLM with
hand-made groups, and LightGBM with one-way rules (a worse claims history or, in France, a denser town never lowers the price). Each is a
number of claims a year times the size of a claim, times one factor learned on the tune policies. The price is what the claims are
expected to cost, each up to €100,000: no costs, no profit. A small relative runs in a browser (`web/`).

**For.** Learning, and comparing a new kind of model with an old one. **Not for** a real offer, a real tariff or any decision
about a real person.

**Data.** freMTPL2 (France, about 2011 to 2013) and beMTPL97 (Belgium, 1997).

| Test policies | GLM | LightGBM, full | LightGBM, browser |
| --- | ---: | ---: | ---: |
| France, Gini | <!--=shipped/france/full/result/glm/gini:f3-->0.315<!--/--> | <!--=shipped/france/full/result/boosting/gini:f3-->0.339<!--/--> | <!--=shipped/france/browser/boosting/gini:f3-->0.326<!--/--> |
| France, premiums over claims | <!--=shipped/france/full/result/glm/premiums over claims:f3-->1.024<!--/--> | <!--=shipped/france/full/result/boosting/premiums over claims:f3-->1.024<!--/--> | <!--=shipped/france/browser/boosting/premiums over claims:f3-->1.025<!--/--> |
| Belgium, Gini | <!--=shipped/belgium/full/result/glm/gini:f3-->0.288<!--/--> | <!--=shipped/belgium/full/result/boosting/gini:f3-->0.283<!--/--> | <!--=shipped/belgium/browser/boosting/gini:f3-->0.281<!--/--> |
| Belgium, premiums over claims | <!--=shipped/belgium/full/result/glm/premiums over claims:f3-->1.038<!--/--> | <!--=shipped/belgium/full/result/boosting/premiums over claims:f3-->1.042<!--/--> | <!--=shipped/belgium/browser/boosting/premiums over claims:f3-->1.039<!--/--> |

**Groups.** Claims over premiums of LightGBM as shipped, with 95% interval; 1 is exactly covered, over 1 the group pays too
little:

<!-- table groups -->
| Group | Insured years | Claims | Mean premium, € | Claims / premiums |
| --- | ---: | ---: | ---: | ---: |
| France, under 26 | 3,266 | 527 | 316 | 1.14 (0.83 to 1.56) |
| France, 26 to 40 | 23,003 | 1,680 | 138 | 0.89 (0.77 to 1.03) |
| France, 41 to 64 | 36,476 | 2,649 | 131 | 0.98 (0.87 to 1.10) |
| France, 65 and older | 9,369 | 595 | 120 | 1.06 (0.78 to 1.40) |
| Belgium, under 26 | 1,427 | 391 | 360 | 1.02 (0.80 to 1.25) |
| Belgium, 26 to 40 | 9,274 | 1,508 | 221 | 0.91 (0.77 to 1.06) |
| Belgium, 41 to 64 | 13,673 | 1,686 | 162 | 0.93 (0.82 to 1.05) |
| Belgium, 65 and older | 4,658 | 488 | 135 | 1.18 (0.89 to 1.57) |
| Belgium, women | 7,560 | 1,122 | 197 | 0.95 (0.80 to 1.10) |
| Belgium, men | 21,471 | 2,951 | 182 | 0.96 (0.86 to 1.07) |
<!-- /table -->

The sex of the driver is not an input and the service has no field for it. The French file does not have it, so nothing can be
said about women and men there. Neither file has origin, income or health.

**Known weaknesses.**

- In Belgium LightGBM is not better than the GLM. There the plain table is the better choice.
- Two trainings of the same trees give one customer visibly different prices (README). The GLM does not have this problem.
- Few claims over €100,000 carry much of the money. No model here predicts who has one.
- In a region that was not in the training, the totals are further off.
- Age is an input. Where the law forbids it, the model has to be trained without it, and older drivers may then pay too little.

**Watching it.** `uv run pricing check policies.csv` compares new policies with those of the training: which columns moved (PSI over
0.25) and, once the claims are known, whether the premiums cover them, in total and from the cheapest to the dearest tenth.
