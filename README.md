# Insurance Pricing Fairness ML

**Not insurance advice and not financial advice.** An independent portfolio project, not an insurer's or an employer's
system. The data are real, public and without names; no row of them is in this repository.

## The goal

**The problem.** A motor insurer has to name a price before it knows what a customer will cost. The usual model, a GLM, is a
table of factors that anyone can check. Machine learning promises a better price. But a price must also collect enough money,
and it must not use what the law forbids.

**The data and the method.** Two open files of real policies, from France and from Belgium. The GLM, LightGBM and a mixture of
both learn how often customers have claims and how much the claims cost. They are compared once, on policies that nobody had
looked at before.

**What I learned.** How much machine learning gains depends on the country. A good order of the customers and a right total are two different
things, and both have to be checked.

Does gradient boosting price motor insurance better than the actuary's model (GLM), and does it still collect the right
total? Does it let a forbidden feature, such as the sex of the driver, into the price through other columns?

**The short answer: better in France, not in Belgium, and its total is about as right as the GLM's in both.**

- **France:** LightGBM predicts the number of claims better than the GLM (deviance
  <!--=ladder/france/boosting/number/against the GLM:gap-->-0.0079 (-0.0091 to -0.0068)<!--/-->) and tells cheap from dear customers better (Gini
  <!--=ladder/france/boosting/gini/value:f3-->0.343<!--/--> against <!--=ladder/france/glm/gini/value:f3-->0.315<!--/-->).
- **Belgium:** it gains a little on the number of claims
  (<!--=ladder/belgium/boosting/number/against the GLM:gap-->-0.0017 (-0.0028 to -0.0006)<!--/-->) and nothing that shows on the premium.
- **In one market, the insurer that keeps the GLM is left with the losses, in France:**
  <!--=market/france/boosting against glm/0%/second/result:euros-->-14,820 (-23,700 to -7,270)<!--/--> euros for every 1,000 years insured in the market. That
  the other one earns money is not shown. In Belgium neither is shown.
- **A small correction on top of the GLM does much of the same,** and the factor table of the actuary stays readable.
- **The back door is narrow here.** The other columns do give the sex away in part (AUC
  <!--=fairness/belgium/other columns give it away, AUC/trees:f2-->0.69<!--/-->), but leaving it out moves the mean GLM price of women by only
  <!--=fairness/belgium/glm/back door/mean effect/female:spct-->+0.1%<!--/--> against a price that is free of it by design. Equal mean
  prices for women and men cost no accuracy that shows.

**Step by step:** [walkthrough.ipynb](walkthrough.ipynb) is a lesson from the raw data to the final exam: it explores the French policies, prepares them and trains the models one after the other. Read it here, or run it with `uv run --group notebook jupyter lab walkthrough.ipynb`.

![Who is left with the losses?](docs/market.svg)

```mermaid
flowchart LR
  D[Policies<br/>France, Belgium] --> S[Split by car<br/>and driver]
  S --> G[GLM: hand-made groups]
  S --> B[LightGBM]
  G --> C[GLM + small correction]
  G & B & C --> K[One factor learned<br/>on tune policies]
  K --> T{Test policies,<br/>once}
  T --> R[Order and total]
  T --> M[Two insurers,<br/>one market]
  T --> F[Forbidden feature:<br/>back door, cost of closing]
```

## Two things to know about the data first

**1. The copy that most tutorials use counts claims that have no amount.** OpenML 41214 holds
<!--=data/france/openml/claims:n-->36,102<!--/--> claims; for <!--=data/france/openml/claims without an amount:n-->9,658<!--/--> of them, in
<!--=data/france/openml/policies with such claims:n-->9,117<!--/--> policies, no amount exists anywhere. The publisher's current version
(September 2024) has <!--=data/france/claims:n-->26,444<!--/--> and none of those. A GLM trained on the old copy expects
<!--=controls/france/openml, claims expected over seen:f2-->1.34<!--/--> times the claims that really came; trained on the current
version, <!--=controls/france/current version, claims expected over seen:f2-->0.97<!--/--> times. This project uses the current one.

**2. The rows are not independent.** <!--=data/france/rows that share car and driver:pct-->93.9%<!--/--> of the
<!--=data/france/policies:n-->677,991<!--/--> French rows share the same signature of car, place and driver with another row; a contract
is cut whenever something changes. The data has no driver id. The key is built from columns that should stay the same from piece to piece (power, brand,
fuel, density, region, and the age of the driver minus that of the car), so two different drivers can share one. A split by row
puts the same signature on both sides. I expected that to flatter the results, and measured
it with the same models, the same number of training rows and the same test policies. It does not: the deviance changes by
<!--=controls/france/split by row, LightGBM, against by driver:gap-->+0.0003 (-0.0002 to +0.0008), not shown<!--/--> for LightGBM and by
<!--=controls/france/split by row, GLM, against by driver:gap-->+0.0002 (-0.0001 to +0.0004), not shown<!--/--> for the GLM. This has a limit: if the key joins
too many drivers, the finding stands; if it misses some, because someone moved or changed the car, the same driver is on both
sides in my split as well, and a gain from that could stay hidden. I still split by this key, and draw whole keys for every interval.

## Results

Scored once, after the [plan](docs/ANALYSIS_PLAN.md) and all settings were committed:
<!--=data/france/test/policies:n-->136,733<!--/--> French test policies (<!--=data/france/test/claims:n-->5,451<!--/--> claims,
€<!--=data/france/test/euros:m-->9.86 million<!--/-->) and <!--=data/belgium/test/policies:n-->32,604<!--/--> Belgian ones
(<!--=data/belgium/test/claims:n-->4,073<!--/--> claims, €<!--=data/belgium/test/euros:m-->5.19 million<!--/-->). A claim counts up to €100,000. Differences
carry a 95% interval over these keys; "not shown" means that it includes zero. Neither file has dates, so the split
is random and nothing here says how a price ages. Order and accuracy of the trees are means of three trainings; total,
market and fairness use one.

### Order and accuracy

France. Lower deviance is better; Gini is how well the price sorts customers by what they cost.

<!-- table ladder, France -->
| Model | Number of claims, deviance | minus GLM | Premium, deviance | minus GLM | Gini | minus GLM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Everyone pays the same | 0.4839 |  | 77.33 |  | 0.000 |  |
| GLM of the actuary | 0.4612 |  | 73.39 |  | 0.315 |  |
| GLM with curves | 0.4599 | -0.0013 (-0.0019 to -0.0006) | 73.12 | -0.27 (-0.60 to +0.09), not shown | 0.323 | +0.008 (-0.010 to +0.025), not shown |
| LightGBM | 0.4533 | -0.0079 (-0.0091 to -0.0068) | 72.45 | -0.94 (-1.51 to -0.38) | 0.343 | +0.029 (+0.004 to +0.054) |
| LightGBM, one-way rules | 0.4564 | -0.0047 (-0.0057 to -0.0039) | 72.62 | -0.77 (-1.35 to -0.19) | 0.341 | +0.027 (+0.002 to +0.051) |
| GLM + small correction | 0.4568 | -0.0043 (-0.0049 to -0.0037) | 72.65 | -0.74 (-0.99 to -0.52) | 0.341 | +0.026 (+0.016 to +0.038) |
<!-- /table -->

Belgium:

<!-- table ladder, Belgium -->
| Model | Number of claims, deviance | minus GLM | Premium, deviance | minus GLM | Gini | minus GLM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Everyone pays the same | 0.6239 |  | 79.36 |  | 0.000 |  |
| GLM of the actuary | 0.6013 |  | 75.89 |  | 0.288 |  |
| GLM with curves | 0.6000 | -0.0013 (-0.0023 to -0.0003) | 75.82 | -0.07 (-0.38 to +0.27), not shown | 0.293 | +0.004 (-0.009 to +0.017), not shown |
| LightGBM | 0.5996 | -0.0017 (-0.0028 to -0.0006) | 76.07 | +0.18 (-0.17 to +0.55), not shown | 0.284 | -0.004 (-0.019 to +0.009), not shown |
| LightGBM, one-way rules | 0.5996 | -0.0017 (-0.0027 to -0.0006) | 76.05 | +0.15 (-0.14 to +0.48), not shown | 0.283 | -0.005 (-0.018 to +0.007), not shown |
| GLM + small correction | 0.5997 | -0.0016 (-0.0025 to -0.0009) | 76.06 | +0.17 (-0.05 to +0.43), not shown | 0.282 | -0.006 (-0.015 to +0.001), not shown |
<!-- /table -->

The whole gain comes from the number of claims. For the **size** of a claim hardly anything beats one mean for everybody:

<!-- table size -->
| Size of a claim, deviance | France | minus GLM | Belgium | minus GLM |
| --- | ---: | ---: | ---: | ---: |
| Everyone pays the same | 1.312 |  | 2.059 |  |
| GLM of the actuary | 1.314 |  | 2.032 |  |
| GLM with curves | 1.316 | +0.001 (-0.007 to +0.010), not shown | 2.031 | -0.000 (-0.019 to +0.018), not shown |
| LightGBM | 1.308 | -0.007 (-0.015 to +0.002), not shown | 2.027 | -0.005 (-0.025 to +0.017), not shown |
| LightGBM, one-way rules | 1.304 | -0.011 (-0.020 to -0.001) | 2.021 | -0.010 (-0.030 to +0.009), not shown |
| GLM + small correction | 1.314 | -0.000 (-0.002 to +0.001), not shown | 2.034 | +0.002 (-0.006 to +0.011), not shown |
<!-- /table -->

### Does the total come out right?

Boosting is known to miss the total (Denuit, Charpentier and Trufin 2021). Here it did so no more than the GLM. Premiums against claims in
France, before and after a correction learned on the tune policies; each tenth holds a tenth of the insured years, from the
cheapest customers to the dearest:

<!-- table balance, France -->
| Model and correction | Premiums against claims | Mean error of ten bands | Cheapest tenth | Dearest tenth | Gini | Claims expected / seen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Everyone pays the same, as it came | -0.0% (-8.4% to +9.0%), not shown | 14.1% | 0.87 | 1.05 | 0.002 | 0.972 |
| Everyone pays the same, factor | +2.3% (-6.2% to +11.6%), not shown | 14.1% | 0.89 | 1.07 | 0.002 |  |
| GLM of the actuary, as it came | -0.8% (-9.0% to +8.2%), not shown | 6.7% | 1.10 | 0.96 | 0.315 | 0.973 |
| GLM of the actuary, factor | +2.4% (-6.1% to +11.7%), not shown | 6.2% | 1.14 | 0.99 | 0.315 |  |
| GLM of the actuary, isotonic | +2.7% (-5.8% to +12.1%), not shown | 9.5% | 0.89 | 1.17 | 0.314 |  |
| GLM with curves, as it came | -0.7% (-9.0% to +8.4%), not shown | 8.6% | 1.54 | 0.98 | 0.323 | 0.972 |
| GLM with curves, factor | +2.4% (-6.2% to +11.7%), not shown | 9.3% | 1.59 | 1.01 | 0.323 |  |
| GLM with curves, isotonic | +2.7% (-5.8% to +12.0%), not shown | 11.3% | 1.00 | 1.17 | 0.320 |  |
| LightGBM, as it came | -2.0% (-10.1% to +7.0%), not shown | 9.6% | 1.03 | 0.96 | 0.341 | 0.974 |
| LightGBM, factor | +2.5% (-6.0% to +11.9%), not shown | 8.4% | 1.08 | 1.00 | 0.341 |  |
| LightGBM, isotonic | +2.6% (-5.9% to +12.0%), not shown | 11.8% | 0.76 | 1.07 | 0.336 |  |
| LightGBM, one-way rules, as it came | -1.6% (-9.8% to +7.4%), not shown | 10.2% | 0.83 | 1.00 | 0.339 | 0.974 |
| LightGBM, one-way rules, factor | +2.4% (-6.1% to +11.9%), not shown | 11.8% | 0.86 | 1.05 | 0.339 |  |
| LightGBM, one-way rules, isotonic | +2.6% (-5.9% to +12.1%), not shown | 11.3% | 0.72 | 1.10 | 0.336 |  |
| GLM + small correction, as it came | -1.1% (-9.2% to +8.0%), not shown | 12.2% | 1.41 | 0.97 | 0.344 | 0.974 |
| GLM + small correction, factor | +2.5% (-6.0% to +11.8%), not shown | 12.3% | 1.46 | 1.00 | 0.344 |  |
| GLM + small correction, isotonic | +2.6% (-5.9% to +11.9%), not shown | 13.0% | 1.34 | 1.12 | 0.336 |  |
<!-- /table -->

- LightGBM expects <!--=balance/france/boosting/claims expected over claims seen:f3-->0.974<!--/--> of the claims that came, the GLM
  <!--=balance/france/glm/claims expected over claims seen:f3-->0.973<!--/-->. What is missing is missing in both.
- **The corrections did not help.** One factor leaves the total as uncertain as before; the isotonic line made both the order
  and the bands worse in all five models.
- In euros, a miss of a few percent cannot be told from chance: the interval is about nine points wide on each side. And
  claims above €100,000 are <!--=balance/france/money above 100,000 a claim:pct-->29.0%<!--/--> of all money in the test. They are spread
  over everybody by one factor, and no model here predicts them.

### Two insurers, one market

Both ask exactly what they expect to pay, and every customer takes the cheaper offer. Results in euros for every 1,000 insured
years of the whole market:

<!-- table market -->
| Market | Customers of the first | Claims / premiums, first | Its result, € | Claims / premiums, second | Its result, € |
| --- | ---: | ---: | ---: | ---: | ---: |
| France, LightGBM against GLM | 57.1% | 0.96 | +2,340 (-6,500 to +10,600), not shown | 1.25 | -14,820 (-23,700 to -7,270) |
| France, GLM + correction against GLM | 56.6% | 0.80 | +13,820 (+6,670 to +19,880) | 1.28 | -18,070 (-29,230 to -8,600) |
| France, GLM with curves against GLM | 49.7% | 0.93 | +4,650 (-3,170 to +11,580), not shown | 1.15 | -10,040 (-20,570 to -840) |
| France, GLM against GLM, other customers | 54.4% | 1.04 | -2,650 (-10,820 to +4,760), not shown | 1.11 | -6,620 (-16,020 to +2,080), not shown |
| Belgium, LightGBM against GLM | 45.9% | 1.11 | -9,310 (-22,350 to +1,340), not shown | 0.96 | +3,840 (-7,520 to +14,080), not shown |
| Belgium, GLM + correction against GLM | 52.2% | 1.09 | -7,820 (-20,430 to +3,620), not shown | 0.91 | +8,140 (-2,510 to +17,170), not shown |
| Belgium, GLM with curves against GLM | 45.8% | 0.99 | +1,160 (-9,970 to +11,070), not shown | 1.05 | -4,670 (-17,510 to +7,850), not shown |
| Belgium, GLM against GLM, other customers | 52.0% | 1.13 | -10,590 (-23,200 to -10) | 1.10 | -8,360 (-19,730 to +1,890), not shown |
<!-- /table -->

Two insurers with the *same* kind of model, trained on different customers, also tend to lose: whoever is wrong on the
low side gets the customer. So compare the others with the line "GLM against GLM", not with zero; whether they differ from *that*
line was not tested. If customers move only for a price that is 5% or 10% lower, the French picture stays: at 10% the result of the
GLM insurer is <!--=market/france/boosting against glm/10%/second/result:euros-->-13,770 (-22,160 to -6,670)<!--/-->.

![Double lift chart](docs/double-lift.svg)

In the two groups at each end, where the prices differ most, the GLM's price lies outside the interval of the claims and
LightGBM's lies inside, once only just. In the middle the two prices are too close to tell.

### The forbidden feature

Belgium has the sex of the driver; insurers in the European Union may not use it in prices since December 2012
(Court of Justice, C-236/09). Four prices from each model:
one that sees it, one that does not, the *discrimination-free* price of Lindholm, Richman, Tsanakas and Wüthrich (2022: a
model that knows the feature, averaged over it), and one scaled until both groups pay the same on average.

<!-- table fairness, Belgium -->
| Price | Mean, women, € | Mean, men, € | Claims / premiums, women | Claims / premiums, men | Deviance, minus not seeing it | Gini, minus not seeing it |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM of the actuary, sees the feature | 201 | 180 | 0.93 (0.79 to 1.08) | 0.98 (0.87 to 1.09) | +0.003 (-0.027 to +0.034), not shown | +0.0003 (-0.0011 to +0.0016), not shown |
| GLM of the actuary, does not see it | 197 | 182 | 0.95 (0.81 to 1.10) | 0.97 (0.87 to 1.08) |  |  |
| GLM of the actuary, discrimination-free | 196 | 182 | 0.95 (0.81 to 1.11) | 0.97 (0.87 to 1.08) | +0.002 (-0.007 to +0.010), not shown | +0.0001 (-0.0003 to +0.0004), not shown |
| GLM of the actuary, same mean price for both | 185 | 186 | 1.01 (0.86 to 1.17) | 0.95 (0.85 to 1.05) | +0.021 (-0.061 to +0.096), not shown | -0.0016 (-0.0053 to +0.0022), not shown |
| LightGBM, sees the feature | 197 | 182 | 0.95 (0.81 to 1.10) | 0.96 (0.86 to 1.07) | +0.095 (-0.045 to +0.249), not shown | -0.0042 (-0.0114 to +0.0031), not shown |
| LightGBM, does not see it | 196 | 182 | 0.95 (0.81 to 1.11) | 0.96 (0.86 to 1.07) |  |  |
| LightGBM, discrimination-free | 197 | 182 | 0.95 (0.80 to 1.10) | 0.96 (0.86 to 1.07) | +0.149 (+0.009 to +0.310) | -0.0059 (-0.0132 to +0.0011), not shown |
| LightGBM, same mean price for both | 185 | 186 | 1.01 (0.85 to 1.17) | 0.94 (0.84 to 1.05) | +0.023 (-0.051 to +0.093), not shown | -0.0020 (-0.0059 to +0.0020), not shown |
<!-- /table -->

France has no sex in its file. There I treat "65 or older" as if it were forbidden and take the driver's age out:

<!-- table fairness, France -->
| Price | Mean, under 65, € | Mean, 65 and older, € | Claims / premiums, under 65 | Claims / premiums, 65 and older | Deviance, minus not seeing it | Gini, minus not seeing it |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM of the actuary, sees the feature | 142 | 124 | 0.97 (0.88 to 1.07) | 1.02 (0.75 to 1.35) | -0.076 (-0.250 to +0.059), not shown | +0.0040 (-0.0042 to +0.0143), not shown |
| GLM of the actuary, does not see it | 145 | 106 | 0.95 (0.87 to 1.05) | 1.20 (0.89 to 1.59) |  |  |
| GLM of the actuary, discrimination-free | 145 | 104 | 0.95 (0.87 to 1.05) | 1.22 (0.90 to 1.61) | -0.017 (-0.043 to +0.015), not shown | +0.0007 (-0.0002 to +0.0016), not shown |
| GLM of the actuary, same mean price for both | 140 | 139 | 0.99 (0.90 to 1.09) | 0.91 (0.67 to 1.21) | -0.042 (-0.340 to +0.179), not shown | +0.0024 (-0.0112 to +0.0202), not shown |
| LightGBM, sees the feature | 142 | 125 | 0.97 (0.89 to 1.07) | 1.02 (0.75 to 1.35) | -0.023 (-0.215 to +0.131), not shown | -0.0013 (-0.0077 to +0.0051), not shown |
| LightGBM, does not see it | 144 | 111 | 0.96 (0.87 to 1.06) | 1.14 (0.84 to 1.51) |  |  |
| LightGBM, discrimination-free | 144 | 111 | 0.96 (0.87 to 1.05) | 1.14 (0.84 to 1.51) | +0.021 (-0.132 to +0.152), not shown | -0.0036 (-0.0091 to +0.0022), not shown |
| LightGBM, same mean price for both | 140 | 141 | 0.99 (0.90 to 1.09) | 0.90 (0.67 to 1.20) | -0.029 (-0.303 to +0.173), not shown | +0.0000 (-0.0104 to +0.0138), not shown |
<!-- /table -->

What comes in through the back door is the difference between not seeing the feature and the discrimination-free price:

<!-- table back door -->
| Price without the feature against the discrimination-free one | Mean, women / 65+ | Mean, men / under 65 | Policies moved by over 1% | by over 5% |
| --- | ---: | ---: | ---: | ---: |
| Belgium, sex, GLM of the actuary | +0.12% | -0.12% | 0.3% | 0.0% |
| Belgium, sex, LightGBM | -0.47% | +0.08% | 88.6% | 46.3% |
| France, 65 and older, GLM of the actuary | +1.47% | +0.41% | 59.6% | 0.0% |
| France, 65 and older, LightGBM | -0.65% | -0.87% | 85.9% | 37.1% |
<!-- /table -->

- **Without sex, women in Belgium still pay more on average than men.** They also cost more:
  €<!--=fairness/belgium/claims a year, euros/female:f0-->187<!--/--> a year against
  €<!--=fairness/belgium/claims a year, euros/male:f0-->176<!--/-->. Most of that gap sits in other columns, and taking sex out closes
  little of it.
- **Closing the gap in the mean costs little:** deviance
  <!--=fairness/belgium/glm/same mean for both/deviance, against without:gap-->+0.0214 (-0.0609 to +0.0964), not shown<!--/--> for the GLM.
- **Seeing the feature makes the gap wider in Belgium** (GLM: men against women
  <!--=fairness/belgium/glm/with the feature/gap:spct-->-10.3%<!--/--> with it,
  <!--=fairness/belgium/glm/without the feature/gap:spct-->-7.6%<!--/--> without). In France it is the other way round: a price that does
  not see the age asks older drivers for less, and the estimate says too little
  (claims over premiums <!--=fairness/france/glm/without the feature/claims over premiums/yes:span-->1.20 (0.89 to 1.59)<!--/-->, an interval that includes 1).
- **Single LightGBM prices jump, and most of that is chance.** Leaving sex out moves
  <!--=fairness/belgium/boosting/back door/policies moved by over/5%:pct-->46.3%<!--/--> of the policies by more than 5%. Training the same
  trees twice with another seed, nothing else changed, already moves
  <!--=fairness/belgium/boosting trained twice, policies moved by over/5%:pct-->35.3%<!--/-->.

**What these measures do not prove.** That other columns can guess the sex (AUC
<!--=fairness/belgium/other columns give it away, AUC/trees:f2-->0.69<!--/-->) does not say that a price uses them *because* of it, and it
is no statement about cause. The discrimination-free price removes the direct and the proxy effect of one named feature; it does not
say that the remaining gap is just. Equal mean prices say nothing about two single drivers who are alike. Claims over
premiums can look fair for a group while parts of it are not. And the result about sex is about Belgium in 1997: it says nothing about
France, whose file has no such column.

### Where a price comes from

The GLM is a table that anyone can check with a calculator: base price times one factor for each column.

<!-- table factors -->
| Column | Factor of each group, cheapest group = 1 |
| --- | --- |
| DrivAge | under 21: 2.24 · from 21: 1.30 · from 26: 1.00 · from 31: 1.23 · from 41: 1.70 · from 51: 1.68 · from 61: 1.58 · from 71: 1.95 |
| BonusMalus | under 51: 1.00 · from 51: 1.48 · from 57: 2.51 · from 64: 2.04 · from 72: 2.67 · from 85: 3.00 · from 100: 5.20 · from 101: 8.34 · from 126: 9.49 |
| VehAge | under 1: 1.44 · from 1: 1.51 · from 2: 1.53 · from 5: 1.42 · from 11: 1.25 · from 16: 1.00 |
| VehPower | under 5: 1.00 · from 5: 1.01 · from 6: 1.13 · from 7: 1.11 · from 8: 1.09 · from 9: 1.36 · from 11: 1.40 |
| Density | under 50: 1.00 · from 50: 1.00 · from 100: 1.09 · from 300: 1.19 · from 1000: 1.30 · from 3000: 1.36 · from 10000: 1.31 |
| VehBrand | B12: 1.00 · B11: 1.58 |
| VehGas | Diesel: 1.11 · Regular: 1.00 |
| Region | Midi-Pyrenees: 1.00 · Limousin: 1.86 |
<!-- /table -->

LightGBM has no such table. Its reasons are worked out for each policy (SHAP values, turned into factors). Two invented
drivers, factors against the average policy:

<!-- table reasons -->
| Column | A young driver in a city | GLM | LightGBM | An experienced driver in the country | GLM | LightGBM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DrivAge | 22 | × 0.87 | × 0.98 | 55 | × 1.12 | × 1.13 |
| BonusMalus | 95 | × 2.16 | × 2.51 | 50 | × 0.72 | × 0.64 |
| VehAge | 8 | × 1.03 | × 1.09 | 8 | × 1.03 | × 1.04 |
| VehPower | 6 | × 1.02 | × 1.00 | 6 | × 1.02 | × 1.02 |
| Density | 5000 | × 1.18 | × 1.20 | 60 | × 0.87 | × 0.90 |
| VehBrand | B1 | × 1.07 | × 1.08 | B1 | × 1.07 | × 1.04 |
| VehGas | Regular | × 0.95 | × 0.95 | Diesel | × 1.05 | × 1.04 |
| Region | Ile-de-France | × 0.92 | × 0.94 | Centre | × 0.97 | × 0.94 |
| **Price, € a year** |  | **266** | **401** |  | **98** | **89** |
<!-- /table -->

Both name the claims history (`BonusMalus`) first. These factors describe the model. They do not say that a change would make a
driver safer.

### A region it has never seen

There are no dates, so the region takes the place of time: each French region is priced by a model that never saw it, and by
one that did. Claims expected over claims seen, the eight largest:

<!-- table regions -->
| Region | Claims | GLM, knew it | GLM, never saw it | LightGBM, knew it | LightGBM, never saw it | Differs most in | PSI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Centre | 1,332 | 1.01 | 1.07 | 1.00 | 1.04 | Density | 1.39 |
| Rhone-Alpes | 871 | 0.84 | 0.82 | 0.85 | 0.82 | Density | 0.22 |
| Provence-Alpes-Cotes-D'Azur | 598 | 0.91 | 0.90 | 0.93 | 0.92 | Density | 0.47 |
| Ile-de-France | 556 | 1.00 | 0.98 | 0.98 | 1.02 | Density | 1.62 |
| Bretagne | 372 | 1.08 | 1.08 | 1.07 | 1.07 | Density | 1.15 |
| Pays-de-la-Loire | 353 | 0.92 | 0.92 | 0.94 | 0.94 | Density | 0.83 |
| Aquitaine | 239 | 0.89 | 0.89 | 0.92 | 0.92 | Density | 0.08 |
| Languedoc-Roussillon | 201 | 1.13 | 1.14 | 1.17 | 1.16 | Density | 1.03 |
<!-- /table -->

The regions differ a lot (PSI over 0.25 counts as large), mostly in how densely people live, and still a new one costs little.
Not knowing the region costs LightGBM more than the GLM: deviance
<!--=regions/france/boosting, cost of a new region:gap-->+0.0019 (+0.0014 to +0.0023)<!--/--> against
<!--=regions/france/glm, cost of a new region:gap-->+0.0008 (+0.0006 to +0.0011)<!--/-->. In a region they do not know, LightGBM misses the total by
<!--=regions/france/boosting, mean error of the total:pct-->8.4%<!--/--> on average and the GLM by
<!--=regions/france/glm, mean error of the total:pct-->9.5%<!--/-->.

### Controls

| Control | Expected | Found |
| --- | --- | --- |
| Claims shuffled in training | no better than one price for all | <!--=controls/france/claims shuffled, against flat:gap-->+0.0003 (-0.0002 to +0.0007), not shown<!--/--> |
| Insured time ignored | the total breaks | <!--=controls/france/exposure ignored, claims expected over seen:f2-->0.52<!--/--> of the claims expected |
| Amount of the claims as an input | looks far too good, and the training stops | <!--=controls/france/amount as an input, against LightGBM:gap-->-0.4235 (-0.4321 to -0.4147)<!--/-->; `check_known` stops it, `tests/test_models.py` |
| The forbidden feature as an input | the gap widens | in Belgium yes, in France no (above) |
| Split by row, not by driver | looks better than it is | **no:** <!--=controls/france/split by row, LightGBM, against by driver:gap-->+0.0003 (-0.0002 to +0.0008), not shown<!--/--> |
| The old copy of the data | the insurer asks too much | <!--=controls/france/openml, claims expected over seen:f2-->1.34<!--/--> times the claims |

### What it costs

France, two threads of a laptop, no money spent:

<!-- table costs -->
| Model | Training, s | 1,000 prices, ms |
| --- | ---: | ---: |
| Everyone pays the same | 0.0 | 0.0 |
| GLM of the actuary | 1.4 | 3.0 |
| GLM with curves | 1.5 | 2.1 |
| LightGBM | 7.9 | 18.8 |
| LightGBM, one-way rules | 7.8 | 18.7 |
| GLM + small correction | 3.7 | 9.2 |
<!-- /table -->

## Try it

```bash
uv sync && uv run pricing train        # gets the data (no account) and trains both tariffs
uv run pricing check                   # did the customers change? do the premiums cover the claims?
uv run pricing serve                   # http://127.0.0.1:8000/docs
```

`pricing price policies.csv` prices a file. The service gives both prices with their reasons, refuses impossible values,
warns about values outside the training data, and has no field for the sex of the driver. What is shipped is LightGBM with one-way
rules: a worse claims history or a denser town never lowers a price. [web/](web) holds a small relative that runs in a browser without
a server (France: Gini <!--=shipped/france/browser/boosting/gini:f3-->0.326<!--/--> against
<!--=shipped/france/full/result/boosting/gini:f3-->0.339<!--/--> for the full model); a test holds JavaScript and Python to the same
numbers. Use and limits: [model card](docs/MODEL_CARD.md).

The experiments: `evals/tune.py`, `evals/run.py`, `evals/measure.py`, `evals/ship.py`, `evals/readme.py`. CI turns red when a
number on this page is not the measured one, and when the shipped tariff falls under a Gini of 0.32 or misses the total by over 10%.

## Decisions, and what did not work

- **Judge by a market, not only by a deviance.** A difference of 0.008 in deviance is hard to weigh; euros lost to a rival
  are not.
- **The GLM got a fair chance:** tuned like the others, and once with curves in place of groups. Curves help a little with
  the number of claims.
- **Correct the GLM instead of replacing it.** In France the result of the insurer with the corrected
  GLM is <!--=market/france/glm + correction against glm/0%/first/result:euros-->+13,820 (+6,670 to +19,880)<!--/--> euros for 1,000 years, the only gain in the table that is shown. In
  Belgium it shows nothing.
- **Recalibration was not worth it.** I expected the isotonic line to help the bands. It made them worse.
- **No TabPFN.** Deprez, Verbeke and Verdonck (2026) tested it on both files: it did not beat the GLM on the number of claims, and
  the weights of the newer versions are not free for commercial use.

## Changes to the plan

The plan is as it was committed. Added after the test: the same trees trained twice, as a measure of chance
(from prices that already existed), and the results of the shipped tariff by group (model card). A repair of the code between the test and the shipped version
gives the model for the size of a claim the same codes for names as the model for the number.

## Limits

- Two old files: France from about 2011 to 2013, Belgium from 1997. No prices of today can be read from them.
- No dates. Nothing here says how fast such a price goes stale.
- The market is a drawing board: two insurers, no costs, no profit, no loyalty, customers who see only the price.
- One draw of train and test. The intervals cover the choice of test policies, not another draw or another country.
- A real tariff also needs reserves, reinsurance, costs and the approval of an actuary. None of it is here.
- The results of groups rest on few large claims; most intervals are wide.

## Data and licences

Both files come from [CASdatasets](https://github.com/dutangc/CASdatasets) by Christophe Dutang and Arthur Charpentier
(`freMTPL2freq`, `freMTPL2sev`, `beMTPL97`), pinned to one commit and checked by SHA-256. Two licences are named, both read
on 26 December 2026:

- the package of the publisher: [GPL (>= 2)](https://github.com/dutangc/CASdatasets/blob/master/DESCRIPTION);
- the copy on OpenML ([41214](https://www.openml.org/d/41214), [41215](https://www.openml.org/d/41215)): CC0.

I follow the stricter one: no policy, no table at the level of a policy and no price of a real policy is in this repository
or in what its runs leave behind. `web/model.json` holds only factors, small trees, limits and percentiles.

Papers: Lindholm, Richman, Tsanakas and Wüthrich, *Discrimination-Free Insurance Pricing*, ASTIN Bulletin 2022; Denuit,
Charpentier and Trufin 2021, [arXiv 2103.03635](https://arxiv.org/abs/2103.03635) (abstract read); Deprez, Verbeke and
Verdonck 2026, [arXiv 2605.22892](https://arxiv.org/abs/2605.22892). Israni, Daly, Condon and Wolsztynski (British Actuarial Journal 2026;
abstract and introduction read) compare more models on pricing and discrimination and find the GLM weaker for most measures.
[LightGBM](https://github.com/microsoft/LightGBM) is MIT, and so is the code of this repository.
