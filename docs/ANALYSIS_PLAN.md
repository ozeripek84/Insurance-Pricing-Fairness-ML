# Analysis plan

Written and committed before any model saw a test policy. Known until then: the columns, the number of policies, claims and
euros in both files, how often a car and its driver come back, and what three papers found on the same data (Denuit,
Charpentier and Trufin 2021; Israni et al. 2026; Deprez, Verbeke and Verdonck 2026). Changes after this commit are listed in
the README, not here.

## Question

Does gradient boosting price motor insurance better than the model of an actuary (GLM)? Does it collect the right total?
Does it let a forbidden feature, the sex of the driver, into the price through other columns, and what does it cost to close
that door?

## Data

- **France**: freMTPL2, 677,991 policies of about 2011 to 2013, third-party liability, claims in a second file. The current
  version of the publisher (CASdatasets, September 2024) is used. The copy that most tutorials use (OpenML 41214) counts
  9,658 claims for which there is no amount anywhere; the current version has none of them.
- **Belgium**: beMTPL97, 163,212 policies of 1997. It has the sex of the policyholder, France does not.

Cleaning, fixed now: exposure over one year counts as one year; more than four claims on a policy count as four (seven rows of
one car hold 66 claims); a single claim counts up to 100,000 euros, and what lies above is spread over all policies by one
factor. In France that part is 18% of all money, from 41 claims.

## Split

No file has a date, so nothing can be split in time. In France a contract is cut into pieces when something changes: 94% of
the rows share car, place and driver with another row. All pieces of the same car and driver (same power, brand, fuel, place,
and the same difference between the age of the driver and that of the car) go to the same part, decided by a hash: six in ten
*train*, two *tune*, two *test*. The test policies are scored once. A split by row is shown only to see how much better it
looks.

## Models

Each gives a number of claims a year (Poisson) and the size of a claim (gamma); the premium is their product.

1. **Flat**: everyone pays the same.
2. **GLM**: groups made by hand, the way of the actuary.
3. **GLM with curves**: the same model with splines instead of groups.
4. **LightGBM**, tuned; and the same with the rule that a worse claims history, or a denser town, never lowers the price.
5. **GLM plus correction**: a small LightGBM that starts from the GLM.

TabPFN is left out: the third paper tested it on both files, and it did not beat the GLM on the number of claims.

## Measures

1. **Poisson deviance** of the number of claims, the main number: LightGBM minus GLM, France. Gamma deviance of the size of
   claims, Tweedie deviance (power 1.5) and Gini of the premium.
2. **Balance**: premiums over claims, in total and in ten groups by premium. Then the same after a correction learned on the
   tune policies: one factor, and an isotonic line.
3. **Two insurers in one market**: each customer takes the cheaper offer, or does so only when it is 5% or 10% cheaper. Both
   ask what they expect to pay, no more. Who collects the losses, in euros? A market of two GLMs, trained on two halves,
   shows what competition alone does. Double lift chart.
4. **Fairness**, Belgium, sex; and in France, whether the driver is 65 or older, as if age were forbidden:
   - the price without the feature against the *discrimination-free* price of Lindholm, Richman, Tsanakas and Wüthrich (2022):
     a model that knows the feature, averaged over it. The gap is what comes in through the back door;
   - how well the other columns give the feature away (AUC);
   - what it costs in deviance and Gini to use the discrimination-free price, and to make the mean price of both groups equal;
   - claims over premiums in each group.
5. **Another region** instead of another year: each French region is priced by a model that never saw it, against one that
   did. Shift of the columns (PSI).

## Tests

Paired bootstrap over cars and drivers, 1,000 times. A difference whose 95% interval includes zero is written as "not
shown".

## Controls

- Claims shuffled in training: no better than flat.
- Exposure ignored: the balance breaks.
- The amount of the claims as an input of the number of claims: the deviance collapses, and a check stops the training.
- The forbidden feature as a direct input: the fairness measures get worse.
- Split by row instead of by car and driver: how much better does it look?
- The OpenML copy: how much too much does it make the insurer collect?
