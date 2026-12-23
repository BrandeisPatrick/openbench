# What if the training domains respond by different amounts?

This is a retrospective diagnostic. The preceding [breadth test](breadth.md) gave two of seven exact labels on Yu Li's table. Code training led to a larger gain on puzzles than on coding. In Hua et al., a test of raw directions misclassified all 21 broad profiles as math, while both sign rules recognized them. These observations led to the following checks. They cannot turn those results into prospective successes.

## Access to specialist profiles

Estimate each coordinate's scale from the measured gain of the corresponding specialist on its own domain over the same starting checkpoint. For Wu use full-parameter teachers for their low-rank counterparts and reverse, and full-parameter teachers for combinations. For X. Li use the same-size RL teachers on the single- and multi-teacher students and merges. For Sun use the three RL specialists on the students and parameter average. Ma and Hua give the diagonal as their routed RL row. For Wang use single-domain RL over the SFT checkpoint. Never score a specialist used to set its own scale. These tests differ in access from the tests using only an initial model.

Divide each domain gain by its scale and repeat the direction test. A nonpositive scale invalidates that calibrated test. For identifying the full set, also call a domain present when its gain exceeds half the corresponding scale. Count ties as unresolved. This is the midpoint from the earlier [calibration study](../identify/). Repeat X. Li at both caps, using the existing resamples. Test the actual cost of requiring a matched scale by replacing it with the mean of the other two sizes. For Sun, also try the three-size mean of X. Li. For a cap change alone, measure the same 39 fixed models using X. Li's corresponding 16K scale. Any inferred new training is spurious.

## A complete three-domain grid

Yu Li et al. give the seven nonempty subsets of three training domains plus the initial model. Fit only on that initial row and the three single-domain rows. Test exact predictions for the four remaining mixtures. Repeat the midpoint, direction and two dictionary rules when each of seven benchmarks is removed from both fit and test. For each domain report the interval of multipliers that would separate the observed mixtures in hindsight. Include the uncalibrated and privileged baselines, especially the number attainable by always naming all domains. In a separate check test the additional single-domain rows excluding the calibration runs. Quantify how the 0.01 point discrepancy between Tables 4 and 12 affects decisions.

The related question for a sequence of releases is what changed. Compare all nine edges from a nonempty training set to one with exactly one additional domain. Predict that domain by the largest positive gain between endpoints, by the largest such gain divided by the single-domain scale, by its similarity to the single-domain gain direction and by changes in the midpoint labels. Show the numbers including the six edges starting with a single domain. These cases share calibration rows. The three from a pair to the triple have no endpoint in calibration. Supply no source-set labels or exclusive class constraint across trials. These are comparisons of different training mixtures, not sequentially continued updates. Training hyperparameters also differ when mathematics is included.

## Limits

Check point differences against the published rounding precision. An arithmetic check against rounded scores cannot quantify new training or evaluation uncertainty. Retain the mixed-domain and single-domain denominators separately. No inference regarding a proprietary model is intended.
