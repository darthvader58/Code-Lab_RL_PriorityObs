# 10. Results and Discussion

The primary seasonal robustness evidence is the generated, per-mission report
[16_seasonal_results.md](16_seasonal_results.md), sourced from
`missions/earthcare/results/seasonal_lomo/`, `missions/trmm/results/seasonal_lomo/` and
`missions/fy3g/results/seasonal_lomo/`.
The historical numerical tables in [13_key_numbers.md](13_key_numbers.md) and
[15_earthcare_results.md](15_earthcare_results.md) describe the **Chronological future-season stress
test**, except their explicitly labeled legacy E2 month-held-out tables. They are retained as
historical evidence, not substituted for the new seasonal results.

## 10.1 Distinguish the two scientific questions

The chronological test asks how well a model trained on June–September and calibrated on October
transfers to November–January (including the existing partial February tail). It deliberately
mixes model quality with transfer into later-season weather. A fixed November–January result is
not sufficient evidence of all-season performance.

LOMO asks whether the model remains reliable across the eight sampled weather months. A model
is fitted on the other seven months and tested on the omitted month. These folds may train on
future months relative to the held-out month: they estimate seasonal robustness, not operational
forecasting performance. Report every month, plus equal-weight mean, standard deviation and range.
Do not interpret a difference from the chronological score as a causal seasonal penalty: training
size, calibration and evaluation populations also differ.

E1's random split places nearby decisions from shared weather snapshots on both sides of the
split, but its comparison with the chronological test also changes seasonal composition. Similar
scores do not prove absence of leakage, and a decline cannot be attributed exclusively to leakage.

## 10.2 Gating value on a battery (E2, E3, E10)

Read monthly capture alongside the base rate and the radar minutes used per orbit. Every gate runs on
the same battery (§5.3), so differences in capture come from *which* minutes it spends, not from
extra radar time. Distinguish ranking quality (AUC/AP), event capture, mass capture and precision.
P8 is an unattainable reference with truth available. It maximizes rainy minutes caught, which is
not necessarily the most rain mass.

**The main case is one scenario.** State the 11-minute result with the 18- and 23-minute ones beside
it. The ordering of the policies matters more than any single capture figure, which scales with the
battery assumed.

Report within-month whole-day bootstrap intervals, including paired comparisons against the
prespecified P6 reference. An interval endpoint averaged across months is a descriptive summary,
not an all-season confidence interval. Avoid choosing a winning policy from a test month and
then presenting it as a prespecified inference.

## 10.3 Geometry, feature tiers and deployment regimes (E4–E6)

Repeat the footprint/swath train-score comparison for each month: changing storm structure can
change positive-rate inflation and event capture. Keep the mission's actual radar label as the
primary task. In E4, mass metrics follow the scored geometry; in primary E2/E3/E6 results, they
follow the mission's existing mass column.

Compare day, night and switched policies across months. Optical-depth tiers are unavailable for
night-only evaluation, and diagnostic G5NR proxies are not real onboard retrievals. E6 splits
one battery run by latitude and land/ocean stratum. Where the gate chose to spend its charge is
deployment evidence; a battery per stratum would hide it. Retain the existing E9 cost
measurements and the limitation that laptop timings are not flight-hardware measurements.

## 10.4 Label difficulty, availability and interpretation (E7, E8, E11)

Compare the 0.1, 1 and 5 mm/hr labels, convective precipitation and training-median labels month by
month. AUC alone can look strong for rare events while precision or capture at a fixed budget
remains poor. Missingness and feature availability are reported separately for training and held-out
rows. Imputation, indicator selection and scaling are fitted exclusively on the training months.

Permutation importance uses P6, selected in advance, in each held-out month. Discuss its monthly
mean and range rather than declaring a single winter feature ranking universal. Single-feature
score directions are fitted on training data, so a reversed association in a new month is retained
as a possible failure instead of being corrected with held-out labels.

## 10.5 EarthCARE, TRMM and FY-3G (E12)

Use `missions/comparison/results/seasonal_lomo/` for the seasonal comparison: match the omitted
weather month and use `|lat| <= 35.2°` for fitting, calibration and testing in every mission.
EarthCARE, TRMM and FY-3G keep their distinct labels, footprint definitions and fitted policies.
Cross-mission transfer additionally reports a common nadir-label setting and shared features.
The target calibration scores come from the other seven months, never the held-out month.

Report the source and target dataset hashes. The missions sample the same G5NR weather, so this
is not independent meteorological replication. Different footprints, local times and passive
features remain relevant even after matching months and latitudes. Historical E12 chronological
results remain separately labeled; do not mix them into seasonal means.

**What FY-3G adds.** FY-3G is a second scanning radar on a second all-hours orbit, so it tests
whether TRMM's results belong to TRMM or to the radar class. In the shared band the two agree:
P6 AUC 0.870 vs. 0.868 and capture 23.8% vs. 26.1% (monthly means), with FY-3G's lower capture
following its higher in-band base rate (47.0% vs. 41.6%, monthly means; 46.9% vs. 41.1% in the chronological test block) on the same battery. Policies move between them
almost freely: with shared cloud features, TRMM → FY-3G and FY-3G → TRMM change capture by less
than 0.7 points in either label setting. The largest monthly-mean loss in any of the six directions
is 4.8 points (FY-3G → EarthCARE, logistic regression, own radar labels), where the source label is
a wide swath and the target a nadir line.

The local-time result does not fully replicate. TRMM's gate does as well inside EarthCARE's windows
as at other hours (P6 mean gap −0.4 points across months, both signs present). FY-3G's gate is
slightly worse inside them: P6 −1.4 points, negative in 6 of 8 months (logistic regression −1.7, 7 of
8; MLP −2.3, 8 of 8), and on the chronological split −2.8 points [−5.1, −0.6]. The effect is small
next to the gap between any gate and random, but it means EarthCARE's two local times are not
guaranteed to be representative for every orbit. The windows hold the same share of rain on both
all-hours missions (17.2% of TRMM's rain amount, 17.4% of FY-3G's, in 16.7% of the hours), so the
difference lies in how predictable rain is at those hours, not in how much falls.

## 10.6 Scope of the conclusions and the RL follow-up

These experiments measure robustness across a limited set of G5NR model-weather months, not a
complete annual cycle, multiple years, real sensor distributions, or future climates. Base rates,
thresholds, radar use and feature importance may vary by month and mission.

A future sequential policy should be evaluated under both protocols on **the same battery**
(`baselines/battery.py`), with the state of charge as an input. Because the battery is enforced, its capture is directly
comparable with the baselines here. Report its monthly worst case as well as its mean. A gap to the oracle is not
a guarantee that RL can close it. The two retained answers remain distinct:

- Future-season transfer: how well does preparation on earlier months transfer into later weather?
- Seasonal robustness: how consistently does a policy work across the sampled weather regimes?
