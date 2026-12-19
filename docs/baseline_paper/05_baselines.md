# 5. Gating Policies and Evaluation

**Evaluation scope.** Seasonal leave-one-month-out is the primary seasonal robustness evaluation
for EarthCARE and TRMM, separately. See [07_experiments.md](07_experiments.md) for the common fold
protocol and [16_seasonal_results.md](16_seasonal_results.md) for generated monthly results.
The legacy figures and numbers below describe the **Chronological future-season stress test**
(June–September training, October calibration, November–January testing including the partial
February tail), except explicitly labeled legacy E2 LOMO results. A fixed later-season test does
not establish all-season reliability.


## 5.1 Task

At each decision *t* with passive-sensor features *x_t*, a policy outputs fire ∈ {0, 1}. The radar
turns on if the policy fires **and the battery has charge** (§5.3). The battery sustains about 11
radar minutes per orbit. The policies here score each minute on its own and do not see the charge;
planning how to spend it is left to the RL follow-up.

The gate is an onboard observation-prioritization policy. On all three missions it performs
**detection prioritization**: find precipitation the passive sensors see only as cloud.

The task is defined and solved **separately for each mission**: each has its own features, label,
splits, and fitted policies. The formal statement below is written for EarthCARE; TRMM uses the same
form with the PR-swath label, and FY-3G with the PMR-swath label (§5.8).

### Formal statement (LaTeX-ready)

Let $\mathcal{D} = \{(x_t, y_t, r_t)\}_{t=1}^{T}$ be the decisions in an evaluation block, with
always-available features $x_t \in \mathbb{R}^{13}$ (Tier A, §6.3), binary label
$y_t = \mathbb{1}[r_t \ge \tau]$, nadir precipitation rate $r_t$ (`prectot_nadir`), and threshold
$\tau = 1\,\mathrm{mm\,h^{-1}}$. Let $b_t \in [0, 100]$ be the battery charge in percent, with
$b_1 = 100$, and $e_t = 1$ if the satellite is in eclipse at $t$. A policy with score $s(x)$ and
threshold $\theta$ switches the radar on when

$$a_t = \mathbb{1}[\,s(x_t) \ge \theta\,]\;\mathbb{1}[\,b_t \ge c\,], \qquad
b_{t+1} = \min\!\big(100,\; b_t - c\,a_t + (1 - e_t)\big),$$

where $c$ is the charge one radar minute costs ($c = 5$ in the main case). The metrics are

$$\mathrm{capture} = \frac{\sum_t a_t\, y_t}{\sum_t y_t}, \qquad
\mathrm{mass\text{-}capture} = \frac{\sum_t a_t\, r_t}{\sum_t r_t},$$

$$\mathrm{precision} = \frac{\sum_t a_t\, y_t}{\sum_t a_t}, \qquad
\mathrm{lift} = \frac{\mathrm{capture}}{\frac{1}{T}\sum_t a_t}.$$

The oracle fires on every rainy minute the battery allows. All rainy minutes count the same and
waiting can only waste charge at the cap, so no policy can catch more of them.

Because $a_t$ changes $b_{t+1}$, this is a sequential problem. A fixed threshold is a legitimate
policy for it but not an optimal one: it cannot spend freely when the battery is full and about to
see sunlight, or hold back before an eclipse. That gap is what the RL follow-up can win. A second
sequential element, features revealed only after firing (`cpr_conditional`), stays out of this
paper.

## 5.2 Labels

- **EarthCARE primary:** *y_t* = 1 if `prectot_nadir` ≥ 1 mm/hr (base rate 13.7% overall, 12.8% in
  the test block).
- **TRMM primary:** *y_t* = 1 if `prectot_radar` (maximum `prectot` in the PR swath) ≥ 1 mm/hr;
  mass-capture is weighted by `prectot_radar_mean`, the mean over the PR swath (rain area × rate)
  (base rate 41.6% overall).
- **FY-3G primary:** *y_t* = 1 if `prectot_radar` (maximum `prectot` in the PMR swath) ≥ 1 mm/hr,
  weighted the same way (§5.8) (base rate 44.1% overall).
- **Secondary (all):** convective, `preccon` ≥ 1 mm/hr in the radar footprint (EarthCARE 1.2%).
- **Sensitivity:** thresholds 0.1 and 5 mm/hr, and the median-split `fire` label used by the
  CZML export (0.097 mm/hr on EarthCARE, ~47% positive in the test block).

Why 1 mm/hr is primary: it is a physically meaningful rain-rate threshold and gives a realistic
minority class. A median split is balanced by construction, which hides the base-rate problem the
budget metric is meant to expose.

## 5.3 The radar's energy budget, and the metrics

**The battery.** Radars run on stored energy. The gate therefore has a battery, simulated minute by
minute (`baselines/battery.py`):

- a radar minute uses **5%** of the charge;
- each sunlit minute returns **1%**; in eclipse nothing returns;
- with less than 5% left the radar stays off; the charge cannot exceed 100%.

Eclipse is computed from each mission's own orbit (time, latitude, longitude, Sun position), so the
budget follows the real sunlight of that orbit:

| per orbit, window mean | EarthCARE | TRMM | FY-3G (orbit only) |
|---|---|---|---|
| length (min) | 92.5 | 92.4 | 92.6 |
| eclipse (min) | 35 | 34 | 32 |
| sunlit (min) | 58 | 58 | 60 |
| **radar minutes the battery sustains (sunlit ÷ 5)** | **11.5** | **11.7** | **12.1** |

We call this the **11-minute battery**. It renews with every orbit: one orbit of sunlight returns
about 58% of the charge, and never more than a full battery (20 radar minutes) can be carried from
one orbit to the next. A cap on the share of a whole month would not do this: a threshold that keeps
the radar to 20% of a month's minutes still lets LightGBM run it for up to 33 of 93 minutes (35%) of a
single EarthCARE orbit, 40 of 92 (43%) of a TRMM orbit and 36 of 93 (39%) of an FY-3G orbit, spending
charge no battery would have. (Tier A gradient boosting fitted on the chronological training months,
threshold at the 80th percentile of its validation scores, applied to the Nov–Jan test block; complete
orbits only.)

**Why these numbers.** They are a scenario, chosen as follows.

- *5% and 1%* are the battery of JPL's smart-sensing simulations [candela2022dt], used for the
  SMICES concept, a radar limited to 20% of the time by its vehicle's power [swope2024smices]. JPL
  chose the two values to produce that 20%, so they are one piece of evidence, not two. They were set
  per 2-second step; we keep the ratio and apply it per minute.
- *No charging in eclipse* is our addition. JPL's model recharges at every step. A low-Earth orbit
  spends over a third of its time in shadow, so 20% of the orbit becomes 20% of its sunlit part.
- *Sensitivity.* If 20% already averages over eclipse, the radar gets about 18 minutes per orbit
  (3.2% per radar minute). RainCube, which flew a radar on a 6U CubeSat, ran it one orbit in four,
  an average of 23 minutes per orbit (2.5%) [raincube_eoportal]. We report **11 as the main case and 18 and 23 as
  sensitivity**; 11 is the strictest of the three.

**What the budget is not.** It is not the limit of these three satellites. Their power systems were
built to carry their radars:

| | EarthCARE | TRMM | FY-3G |
|---|---|---|---|
| radar power | ~300 W | 224 W | not published that we found |
| battery | 324 Ah, ~9.4 kWh | two 50 Ah, ~2.75 kWh | not found |
| battery used per eclipse, radar always on | ~11% (calculated) | 14–16% (measured) | not found |
| radar observing time | ~96% of June 2025 – January 2026: the two outages in the notices, 3.1 days (23–26 June 2025) and 6.3 days (22–28 October 2025), remove 9.4 of 245 days; minute-scale transmitter-off events are not counted, so this is an upper bound | every orbit; no published percentage | not found |

Using the radars' real operating time as the budget would allow about 89 of EarthCARE's 92.5 minutes (96% of the orbit), leaving
the gate nothing to decide. The interruptions that do occur are faults, software updates and
calibration commanded from the ground, not choices about which storm to measure. The benchmark
borrows these missions' orbits, footprints and sunlight, and asks what a radar with a small battery
could do there. Sources: [earthcare_eoportal, earthcare_cpr_disclaimer, jaxa_cpr_suspension, trmm_power].

**The metrics.**

| metric | definition | why |
|---|---|---|
| **capture** (primary) | fraction of positive decisions on which the radar is on | directly answers "how much precipitation does the radar get from its battery?" |
| **mass-capture** | fraction of total nadir precipitation (sum of `prectot_nadir`) in fired decisions | rewards catching heavy events, not just any event |
| **precision** | fraction of radar-on decisions that are positive | how much of the radar's on-time is wasted |
| **lift** | capture ÷ share of minutes the radar is on | improvement over random gating (random ≈ 1.0) |
| radar minutes per orbit | mean, 95th percentile, maximum | shows that the budget holds orbit by orbit |
| ROC-AUC, AP | threshold-free ranking quality | comparability with earlier numbers and other studies |

Reference policies: random gating, and the oracle on the same battery. The scanning radars see a
much wider area, so rain is under them more often and even their oracle runs out of charge.

Columns are named by battery: `capture@11min`, `@18min` and `@23min`. Capture is also reported as a
curve against radar minutes per orbit, by making the radar cheaper or dearer to run.

## 5.4 Policies

| # | policy | inputs | how the gate is set |
|---|---|---|---|
| P0 | always-on | none | fires every decision; with no battery limit it is the right end of every capture curve, so not run separately |
| P1 | random | none | random score, thresholded |
| P2 | geometry-only | Tier C features | logistic regression on geometry; thresholded |
| P3 | latitude band | `lat` | score = training-set positive rate of the decision's 5° latitude band; thresholded |
| P4 | single threshold | `tautot_mean` (night: `cldtmp_mean`) | optical depth by day, −cloud-top temperature by night, on one scale; thresholded |
| P5 | logistic regression | Tier A (and B, C) | standardized features; thresholded |
| P6 | gradient-boosted trees | Tier A (and B, C) | LightGBM, 300 trees; NaN handled natively; thresholded |
| P7 | small MLP | Tier A | 15-64-64-1 (13 features + 2 missing-value indicators), early stopping; costs the "neural policy" option in Section 6 |
| P8 | oracle | true label | fires on every rainy minute the battery allows |

**Threshold rule (deployable policies):** the strictest threshold that still uses at least 98% of
the energy an always-on radar would use, measured by running the battery over the calibration rows.
Too low a threshold drains the battery on poor minutes; too high a threshold leaves charge unused.
The rule needs scores and sunlight but no rain labels. Calibration rows are the seven training
months in seasonal LOMO and October in the chronological stress test; the threshold is then applied
unchanged to held-out rows. The battery is always enforced there, so a badly calibrated threshold
costs capture but can never overspend. P8 alone uses held-out truth as an oracle reference.

## 5.5 Missing values

- Drop decisions whose target is invalid (`*_valid` flags) from scoring and report the count.
- For features: gradient boosting handles NaN natively; for logistic regression, impute with the
  training-block median and add a missing-indicator column. Report how many rows were affected.
- `lwtup_fore` is NaN at weather-step boundaries (11,760 rows on EarthCARE); keep it, with the
  indicator. `cldtmp_mean` is NaN in 17,425 rows (no cloud top in the swath).
- `tautot` at night: see Section 6. Do not silently feed nighttime optical depth to a policy that
  claims to be onboard-realistic.

## 5.6 Historical EarthCARE results: Chronological future-season stress test

Full tables in `13_key_numbers.md` and `missions/earthcare/results/`. On the 11-minute battery, capture of
rainy minutes: random 12.1%, geometry LR 16.3%, latitude band 17.3%, single threshold 28.5%, logistic
regression 43.5%, MLP 48.6%, **LightGBM 48.9% (AUC 0.893 [0.891, 0.896], AP 0.544)**, oracle 95.2%.
Single features (E11): `tautot_mean` AUC 0.834, `tautot_max` 0.812, `cldtot_mean` 0.652,
`cldtmp_mean` 0.619 (inverted). Within this chronological stress test, both §5.7 conditions are met: the learned policies beat geometry by
26–33 capture points, and the gap to the oracle (46.3 points) is the room left for RL. TRMM has
less: LightGBM catches 25.6% of rainy minutes and the oracle only 30.9%, because rain is under TRMM's
wide radar 41% of the time and the battery runs out first. On TRMM, rain *amount* is the more useful target: the
oracle chases every rainy minute equally and collects 25.9% of the rain mass, LightGBM 45.1%.

**The EarthCARE bar for an RL policy:** on the same battery and the same test block, catch more
rainy minutes than LightGBM: 48.9% at 11 radar minutes per orbit, 65.3% at 18, 74.4% at 23.

## 5.7 What counts as a positive result

The learned policies are only worth reporting as a contribution if:
- they beat P2/P3 (geometry) clearly, showing the imager adds value beyond orbit position, and
- the gap to P8 (oracle) is reported honestly, since that gap is the room left for RL.

## 5.8 FY-3G: the same detection label on a third orbit

FY-3G uses TRMM's label form: *y_t* = 1 if `prectot_radar` (maximum `prectot` in the 303 km PMR
swath) ≥ 1 mm/hr, with mass-capture weighted by `prectot_radar_mean`. The threshold stays 1 mm/hr on
all three missions so they remain comparable, although the PMR's Ka band detects lighter rain than
TRMM's PR; a lower threshold is part of E7, not the primary label. Feature tiers are TRMM's
(`06_onboard_feasibility.md` §6.7), since MERSI-RM-like and VIRS-like inputs are the same G5NR
proxies. E6 uses bands < 23.5°, 23.5–35° and ≥ 35°; the last is the latitude range FY-3G adds over
TRMM.

**Why there is no value-prioritization label.** All three gates see clouds through visible/infrared
channels, so detecting rain is the right objective. A gate fed by a microwave imager, which already
sees rain, would instead have to score what the radar adds beyond it (vertical structure, light rain
and snow, or the passive retrieval's uncertainty); that case is future work
(`08_limitations_future_work.md`).

## 5.9 One policy set per mission; cross-mission transfer

The policies P0–P8 are fitted and evaluated separately for each mission. A single model trained on
all three missions is not used: their label footprints (nadir line vs. 247 or 303 km swath), base
rates, latitude ranges and feature sets differ, and pooling would reduce them to their shared
features. Transfer is
measured separately in E12, after each mission's own results exist: train on one mission's data,
apply to another's with the shared features (geometry tier, cloud proxies), and report the loss
relative to that mission's own policy. A large loss when transferring from EarthCARE to TRMM, for
example, would show that a policy trained only on ~14:00/~02:00 weather does not cover other times of
day.
