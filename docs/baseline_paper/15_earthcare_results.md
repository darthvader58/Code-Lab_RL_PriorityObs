# 15. EarthCARE Results Report

**Evaluation scope.** Seasonal leave-one-month-out is the primary seasonal robustness evaluation
for EarthCARE and TRMM, separately. See [07_experiments.md](07_experiments.md) for the common fold
protocol and [16_seasonal_results.md](16_seasonal_results.md) for generated monthly results.
The legacy figures and numbers below describe the **Chronological future-season stress test**
(June–September training, October calibration, November–January testing including the partial
February tail), except explicitly labeled legacy E2 LOMO results. A fixed later-season test does
not establish all-season reliability.


This section collects the finished EarthCARE results in one place: the figures, the summary tables,
what each experiment showed, and whether it answered its research question. All numbers come from
`missions/earthcare/results/` (run of E1–E11 with P7, seed 0, dataset SHA-256
`9fe09a93c8b0640f73f23d8422f869573ca172c90c242a4536fdd08a3eb82424`). Every figure is drawn from those
files by

    python -m baselines.paper_figures --mission earthcare

into `docs/baseline_paper/figures/earthcare/`. The detailed tables are in `07_experiments.md`, the
written discussion in `10_results_and_discussion.md`, and every number with its source in
`13_key_numbers.md`.

**Setup in one paragraph.** 352,800 one-minute radar on/off decisions along EarthCARE's real ground
track (June 2005 – January 2006 of G5NR). Label: precipitation ≥ 1 mm/hr under the CPR's nadir line.
Inputs: 13 passive features from the 150 km MSI swath plus orbit geometry (Tier A). Split by weather
time: train June–September, validate October, test November – January (133,350 decisions, base rate
12.8%). Main metric: capture, the share of rainy minutes the radar is on for. The radar runs
on a battery (§5.3) that recharges only in sunlight and sustains about 11 radar minutes per orbit.

---

## 15.1 Verdict: was the experiment successful?

**Yes, on all four EarthCARE research questions.** The benchmark is built, every experiment E1–E11
ran, and each result is clear and statistically secure. It also has limits, listed in §15.9, and
those belong in the paper.

| research question | outcome | evidence | verdict |
|---|---|---|---|
| **RQ1:** can passive context predict rain under the nadir radar without temporal leakage? | AUC 0.893 [0.891, 0.896]; random vs. time-blocked split differ by only 0.004 AUC; every held-out month 0.887–0.907 (LightGBM); historical protocol comparisons differ in training size and calibration | E1, E2, E10 | ✅ answered: yes |
| **RQ2:** how much rain does a gate catch on a limited battery? | 48.9% of rainy minutes at about 11 radar minutes per orbit: 4.0× random (12.1%), 3.0× geometry-only (16.3%) | E3, E10 | ✅ answered: strong skill, with 46.3 points of headroom left for RL |
| **RQ3:** does scoring against the imager swath distort results? | positive class 2.2× larger (13.7% → 30.0%); precision inflated from 52.1% to 80.8% | E4 | ✅ answered: yes, strongly |
| **RQ4:** is it feasible onboard, and does it work at night? | night-capable inputs keep 80–84% of capture; policies need 16–18,300 parameters, ~1 ms per decision | E5, E9 | ✅ answered: yes, timed on a laptop only (§15.9) |
| **RQ5:** how do the missions compare? | vs. TRMM in shared latitudes: same AUC (0.855 vs. 0.849); a policy moved to TRMM loses ≤ 2.7 points of capture; no significant difference between EarthCARE's local-time windows and other hours | E12 | ☑ answered for TRMM and FY-3G (FY-3G → EarthCARE transfer ≤ 3.8 points; FY-3G's gate is 1.4–2.8 points worse inside EarthCARE's windows) |

What counts as success here: the paper is a **benchmark** paper. It succeeds when it gives a clean,
leakage-free bar for an RL policy to beat and explains what sets that bar. It does not need the
static gate to be perfect, and the gap to the oracle is the room RL has to work in. On that standard
EarthCARE succeeded. The bar for RL is **LightGBM: 48.9% capture on the 11-minute battery (65.3% at
18 minutes, 74.4% at 23), AUC 0.893**, on the November–January test block.

---

## 15.2 Where the radar sees rain (dataset)

![Share of decisions with rain under the radar, 5° cells](figures/earthcare/fig2_rain_map.png)

**Figure 2.** Share of decisions with ≥ 1 mm/hr under the CPR, in 5° cells with at least 30
decisions (all 352,800 decisions). The ITCZ, the mid-latitude storm tracks of both hemispheres, and
the dry subtropical highs (eastern Pacific, Sahara–Arabia, southern Africa) show up clearly, as does
the outline of South America. Two parallel rain bands either side of the equator in the
eastern Pacific match G5NR's known split-ITCZ bias (Limitation: one model). Polar cells are dry,
which is why the polar stratum has the lowest base rate (4.4%).

## 15.3 Main result: capture on a battery (E3, E10)

![Capture vs. radar time for all policies](figures/earthcare/fig3_capture_curves.png)

**Figure 3.** Capture vs. radar minutes per orbit on the time-blocked test block, as the radar is
made cheaper or dearer to run. Grey dashed lines: random and the oracle. The dotted line is the
11-minute battery. Precision lift in the table is precision divided by the base rate.

| policy | AUC [95% CI] | capture, 11 min | 18 min | 23 min | mass-capture, 11 min | precision lift, 11 min |
|---|---|---|---|---|---|---|
| P1 random | 0.501 | 12.1% | 18.9% | 24.2% | 12.6% | 1.0× |
| P2 geometry LR | 0.593 [0.589, 0.598] | 16.3% | 25.8% | 32.1% | 18.5% | 1.3× |
| P3 latitude band | 0.629 | 17.3% | 27.0% | 33.1% | 21.4% | 1.4× |
| P4 single threshold | 0.718 [0.715, 0.722] | 28.5% | 41.3% | 50.2% | 39.4% | 2.4× |
| P5 logistic regression | 0.837 [0.834, 0.840] | 43.5% | 59.4% | 68.3% | 55.8% | 3.6× |
| **P6 LightGBM** | **0.893 [0.891, 0.896]** | **48.9%** | **65.3%** | **74.4%** | **56.0%** | **4.1×** |
| P7 MLP 64-64 | 0.889 [0.887, 0.891] | 48.6% | 64.3% | 73.2% | 56.5% | 4.1× |
| P8 oracle | 1.000 | 95.2% | 100% | 100% | 82.2% | 7.8× |

LightGBM uses 11.1 radar minutes per orbit on average, 18 at the 95th percentile and never more
than 24.

What this shows:
- **Passive context carries real information.** LightGBM catches 4.0× as many rainy minutes as
  random gating on the same battery.
- **Geometry alone is not enough.** Knowing where the satellite is (latitude, surface, local time)
  gives only 16–17%, so the gain comes from what the imager sees.
- **The decision is not one-dimensional.** The best single-feature rule (optical depth by day,
  cloud-top temperature by night) reaches 28.5%, 20.4 points below LightGBM.
- **Non-linear models help, but the choice between them barely matters.** LightGBM beats logistic
  regression by 5.4 points [4.7, 6.1]. On the 11-minute battery it is statistically tied with the MLP
  (+0.4 [−0.1, +0.9]); at 18 minutes it is 1.0 points ahead [0.4, 1.6].
- **The gate favours heavy rain.** It catches 56.0% of the rain amount against 48.9% of rainy
  minutes.

![Bootstrap intervals](figures/earthcare/figS1_bootstrap.png)

**Figure S1.** 95% intervals from 1,000 whole-day resamples of the test block. The intervals are
narrow (±0.3 AUC points, ±0.8 capture points), so every ranking except P6 vs. P7 in capture holds
up under resampling.

## 15.4 Label geometry: radar footprint vs. imager swath (E4)

![Positive rate and precision, nadir vs swath](figures/earthcare/fig4_label_geometry.png)

**Figure 4.** (a) Test-block positive rate when the label is taken under the radar (nadir) vs. over
the whole 150 km imager swath. (b) Precision on the 11-minute battery of the *same* nadir-trained LightGBM,
scored against each label. (c) Positive rate by latitude over the whole dataset; the shaded gap is
swath "rain" the radar could not have measured.

| label | positive rate nadir / swath | swath positives with no rain under the radar | precision nadir / swath | capture nadir / swath | AUC range |
|---|---|---|---|---|---|
| total ≥ 1 mm/hr | 12.8% / 27.9% (whole set 13.7% / 30.0%) | 54.2% | 52.1% / 80.8% | 48.9% / 34.7% | 0.890–0.899 |
| convective ≥ 1 mm/hr | 1.2% / 5.2% | 77.3% | 8.3% / 35.3% | 87.0% / 83.9% | 0.957–0.965 |

The finding: a study that scored EarthCARE's radar against swath truth would report the radar finding
rain on 81% of its on-time when the real figure is 52%. More than half of "rainy" swath minutes have
no rain where the radar points. Ranking quality (AUC) barely changes, so the label choice changes
the *reported numbers*, not which scenes the policy prefers. The gap is present at every latitude
(panel c) and is widest in the tropics.

## 15.5 Onboard feasibility: feature tiers, day and night (E5, E9)

![Feature tiers day and night](figures/earthcare/fig5_tiers_day_night.png)

**Figure 5.** (a) Night-only capture curves per feature tier. (b) Capture on the 11-minute battery
for a radar run only by day, only by night (each spends the whole orbit's charge in its half), and all
the time with the gate switching between day and night inputs.

| tier (LightGBM) | inputs | day | night | switched | retention vs. A |
|---|---|---|---|---|---|
| A (full) | 13 | 75.9% | n/a (optical depth is daylight-only) | 40.2% | 100% |
| A − optical depth | 11 | 51.5% | 55.3% | 33.6% | 83.7% |
| B (cheap: cloud-top temperature, longwave, geometry) | 10 | 46.1% | 53.3% | 32.0% | 79.7% |
| C (geometry only) | 7 | 37.4% | 38.3% | 21.7% | 53.9% |

| policy (E9) | parameters | size | operations per decision | wall time (Python, laptop) |
|---|---|---|---|---|
| P2 geometry LR | 8 | 2.8 kB | ~7 multiply-adds + sigmoid | 0.85 ms |
| P5 logistic regression | 16 | 3.3 kB | ~15 multiply-adds + sigmoid | 0.83 ms |
| P7 MLP | 5,249 | 134 kB | ~5,120 multiply-adds | 1.30 ms |
| P6 LightGBM | 18,300 | 1.05 MB | ~3,346 comparisons (300 trees) | 1.06 ms |

Result: useful gating does **not** need onboard cloud retrievals. Infrared-like inputs (Tier B) keep
80% of full-feature capture and come within 2 points of the richer tier at night. Optical depth is worth about
24 points to a day-only radar. Every policy decides in about 1 ms against a 60 s decision interval, so the
policy itself is not the bottleneck; computing the input features is.

## 15.6 Where the gate works and where it struggles (E6)

![Skill by latitude band and surface](figures/earthcare/fig6_strata.png)

**Figure 6.** Base rate, AUC and capture per stratum, from one battery run over whole orbits. Orange
ticks show how much of its radar time the gate spends in each stratum.

- **Best:** land (AUC 0.950, capture 60.8%) and mixed coasts (0.912, 59.8%).
- **Hardest to rank:** the tropics (AUC 0.846), where rain is most common (19.3%) and comes from
  convection that the imager sees mostly as deep cloud.
- **Lowest capture:** polar regions (36.4%) despite a very high AUC (0.940). Rain there is rare
  (4.4%), so a single global threshold has the radar on for only 3.4% of polar minutes. A per-region threshold or a
  sequential policy could recover this, which makes it a concrete target for RL.

## 15.7 What drives the gate (E11)

![Feature importance](figures/earthcare/figS2_feature_importance.png)

**Figure S2.** (a) Drop in test AUC when each feature is shuffled. (b) AUC of each feature on its
own; * means a lower value predicts rain.

Optical depth dominates (`tautot_max` 0.207, `tautot_mean` 0.091 AUC drop), then outgoing longwave
(0.052), cloud fraction (0.038) and latitude (0.030). Orbit timing and longitude contribute almost
nothing. This matches the physics: thick, cold, high clouds are where a radar finds precipitation.

## 15.8 Robustness (E1, E2, E7, E8)

![Split robustness](figures/earthcare/figS3_split_robustness.png)

**Figure S3.** AUC for each held-out month (solid; trained on the other seven) for P5–P7, against
each model's time-blocked test score (dashed; trained Jun–Sep only, scored Nov–Jan, shaded).

- **Historical split comparison (E1).** A random split gives AUC 0.833 against 0.837 time-blocked, but the comparison also changes seasonal composition and cannot prove absence of leakage.
- **Historical seasonal comparison (legacy E2).** Training only on Jun–Sep and testing
  on Nov–Jan crosses a season. Holding out each winter month instead, with the other winter months
  in training, gives the following descriptive comparison:

  | policy | Nov–Jan AUC, trained Jun–Sep | Nov–Jan AUC, trained on the other 7 months | gain | AP gain | AUC over all 8 held-out months |
  |---|---|---|---|---|---|
  | P5 logistic regression | 0.837 | 0.843 | +0.006 | 0.408 → 0.417 | 0.811–0.844 |
  | P6 gradient boosting | 0.893 | 0.905 | +0.012 | 0.544 → 0.581 | 0.887–0.907 |
  | P7 MLP | 0.889 | 0.903 | +0.014 | 0.527 → 0.569 | 0.879–0.905 |

  These are historical results retained for reproduction. The differences are not an isolated
  seasonal effect or a justified upper bound: folds also train on more months, use different
  calibration and average monthly scores rather than the pooled chronological score. Matching
  policy rankings does not establish that the chronological result is conservative in every
  month or metric. The primary seasonal evaluation is now reported in §16 for both missions.
- **Threshold-independent ranking (E7).** LightGBM beats logistic regression on all five labels (AUC
  0.893–0.957). Gates trained for rare rain catch most of it on the 11-minute battery (68.4% of
  ≥ 5 mm/hr minutes, 87.0% of convective minutes), at the price of many dry radar minutes.
- **Clean data (E8).** 0 invalid labels. 28,608 rows have a missing feature (cloud-top temperature
  where there is no cloud; one forward-view value per weather step), handled natively by LightGBM
  and by imputation with indicators for LR and MLP.

## 15.9 Limits and open items

These are limits on the claims, not failures of the experiment. State them in the paper (see
`08_limitations_future_work.md`):

1. **Simulated truth.** Labels and features are G5NR diagnostics at ~7 km, not CPR or MSI
   retrievals. The split-ITCZ bias is visible in Fig. 2.
2. **One period and two local times.** One simulated June–January, sampled near 14:00 and 02:00
   local time only (82% of decisions within ±6 h of those times).
3. **Convective rain is found inefficiently.** A gate trained for it catches 87.0% of convective
   minutes, but only 8.3% of its radar minutes are convective, which points to better features rather
   than a better learner.
4. **Polar radar time.** With one global threshold, polar regions get too little radar time
   (§15.6).
5. **Timing on a laptop only.** No timing on flight-like hardware yet (Raspberry Pi–class or LEON);
   this is future work.
6. **The battery is a scenario, and the gate does not plan for it.** EarthCARE's own power system can
   run its radar almost continuously; the battery models a smaller mission on the same orbit (§5.3). The gate never
   sees the charge. That is deliberate (it is the static bar) and is what the RL follow-up adds.
7. **Cross-mission comparison (E12)** covers all three missions inside TRMM's ±35.2°; FY-3G's
   latitudes beyond that band (46% of its decisions) are not yet compared with EarthCARE's.

## 15.10 Headline numbers for the abstract and talks

- **49%** of rainy minutes caught with about **11 radar minutes per 92-minute orbit** (random: 12%;
  geometry: 16–17%); 65% at 18 minutes and 74% at 23.
- **AUC 0.893** [0.891, 0.896], in the chronological stress test; seasonal results are reported separately in §16.
- **2.2×** inflation of the positive class, and precision inflated from **52% to 81%**, if the nadir
  radar is scored against swath truth.
- **80–84%** of skill kept with night-capable inputs; **~1 ms** and **3 kB–1 MB** per policy.
- **46.3 points** of headroom between the best static gate and the oracle: the target for RL.
