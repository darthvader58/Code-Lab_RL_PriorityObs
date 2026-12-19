# 8. Limitations and Future Work

## Seasonal evaluation limitations

LOMO is primary for seasonal robustness; the chronological split is a future-season stress test.
Neither a fixed November–January test nor eight held-out months establish year-round or multi-year
reliability. The dataset is a limited G5NR model-weather period, not independent observed climates.
LOMO trains on months on both sides of its test month, shares training data across folds, and uses
seven months rather than four. Differences from chronological results therefore confound season,
training size and calibration; they are not a causal seasonal penalty.

Thresholds set on the training months avoid held-out-label leakage but are in-sample calibration.
Base rates, score thresholds, missingness and feature importance can shift across months. Report each fold and its whole-day bootstrap
interval separately; averages of interval endpoints are descriptive, not pooled confidence limits.
EarthCARE and TRMM are evaluated separately under compatible folds, and their shared G5NR weather
limits the independence of E12. Real-data and longer-period studies remain future work.


## 8.1 Limitations (state each one in the paper)

1. **Model diagnostics, not retrievals.** Features are G5NR diagnostics used as idealized proxies for
   passive-sensor products. No instrument forward model or retrieval chain was applied. `tautot` is a
   column total; a real MSI or VIRS optical-depth retrieval describes the top cloud layer and needs
   daylight. G5NR produces no microwave brightness temperatures at all, which is why every mission's
   passive context is visible/infrared and the microwave imagers (TMI, MWRI-RM) are not used (§3.8).
2. **Resolution.** G5NR is ~7 km and 30 min; MSI pixels are ~500 m, and the radar footprints range
   from ~1 km (CPR) to ~5 km (PR, PMR). Sub-grid convection is not resolved. Labels are the maximum
   over model cells, not a radar simulation.
3. **One simulated period.** June 2005 – January 2006 of a single nature run, for all three
   missions. Results may not transfer to other years, to reanalysis, or to real observations. G5NR has
   a documented split inter-tropical convergence zone and a weaker-than-observed Hadley circulation
   [gelaro2015g5nr], which may affect where tropical precipitation, and therefore tropical gating
   skill, appears. This matters most for TRMM, whose coverage is entirely tropical and subtropical.
4. **The battery is a scenario.** EarthCARE and TRMM had the power to run their radars almost
   continuously, so the 11-minute battery describes a smaller future mission flying the same orbit,
   not these satellites. Its 5%-per-minute cost and 1%-per-minute recharge come from JPL's
   simulations, which chose them to give a 20% duty cycle for the SMICES concept; dropping recharge in eclipse is our own
   step and may count eclipse twice if that 20% was already an orbit average. The 18- and 23-minute
   cases bound this. Recharge is the same in every sunlit minute: array angle, battery ageing,
   temperature and the rest of the spacecraft's load are not modelled (§5.3).
5. **Policies that do not plan.** The battery limits every gate, but no policy here sees the charge
   or looks ahead; each applies one threshold until the battery runs out. There is also no switching
   cost, no warm-up time, and no use of radar-only features revealed after firing. Planning is
   deferred to the RL papers; §8.2 sets out the sequential problem.
6. **Proxy forward view.** `lwtup_fore` is the next decision's swath mean, not a BBR footprint.
7. **Three cases, not a general result.** Each mission is trained and validated separately, and the
   three can give different answers. Agreement across them supports a general conclusion; it does
   not prove one. Results for any other radar mission still need that mission's own dataset.
8. **Diurnal coverage.** EarthCARE's sun-synchronous orbit samples each location at nearly fixed
   local times: ~14:00 (descending) and ~02:00 (ascending); 13:56–13:57 and 01:56–01:57 at the
   nodes over the study window, with 82% of minutes in the six local hours around them. Every EarthCARE rate (positive rate, recall, AUC) is therefore
   conditional on precipitation present at those times, not on daily precipitation. Precipitation
   between the windows, such as late-afternoon convection over land, never enters the EarthCARE data.
   The labels are still correct for the gating task, because the radar can only measure what is
   beneath it when it passes over. TRMM and FY-3G, in precessing orbits, sample all local times, so
   the paper measures this limitation directly (E12) rather than only stating it. Their coverage of
   the day is accumulated over many days; a given storm can still form and dissipate between passes.
9. **Latitude coverage.** TRMM's 35° orbit covers only the tropics and subtropics, and FY-3G's 50°
   orbit reaches the lower mid-latitudes. Poleward of ~50°, only EarthCARE samples, at its two local
   times, so the diurnal question (Limitation 8) stays open for high-latitude precipitation.
   Cross-mission comparisons must be restricted to the latitudes the compared missions share or
   reported by latitude band.
10. **Visible/infrared context only.** All three gates see clouds, not rain. Missions whose passive
    sensor already sees precipitation (a microwave imager) pose a different
    question, how much the radar adds beyond it, which this paper does not answer. FY-3G's 2025–26
    orbit is also paired with 2005–06 weather by day of year, as EarthCARE's is, and its two orbit
    raises in the window move the track along-orbit once each (`../FY3G_trackwise_method.md` §4).
11. **Policy timing was measured on a laptop, not on flight-like hardware (assumption).** The
    per-decision cost in §6.2 comes from Python on a laptop CPU (about 1 ms per decision, mostly
    interpreter overhead) plus counted operations (at most ~5,000 multiply-adds or ~3,350 tree
    comparisons). The claim that the policies fit onboard rests on two assumptions: that a flight
    processor is no more than a few hundred times slower than the laptop, and that the policy would
    be compiled (C or fixed-point) rather than run in Python. A radiation-hardened LEON-class
    processor (tens to hundreds of MIPS) satisfies the first with a wide margin against the 60 s
    decision interval, but this was not measured. Memory (3 kB to 1 MB serialized) was not checked
    against a specific flight computer either. For a real-life use case, the policies should be timed
    on representative hardware before any claim of onboard readiness (future work 7).

12. **One label family.** Every gate is trained and scored on whether a minute holds rain above a
    threshold. The label-sensitivity analysis (paper: Results, "Robustness to the label definition") shows the ranking holds for 0.1, 1 and 5 mm/hr, convective rain and a
    median split: gradient boosting leads logistic regression in AUC by 0.03–0.07 and in capture on
    every label and mission. It does **not** cover a rain-amount objective, in which a minute is worth
    its rain rate and a gate is judged on the rain mass it collects. That is a different target, not
    a different threshold: no policy was trained for it, and the minute-count oracle is not an upper
    bound on it (25.9% of TRMM's swath rain mass against 46.8% for gradient boosting). §8.2.1 gives
    the dynamic program that computes its optimum.
13. **Operating assumptions (paper: Problem, "Operating assumptions").** Every statement about onboard
    use is conditional on five assumptions: (A1) an onboard path that brings the minute's imager data
    to a processor able to switch the radar within seconds, which none of EarthCARE, TRMM or FY-3G has
    (dynamic targeting closed such a loop only on the small satellite CogniSAT-6); (A2) inputs
    computed onboard every minute: Tier A needs swath-wide cloud retrievals, Tier B calibrated
    thermal-infrared brightness temperatures, only Tier C (orbit + land mask) exists today; (A3) a
    radar cycled minute by minute with no warm-up or thermal limit, whereas flown power-limited
    schedules switch per orbit (RainCube one orbit in four, CloudSat sunlit part only); (A4) the
    battery is a scenario; (A5) charge and eclipse timing are known onboard, which holds today. The
    assumptions do not affect the comparison between gates, only whether the system can be built now.

## 8.2 Future work: toward onboard sequential decisions

Mirrors the paper's Future Work section (`sections/future.tex`). It builds on the Discussion
subsection "What the bar means for a sequential policy" and does not repeat it. Each direction gives
what to do, which results point to it, how to evaluate it on the same battery, folds and metrics,
and what result counts as success or failure.

### 8.2.1 A sequential formulation with exogenous weather

- **State:** passive inputs of a feature tier, state of charge, eclipse flag, time to the next
  eclipse entry or exit, orbit phase, month. **Action:** radar on/off. **Reward:** a rainy minute
  caught (nadir radar) or the swath rain amount (scanning radars). **Constraint:** the battery
  (`baselines/battery.py`).
- **Weather is exogenous:** the action changes only the charge. Consequences:
  1. *Exact replay.* Any policy is evaluated exactly by running it along the logged tracks and
     updating the battery; no world simulator and no off-policy correction. Folds, whole-day
     bootstrap and paired comparisons apply unchanged.
  2. *Action masking, not a soft constraint.* The battery is deterministic and known, so "on" is
     masked when charge < cost [huang2022masking]. Constrained-MDP / Lagrangian methods
     [altman1999cmdp, achiam2017cpo, tessler2019rcpo] bound the expected cost; they fit an uncertain
     or average constraint (battery fade, downlink volume), not a known per-orbit battery, where an
     average constraint can still fail in single orbits (a monthly radar-time cap let gradient
     boosting run the radar for 35–43% of single orbits).
  3. *Clairvoyant optimum by dynamic programming* over (time, charge): V_t(b) = max_a [a r_t +
     V_{t+1}(b')]. 101 charge levels × ~44,100 decisions per month ≈ 4.5 × 10⁶ updates on the
     11-minute battery. For minute count it equals the greedy oracle; for rain amount it does not, and
     it gives the first upper bound on mass capture (the minute-count oracle is not one: 25.9% vs.
     gradient boosting's 46.8% on TRMM, 24.5% vs. 45.7% on FY-3G). It is also the imitation expert.
  4. *Where the gain must come from.* Nadir lag-1 autocorrelation 0.106, so little from forecasting
     the label; swath cloud fields persist 3–6 decisions, a small lever. The static gates already
     spend 98% of the charge (11.3 of 11.5 minutes per orbit on EarthCARE), so a sequential policy
     wins only by spending the same minutes on better ones (battery/eclipse timing, regional
     allocation). Headroom on minute count: 40.7 points on EarthCARE, 4.1–4.4 on the scanning radars
     (upper bounds); on rain amount unknown until the DP is solved.
- **Decision criterion:** on EarthCARE, beat gradient boosting's 50.0% by more than the monthly
  bootstrap half-width (±0.9 to ±1.4 points), paired intervals excluding zero in most months, worst
  month reported; otherwise a thresholded classifier is sufficient. Scanning radars: judge on mass
  capture relative to the DP optimum.

### 8.2.2 Algorithms worth testing

PPO with masking [schulman2017ppo, huang2022masking]; constrained methods once the battery model is
uncertain [achiam2017cpo, tessler2019rcpo]; DAgger imitation of the DP expert [ross2011dagger], as
the dynamic-targeting work imitated a DP expert (+10.0% over the best heuristic)
[breitfeld2025learning], noting that the expert is clairvoyant, so the imitation gap measures how
much of the optimum needs foresight; input-driven methods, because return variance is dominated by
the weather: input-dependent baselines [mao2019input] and exogenous/endogenous decomposition
[dietterich2018exogenous], with the endogenous state reduced to the charge. Precedent: RL for agile
Earth-observing satellite scheduling [herrmann2023agile] and a comparison of A2C, DQN, PPO, shielded
PPO and MCTS-Train with battery, reaction-wheel and data constraints in Basilisk / `bsk_rl`
[herrmann2023comparative]. Cost envelope: the MLP (~5,250 parameters, ~5,100 multiply-adds); the
sequential inputs add five numbers. Prefer a family only on held-out months.

### 8.2.3 Training and testing on real archives

Real collocated EarthCARE MSI (thermal-infrared channels, daytime cloud products) and CPR nadir
precipitation; TRMM VIRS and PR; FY-3G MERSI-RM and PMR if accessible. EarthCARE's CPR observed at
most 96% of the window and TRMM's radar ran almost continuously, so the archives are almost fully
labelled logs and exact replay applies (outage minutes removed; they were faults and commanded
suspensions, not gate choices). Offline training from fixed logs is a recognized obstacle to
real-world RL [dulacarnold2021challenges]; here the log records the outcome of either action.
Success: the policy ranking survives and the thermal-infrared tier keeps a similar share of switched
capture (90% on EarthCARE). Failure: real thermal-infrared inputs lose much more, so onboard cloud
retrievals become a requirement.

### 8.2.4 Microwave context

TRMM's microwave imager or FY-3G's MWRI-RM: detection becomes largely passive, so the label must
score what the radar adds (vertical structure, light rain and snow, the passive retrieval's
uncertainty). Needs real data (TRMM's archive collocates its microwave imager with the PR) or a
microwave forward model on G5NR. If a gate on microwave context gains little over firing wherever
the passive retrieval shows rain, rewrite the objective around the passive retrieval's uncertainty.

### 8.2.5 Learning and adapting in orbit

- **Censored feedback ("apple tasting" [helmbold2000apple]):** once gated, labels arrive only for
  observed minutes, so an onboard learner never sees its misses. Remedy: a small reserve of
  exploratory minutes fired independently of the gate. Upper-bound cost per exploratory minute per
  orbit: (0.556 − 0.137)/12.6 = 3.3 capture points on EarthCARE; (0.882 − 0.416)/38.4 = 1.2 on TRMM.
  One exploratory minute every ten orbits: ≤ 0.3 points, ~47 random labels per month.
- **Label-free recalibration:** the threshold rule needs scores and sunlight only, so it can run
  onboard on recent orbits. Evidence: on FY-3G in December 2005 the battery sustained 13.4 radar
  minutes per orbit but the fixed-threshold gate used 12.5. Success: usage tracks the budget and
  capture rises in short-eclipse months; failure: it chases noise.
- **Moving between orbits:** gradient-boosting transfer ≤ 0.6 points between scanning radars and
  ≤ 1.5 with EarthCARE, logistic regression up to 4.8; FY-3G's gate is 1.4 points worse inside
  EarthCARE's windows. Validate with the local-time split before trusting an uploaded policy; study
  the FY-3G local-time gap directly with G5NR's half-hourly fields along EarthCARE's track.

### 8.2.6 Safety and assurance

Shield on the known battery, with a floor above the radar's cost [alshiekh2018shielding] (shielded
PPO also in [herrmann2023comparative]); exploration only on the ground by exact replay, so of the two
safe-RL families [garcia2015safe] only deployment risks remain: hard constraints, non-stationarity,
explainability [dulacarnold2021challenges]. Deterministic fixed-point inference; fallback to a
geometry-only gate (Tier C gradient boosting keeps 58% on EarthCARE) when imager inputs are missing;
trees are finite threshold rules that can be enumerated, networks need other bounds (trees 1.05 MB
vs. MLP 134 kB). Downlink inputs, score, charge and action per decision so the ground can replay and
audit every decision; keep an uplinked threshold and an off switch.

### 8.2.7 A path to flight

Heritage: EO-1 [chien2005eo1], Φ-Sat-1 [giuffrida2022phisat], CogniSAT-6 dynamic targeting
[dt2025cognisat6, ubotica_dt].
1. **Compile and time** (generated C for trees, fixed-point network) on a low-power board, then a
   flight-representative processor (e.g. LEON3/LEON4 or an FPGA soft core), together with input
   generation. Success: a decision within a few seconds of its imager line.
2. **Shadow mode** on a mission that keeps its radar on: decisions logged and downlinked, scored
   exactly against what the radar measured. Pass if onboard-scored capture agrees with ground replay
   within the whole-day bootstrap interval.
3. **Closed loop** only then, with shield, fallback, ground override and, if learning continues, an
   exploratory reserve.

### 8.2.8 Further directions not in the paper

- **Finer cadence.** Precipitation decorrelates within one minute at nadir; a 10-second cadence
  would test whether faster gating helps.
- **A named target mission.** Re-run the battery with the power system of a specific small-satellite
  radar, e.g. INCUS, whose scanning Ka-band radars are closest to the TRMM and FY-3G cases.
- **Quantify the diurnal blind spot** along EarthCARE's track with G5NR's 30-minute fields.
- **Forward-looking context** from imager pixels ahead of nadir, connecting this work to dynamic
  targeting.
- **A-Train analogue** (MODIS + CloudSat) as a multi-year real-data second case.

## 8.3 Mission staging and requirements

The three missions are separate application cases, done one at a time (advisor's recommendation:
depth on one case before breadth). EarthCARE is the primary case and is completed first. TRMM is
second: it reuses almost the whole EarthCARE pipeline (cloud-proxy passive features on G5NR) and its
2005 orbit matches the G5NR year. FY-3G is third: it reuses TRMM's pipeline and label unchanged, with
a wider swath and a 50° orbit. Working one mission at a time also
produces a repeatable method; the later missions may still expose problems that require changes to
it.

Requirements common to all three:

- Only passive measurements available before the decision may enter the policy's input. Radar
  measurements stay withheld until the action is scored.
- Labels must follow each radar's own footprint and scanning geometry (Section 4).
- Any energy or switching cost must be justified for that mission, or labelled a scenario (§5.3). Carrying a radar does
  not mean rapid, policy-controlled switching is operationally supported.
- The orbit must come from that mission's historical TLE set, matched to G5NR by UTC time of day and
  day of year.

If TRMM or FY-3G cannot be completed at the same depth as EarthCARE before submission, the paper is
submitted as EarthCARE-only, and the unfinished missions move to a follow-up paper
(`14_submission_plan.md`).

## 8.4 Closing paragraph (draft)

> Autonomous prioritization of Earth-science observations needs benchmarks before it needs
> learners. These three benchmarks fix the label, split, and metric for prioritizing a spaceborne
> radar's observations on missions with different orbits, radar geometries, and passive sensors, and
> report how much a static, passive-driven policy achieves on each. A sequential
> reinforcement-learning policy is worth building only to the extent that it closes the remaining gap
> to the oracle on the same battery, on that mission, using inputs the spacecraft can actually compute.
