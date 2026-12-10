# 2. Related Work

Target length in the paper: 1.5–2 pages. This section doubles as the condensed review. Every
citation key refers to `09_references.md`; verify each one before use.

## 2.1 Ground-planned vs. onboard-planned observation

Traditional Earth-observation scheduling happens on the ground: requests are planned, uplinked,
and executed open-loop. Onboard planning moves the decision to the spacecraft so it can react to
what it sees. The canonical example is the Autonomous Sciencecraft Experiment on EO-1, which used
onboard event detection and the CASPER planner to retask the spacecraft [chien2005eo1].

**Point to make:** the decision in this paper must be onboard. With a one-minute cadence and
precipitation decorrelating within about a minute at nadir (Section 3), a ground loop is far too
slow.

## 2.2 Dynamic targeting with a lookahead sensor

JPL's Dynamic Targeting (DT) uses a lookahead sensor to image the scene ahead of the spacecraft,
analyses it onboard, and retargets a primary instrument within the same overflight
[chien2023dt, breitfeld2024isairas]. Scenarios include cloud avoidance (MODIS) and storm hunting
(precipitation). Learning-based DT policies — imitation and reinforcement learning trained
against a dynamic-programming expert — outperform the best heuristic by 10.0% and 13.7% on average
[breitfeld2025learning]. DT has been demonstrated in flight on the CogniSAT-6 smallsat
[dt2025cognisat6].

The closest work to ours is inside this programme. SMICES [swope2021smices] is a JPL mission concept
in which a radiometer looks ahead and a steerable radar, power-limited to 20% of the time, measures the storms it
finds. The simulations built on it give the radar a battery: in [candela2022dt] each 2-second
measurement costs 5% of the charge and each step returns 1%, values chosen to produce that 20%. The learned policies
of [breitfeld2025learning] see the state of charge and plan with it.

**Point to make:** an onboard policy that switches a power-limited radar from passive measurements,
and RL for that task, are *not* new, and the paper must say so. What this paper adds is in
Section 2.6: real mission orbits and radar footprints, a fixed radar that cannot be steered, a
battery that stops charging in eclipse, and a comparison across missions.

## 2.3 Onboard machine learning hardware

Onboard neural-network inference has flown: Φ-sat-1 ran a cloud-detection CNN on an Intel Movidius
Myriad 2 [giuffrida2022phisat], and CogniSAT-6 ran the DT pipeline onboard [dt2025cognisat6].
Radiation-hardened flight processors (LEON-class) are much slower but still execute small models
easily at low decision rates.

**Point to make:** the cost of the *policy* is negligible; the cost of the *features* (onboard cloud
retrievals) is the real constraint. This motivates the feature tiers in Section 6.

## 2.4 Spaceborne radars and their passive companions

Two families of spaceborne radar matter here.

- **Nadir profiling radars.** CloudSat [stephens2002cloudsat] and EarthCARE
  [illingworth2015earthcare] carry nadir-only cloud radars whose footprint is a narrow line inside the
  much wider imager swath. On EarthCARE the companion is the visible/infrared MSI.
- **Scanning precipitation radars.** TRMM's Precipitation Radar [kummerow1998trmm] and FY-3G's Ku/Ka
  Precipitation Measurement Radar [yang2025fy3g] scan across track over 247 and 303 km swaths. TRMM paired the PR with a visible/infrared
  scanner (VIRS) and a microwave imager (TMI); FY-3G likewise pairs the PMR with a visible/infrared
  imager (MERSI-RM) and a microwave imager (MWRI-RM) [chen2024fy3g]. Both fly precessing,
  non-sun-synchronous orbits (35° and 50°) that sample all local times.

Small radar platforms such as RainCube [peral2019raincube] and the planned INCUS constellation of
three small satellites with RainCube-heritage scanning Ka-band radars [tanelli2023incus] make
power-limited radar operation a realistic design question. RainCube ran its radar one orbit in four to
recharge between passes, and CloudSat ran its radar only in sunlight after a 2011 battery failure
[cloudsat_battery]: the limit we model has been met in flight.

**Points to make:** (1) studies that score targeting policies against gridded or imager-scale truth
implicitly assume the instrument sees the whole scene; for a nadir radar it does not (Section 4).
(2) Microwave imagers already observe precipitation, so with microwave context the radar's
value would be its added detail, not detection; this paper uses visible/infrared context on every
mission and leaves that case to future work (Section 8).

## 2.5 Simulation testbeds

Observing-system simulation experiments (OSSEs) using nature runs are the standard way to evaluate
observing strategies before a mission exists. The GEOS-5 Nature Run (G5NR) provides 7 km, 30-minute
global fields for two years [gelaro2015g5nr]; it reproduces extremes and the diurnal cycle of land
precipitation well, but has a documented split-ITCZ bias. Mission-architecture tools such as TAT-C
[lemoigne2017tatc] model instrument geometry on such fields.

## 2.6 Positioning table (put this table in the paper)

| | DT and SMICES (JPL) | This work |
|---|---|---|
| Decision | where to point the instrument, and when to spend energy on it | whether a fixed radar fires (on/off) |
| Constraint | energy (5% per measurement, 1% back every step), slewing, pointing | energy (5% per radar minute, 1% back per **sunlit** minute, nothing in eclipse) |
| Information source | separate lookahead sensor, 60–90 s lead | co-located visible/infrared imager, ~simultaneous with the radar (EarthCARE, TRMM, FY-3G) |
| Truth | scene-scale value (cloud-free area, storm class) | precipitation in the radar's own footprint (nadir line or scanned swath) |
| Hidden information | none | radar-only features revealed after firing (future work) |
| Platform | one simulated satellite; DT flown on CogniSAT-6 | EarthCARE, TRMM, FY-3G geometry + G5NR (simulated); three separate cases |
| Learner | heuristics, DP expert → IL / RL | static baselines (this paper) → RL (next paper) |

## 2.7 Gap statement (closing sentence of the section)

> Energy-limited, autonomous radar targeting has been studied for a steerable radar with a lookahead
> sensor. To our knowledge, no published benchmark evaluates it for a fixed radar from co-located
> passive context, on an eclipse-aware battery, scored against the radar's own footprint, compares it across
> missions with different orbits, radar geometries, and passive sensors, or reports how much of that
> skill survives with features cheap enough to compute onboard.

Re-run the literature search right before submission to make sure this statement still holds.
