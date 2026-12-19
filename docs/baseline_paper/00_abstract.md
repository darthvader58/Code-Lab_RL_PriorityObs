# 0. Title, Abstract, Keywords

## Title

*Towards Autonomous Earth Science Observations: Passive-Guided Gating Benchmarks for Active Sensors
Under a Limited Power Budget* (used in the paper). The title leads with the purpose, autonomous Earth
science observations, then names the contribution, benchmarks for a passive sensor deciding when an
active sensor operates, and the constraint, a limited power budget.
Mission names are left to the abstract and keywords. Shorter variants with the same framing:
*Passive-Guided Gating of Active Sensors for Autonomous Earth Observation Under Limited Power*, or
*Imager-Guided Prioritization of Satellite Radar Observations Under a Battery Budget*.

## Abstract

The abstract follows the order of the FURI proposal and poster introductions: the purpose, why the
problem matters, what earlier work did, the gap it leaves, the aim of the paper, the research question
stated outright, the method, the results, and the assumptions the results rest on.

Autonomous Earth-observing satellites will need to decide on board which observations to acquire as
the scene below them changes. The decision matters most for active sensors such as cloud and
precipitation radars, which measure vertical structure that passive imagers can only infer but
typically have the highest power demand on board: with a limited battery, such a radar can operate
for only part of each orbit, while a co-located passive imager observes the scene continuously at low
power. Studies of dynamic targeting have shown that an onboard planner can direct a steerable radar
toward storms detected by a forward-looking radiometer, and that planners trained by imitation or
reinforcement learning outperform rule-based heuristics. These studies, however, score the radar
against precipitation outside its footprint and recharge the battery at every step, although on
average more than a third of each orbit is spent in Earth's shadow; to our knowledge, no benchmark exists for a
fixed radar that can only be switched on or off. This paper establishes that benchmark and the static
baselines that a learned onboard policy must exceed. Its research question is: with a battery that
sustains about 11 radar minutes per 92-minute orbit, what fraction of the minutes with at least
1 mm/h of precipitation in the radar footprint can a policy that observes only the co-located
imager capture, and how do the orbit and the footprint affect that fraction? We construct three
datasets of 352,800 one-minute decisions along ground tracks from historical orbital elements of
EarthCARE (nadir cloud radar, sun-synchronous orbit), TRMM and FY-3G (scanning precipitation radars,
35° and 50° inclination), sampled from eight months of the 7 km GEOS-5 Nature Run, and
evaluate eight policies, from random gating to a label oracle, with leave-one-month-out
cross-validation. On EarthCARE, gradient boosting captures 50.0 ± 2.4% of precipitating
minutes (AUC 0.897), against 12.3% for random gating and 90.7% for the oracle. On TRMM and FY-3G,
where precipitation is present in 42–44% of minutes, it captures 26.1% and 25.8%, against oracle
values of 30.5% and 29.9%; there, the ratio of precipitating to powered minutes, not classifier
skill, limits performance. Scoring EarthCARE against the full imager swath would double the positive
class and raise apparent precision from 56% to 84%. Inputs limited to thermal-infrared quantities,
which remain available at night, retain 90–95% of the capture, and gradient-boosting policies
transfer between the two scanning radars with changes below 0.7 percentage points. These results
assume an onboard data path from imager to radar and minute-scale switching, which the three missions
lack; under those assumptions, they define the baseline for reinforcement-learning policies operating
under the same energy constraint.

Sources: capture, AUC and oracle values from the main results table (seasonal leave-one-month-out); label
inflation from the label-geometry table; 90–95% is Tier B's retention of day/night-switched capture
(EarthCARE 90%, TRMM 94%, FY-3G 95%); 0.7 points is the largest gradient-boosting transfer change
between TRMM and FY-3G (0.6 seasonal, 0.65 chronological). The abstract is about 430 words, above
the 150–250 words IEEE journals ask for; for such a venue, shorten the method and results sentences
first and keep the gap, purpose and research question.

## Keywords

onboard autonomy; autonomous observation prioritization; dynamic targeting; satellite radar; active and passive remote sensing; EarthCARE; TRMM; FY-3G; energy-limited operation;
precipitation; observing system simulation; benchmark dataset; machine learning

## Plain-language summary (needed for AGU/EGU-style venues; ~110 words)

Satellites will increasingly need to decide for themselves which observations matter most. Weather
radars on satellites see inside storms, but they use a lot of power, and future satellites may only
be able to turn their radar on part of the time. We built datasets for three real satellites
that carry both a radar and passive sensors, asking minute by minute whether turning the radar on
would have caught precipitation, using only what the passive sensors could see. Each satellite is
studied separately, because each sees the Earth at different times of day, with a different radar
footprint, and over a different range of latitudes. We report how much better than chance simple
models do on each, how much survives with inputs a small onboard computer can handle, and how the
three satellites differ.
