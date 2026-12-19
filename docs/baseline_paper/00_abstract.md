# 0. Title, Abstract, Keywords

## Title

*Toward Autonomous Earth Observation: Passive-Guided Gating of Active Sensors Under a Limited Power
Budget* (used in the paper). The title leads with the purpose, autonomous Earth observation, and then
names the problem: a passive sensor deciding when an active sensor operates, under a power limit.
Mission names are left to the abstract and keywords. Shorter variants with the same framing:
*Passive-Guided Gating of Active Sensors for Autonomous Earth Observation Under Limited Power*, or
*Imager-Guided Prioritization of Satellite Radar Observations Under a Battery Budget*.

## Abstract

The abstract follows the order of the FURI proposal and poster introductions: why the problem
matters, what earlier work did, the gap it leaves, the purpose, the research question stated
outright, the method, the results, and the assumptions the results rest on.

Spaceborne cloud and precipitation radars measure the vertical structure of storms that passive
imagers can only infer, but a radar is usually the most power-hungry instrument on its spacecraft. On
a small, battery-limited platform it can run for only part of each orbit, so the choice of minutes
decides what it observes. Dynamic-targeting studies have shown that an onboard planner can point a
steerable radar at storms found by a lookahead radiometer, and that planners trained by imitation or
reinforcement learning beat hand-written heuristics. Those studies, however, credit the radar with
rain outside its footprint and recharge its battery at every step, although more than a third of
each orbit is spent in shadow; we know of no benchmark for a fixed radar that can only be switched on
or off. This paper builds that benchmark, and the static baseline that an onboard learning policy
would have to beat, around one research question: with a battery that allows about 11 radar minutes
per 92-minute orbit, what share of the minutes with at least 1 mm/h of precipitation in the radar's
footprint can a gate that sees only the co-located visible/infrared imager catch, and how do the
orbit and the footprint change that share? We generate three datasets of 352,800 one-minute
decisions along the real ground tracks of EarthCARE (nadir radar, sun-synchronous orbit), TRMM and
FY-3G (scanning radars, 35° and 50° orbits) over eight months of the 7 km GEOS-5 Nature Run, and
compare eight gates, from random gating to a label oracle, by leave-one-month-out evaluation. On
EarthCARE, gradient boosting catches 50.0 ± 2.4% of rainy minutes (AUC 0.897), four times random
gating's 12.3%, against 90.7% for the oracle. On TRMM and FY-3G, where rain fills 42–44% of minutes,
it catches 26.1% and 25.8% against oracles of 30.5% and 29.9%: the footprint and the battery, not
the classifier, limit the gain. Scoring EarthCARE against rain anywhere in the imager's swath would
double the positive class and inflate precision from 56% to 84%. Thermal-infrared-like inputs,
available at night, keep 90–95% of the capture, and gates move between the two scanning radars with
under 0.7 points of change. The results assume an onboard link from imager to radar and
minute-by-minute switching, which these missions lack; under those assumptions they set the bar for a
reinforcement-learning policy on the same battery.

Sources: capture, AUC and oracle values from the main results table (seasonal leave-one-month-out); label
inflation from the label-geometry table; 90–95% is Tier B's retention of day/night-switched capture
(EarthCARE 90%, TRMM 94%, FY-3G 95%); 0.7 points is the largest gradient-boosting transfer change
between TRMM and FY-3G (0.6 seasonal, 0.65 chronological). The abstract is about 360 words, above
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
