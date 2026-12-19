# 4. Label Geometry: Scoring Against the Radar's Own Footprint

## 4.1 The question

A gating policy must be scored on what the radar could actually measure. The passive sensor almost
always sees a wider area than the radar, so scoring against "precipitation anywhere the passive sensor
sees" rewards the policy for minutes the radar would have missed. How large is that error, and how
does it depend on the radar's geometry?

| mission | radar footprint | passive swath | footprint / swath width |
|---|---|---|---|
| EarthCARE | CPR nadir line (one ~7 km model cell wide) | MSI, 150 km | ~5% |
| TRMM | PR scanned swath, 247 km | VIRS, 833 km | ~30% |
| FY-3G | PMR scanned swath, 303 km | MERSI-RM, 1000 km | ~30% |

The effect should be largest for EarthCARE. For the scanning radars the radar sees a large part of
the passive swath, but a swath-scored policy is still rewarded for precipitation outside it.

## 4.2 Definitions

- **Nadir label:** `prectot_nadir` = maximum precipitation rate over model cells under the 60
  one-second sub-satellite points of the decision.
- **Swath label:** `prectot_swath` = maximum precipitation rate over model cells inside the 150 km
  MSI swath for the same decision.
- **Threshold:** 1 mm/hr = 2.78 × 10⁻⁴ kg m⁻² s⁻¹ (model units are kg m⁻² s⁻¹; × 3600 → mm/hr).
- Because the swath cells are a superset of the nadir cells, swath ≥ nadir always.

## 4.3 EarthCARE results

From the EarthCARE dataset (352,800 decisions, all finite):

| target at ≥ 1 mm/hr | positive rate |
|---|---|
| `prectot_nadir` | **13.65%** |
| `prectot_swath` | **29.99%** |
| `preccon_nadir` (convective) | 1.16% |
| `preccon_swath` (convective) | 5.04% |

- Swath labelling inflates the total-precipitation positive class by **2.2×** and the convective
  positive class by **4.3×**.
- **54.5%** of swath-positive decisions have nadir precipitation below 1 mm/hr: more than half of
  the "positives" a swath-scored policy is rewarded for are minutes the radar could not have
  measured.
- No decision is nadir-positive but swath-negative (as expected from the superset geometry).
- Mean rate: nadir 3.0 × 10⁻⁴, swath 1.15 × 10⁻³ kg m⁻² s⁻¹ (3.8× higher).
- The gap widens with the threshold: nadir positives are 74% of swath positives at 0.1 mm/hr, 46%
  at 1 mm/hr, and 26% at 10 mm/hr (`../EarthCare_trackwise_method.md` §4.2).

## 4.4 TRMM and FY-3G

The same comparison for the scanning radars: label = maximum over cells in the PR or PMR swath vs.
maximum over cells in the VIRS or MERSI-RM swath, with the nadir line as a third geometry.

**TRMM** (352,800 decisions, `missions/trmm/data/enrich_report.json`, E4 in
`missions/trmm/results/e4_label_geometry.csv`): positive rates at ≥ 1 mm/hr are 41.6% in the PR swath,
63.9% in the VIRS swath and 14.9% on the nadir line, so swath labelling inflates the class **1.54×**
against EarthCARE's 2.2×. For the gradient-boosting gate trained on the PR-swath label, scoring
against the VIRS swath raises precision from 84.4% to 97.5% and lowers capture from 25.6% to
19.2% on the 11-minute battery (§5.3); ranking barely moves (AUC 0.849 vs. 0.894). The direction is the same as on EarthCARE, the size
smaller, because the PR scans 30% of the VIRS swath instead of one model cell.

**FY-3G** (352,800 decisions, `missions/fy3g/data/enrich_report.json`, E4 in
`missions/fy3g/results/e4_label_geometry.csv`): 44.1% in the PMR swath, 66.4% in the MERSI-RM swath and
16.2% on the nadir line, an inflation of **1.51×**, as expected from a radar that also scans ~30% of
its imager's swath. For the gradient-boosting gate trained on the PMR-swath label, scoring against the
MERSI-RM swath raises precision from 84.1% to 96.7% and lowers capture from 25.8% to 19.8% on the
11-minute battery (AUC 0.845 vs. 0.877). The two scanning radars agree to within 0.03× in inflation,
so the effect is set by the footprint-to-swath ratio, not by the orbit.

## 4.5 Effect on policy evaluation (E4, EarthCARE)

LightGBM on Tier A, time-blocked test (Nov 2005 – Jan 2006), on the 11-minute battery:

**Total precipitation (`prectot`)**, capture / precision / AUC:

| trained on ↓ / scored on → | nadir (what the radar measures) | swath |
|---|---|---|
| **nadir** | **48.9% / 52.1% / 0.893** | 34.7% / 80.8% / 0.897 |
| **swath** | 48.0% / 51.0% / 0.890 | 35.0% / 81.1% / 0.899 |

**Convective precipitation (`preccon`)**, same layout:

| trained on ↓ / scored on → | nadir | swath |
|---|---|---|
| **nadir** | **87.0% / 8.3% / 0.957** | 83.9% / 35.3% / 0.962 |
| **swath** | 87.9% / 8.4% / 0.959 | 85.0% / 35.8% / 0.965 |

Test-block positive rates: total 12.8% (nadir) vs. 27.9% (swath); convective 1.2% vs. 5.2%.
54.2% of swath-rainy minutes and **77.3% of swath-convective minutes** have nothing at nadir.

Results:

- **Ranking barely depends on the label.** AUC is 0.89–0.90 in all four cells, and a policy trained
  on swath rain loses only 0.9 points of nadir capture against one trained on nadir rain. The
  passive features point to the same scenes either way.
- **The reported capture depends a lot on the label.** On the same battery, scoring on the swath
  label gives about 35% instead of 49%, because swath rain is 2.2× more common, so the same radar
  minutes cover a smaller share of it. A swath-scored study would report a different, and not comparable,
  number from the one the radar would deliver. The headline numbers must use the radar's own
  footprint.
- **What the swath label does inflate is precision.** On the 11-minute battery, 80.8% of
  radar-on minutes contain swath rain but only 52.1% contain rain the radar can measure. A
  swath-scored study would claim the radar finds something worth measuring on four fifths of its
  on-time; in fact it does so on about half.
- **The effect is larger for convective precipitation.** The swath label inflates the convective
  positive class 4.4× and its precision 4.3× (35.3% vs. 8.3%). Capture is high in every cell
  (84–88%), because convective minutes are rare (1.2–5.2%) and the battery can cover most of them. Ranking stays excellent either way (AUC 0.957–0.965).

## 4.6 Connection to the earlier clustering design

The same error appeared at a larger scale in the storm-object design: a pass grazing one corner of a
merged object was credited with up to 39× more area than it could image
([`../clustering_method.md`](../clustering_method.md) §3.3). The track-wise nadir label removes both
problems by scoring only the cells the radar could have sampled.

## 4.7 Why this matters beyond this project (discussion paragraph)

Any targeting study for a nadir active sensor (radar or lidar) that uses imager-scale or gridded
truth will overstate how often there is something to measure: on EarthCARE, 2.2× more rainy
minutes and a precision of 81% instead of 52% on the 11-minute battery, and for convective precipitation 4.4×
more minutes and a precision of 35% instead of 8%. Capture on a fixed battery moves the other way
for total precipitation (35% vs. 49%), so swath-scored and footprint-scored numbers are not
comparable in either direction. The fix is cheap — compute the label from the instrument footprint — and the
dataset ships both labels so the effect can be reproduced.

---

### Reproduction snippet

```python
import pandas as pd
df = pd.read_parquet("missions/earthcare/data/EarthCare_trackwise_decisions.parquet")
thr = 1 / 3600  # 1 mm/hr in kg m-2 s-1
for c in ["prectot_nadir", "prectot_swath", "preccon_nadir", "preccon_swath"]:
    v = df[c].dropna()
    print(c, len(v), round((v >= thr).mean(), 4))
m = df.prectot_nadir.notna() & df.prectot_swath.notna()
n = (df.prectot_nadir >= thr)[m]
s = (df.prectot_swath >= thr)[m]
print("swath-pos & nadir-neg / swath-pos:", round((s & ~n).sum() / s.sum(), 4))
```
