# Enriched track-wise feature set (EarthCARE)

This document describes the dataset-preparation output
`missions/earthcare/data/EarthCare_trackwise_decisions.parquet`, built as described in
[`EarthCare_trackwise_method.md`](./EarthCare_trackwise_method.md). It does not build or train
the reinforcement-learning agent. Each row represents one one-minute CPR decision
opportunity. The dataset has 352,800 rows × 40 columns, with decision IDs 0 to 352,799 and
no gaps. All task artifacts are aligned by the `decision` key; no row-position alignment is
used.

## Scientific framing

The cloud and radiation columns are GEOS-5 Nature Run model diagnostics named
after physical cloud variables. They are not simulated EarthCARE retrievals.
No instrument forward model or retrieval chain has been applied. They should be
treated as idealized proxies for the information available to a future policy,
not as measurement-equivalent products.

## Feature tiers

The complete machine-readable registry is [`missions/earthcare/column_registry.yaml`](../missions/earthcare/column_registry.yaml).

| Tier | Meaning | Columns |
|---|---|---|
| `always` | Candidate context available at every decision | `cldtot_mean`, `cldtmp_mean`, `tautot_mean`, `tautot_max`, `lwtup_mean`, `lwtup_fore`, `solar_hour`, `lat`, `sin_lon`, `cos_lon`, `land_frac_nadir`, `ocean_frac_nadir` |
| `cpr_conditional` | Stored diagnostics available to a future agent only after a previous CPR action reveals them | `tauhgh_mean`, `taulow_mean`, `cldhgh_mean`, `cldmid_mean`, `cldlow_mean` |
| `target` | Radar/truth quantities used for scoring or analysis, never ordinary agent inputs | all `prectot`, `preccon`, `iwp`, and `lwp` swath/nadir columns |
| `metadata` | IDs, timestamps, raw geometry, cell counts, and validity flags | `decision`, `field`, `g5_step`, `time`, raw `lon`, `n_swath_cells`, `n_nadir_cells`, and the eight `*_valid` flags |

The conditional diagnostics are not called “non-mission-retrievable.” They are
simply not available from MSI and are excluded from the always-available
observation set. They remain idealized conditional information for the future
RL simulation. ATLID could in principle provide some of them, but ATLID draws
310 W versus CPR's 308 W, so this project does not treat ATLID as an always-on
context sensor.

The baselines encode `solar_hour` as its sine and cosine (`sin_sh`, `cos_sh`, computed at load
time), since it is cyclic; the parquet stores the raw hour.

`tautot_mean` and `tautot_max` are marked daylight-only because realistic MSI
optical-depth retrievals require daylight. In addition, MSI optical thickness
would describe the topmost observed cloud, while model TAUTOT is a column total;
the two diverge in multilayer scenes.

## `lwtup_fore`: forward-region proxy

The construction is:

```text
lwtup_fore = lwtup_mean.shift(-1) where g5_step.shift(-1) == g5_step
```

Decisions are consecutive (no gaps), so the next row is always the next minute.

It is a geometric forward-region proxy for BBR: the next decision samples a
region that the fore view may observe ahead of the spacecraft. It is not a true
BBR retrieval or footprint. It uses the next decision's MSI-swath-style GEOS-5
mean, restricted to the same G5NR weather step, whereas a real BBR fore view has
different footprint geometry and approximately 10 km resolution. The same-step
guard prevents the feature from silently crossing a weather-model update.

341,040 values are finite and 11,760 are NaN: exactly one per G5NR weather
step, the last minute before the snapshot changes (including the final row).
`lwtup_mean` itself is never missing.

## Missing-target hygiene

The eight validity flags distinguish missing or corrupt targets from legitimate
zeros. In this dataset every target is finite and valid:

| Target | NaNs | Finite corrupt values | Legitimate zeros |
|---|---:|---:|---:|
| `prectot_swath` | 0 | 0 | 4,821 |
| `prectot_nadir` | 0 | 0 | 8,654 |
| `preccon_swath` | 0 | 0 | 181,983 |
| `preccon_nadir` | 0 | 0 | 208,151 |
| `iwp_swath` | 0 | 0 | 24,474 |
| `iwp_nadir` | 0 | 0 | 35,556 |
| `lwp_swath` | 0 | 0 | 12,392 |
| `lwp_nadir` | 0 | 0 | 19,053 |

The extractor drops float32 fill/sentinel values (`abs(value) >= 1e6`) before
averaging, and the enrichment applies the same rule to the targets, marking any
hit invalid and setting it to NaN; none remained. A separate physical-range audit
(precipitation 0–0.1 kg m⁻² s⁻¹, cloud fractions 0–1, and so on) found no
out-of-range value in any column. It did find, before the final rebuild, 3
decisions with corrupted precipitation (652–60,030 kg m⁻² s⁻¹) from one bad
server response; that extraction block was re-downloaded
([`EarthCare_trackwise_method.md`](./EarthCare_trackwise_method.md) §4.5).
No imputation occurred.
The flags still matter for code that reuses this pipeline: `target > threshold`
evaluates NaN as `False` in ordinary boolean code, silently turning missing truth
into an apparent negative unless the validity flag is checked first.

The only missing feature values are `cldtmp_mean` (17,425 rows, 4.9%: G5NR
reports no cloud-top temperature anywhere in the swath; median optical depth 0,
none rainy) and `lwtup_fore` (11,760 rows, above).

## Land and water fractions

The static source is the one-time cached G5NR
`const_2d_asm_Nx` collection. No time-varying weather field was downloaded and
no weather re-extraction was performed. The fetched axes are exactly 2,881
latitudes from -90 to 90 and 5,760 longitudes from -180 to 179.9375 degrees.

The four source fractions form an exclusive partition to float32 precision:
minimum 0.9992626, maximum 1.0007544, mean 0.9996681, and no cells exceeded an
absolute partition error of 0.01. The data show that `frland` excludes land
ice: over Antarctica, `frland + frocean + frlake` averages 0.3811, while adding
`frlandice` gives 0.9996; Greenland gives 0.5820 versus 0.9997. Therefore:

```text
land = frland + frlandice
water = frocean + frlake
```

The feature calculation uses the extractor's own TLE-set nadir propagation
(`extract_trackwise.nadir`), with all 60 one-second samples per decision.
Both output fractions are continuous values in [0, 1]. The land-fraction mean
is 0.3387 and the water-fraction mean is 0.6610; the mean sum is 0.9997. The
distribution is strongly bimodal: 207,941 decisions are in the [0, 0.1) bin
and 94,822 in [0.9, 1.0], with 17.11% mixed-surface decisions, defined as
`0.05 < land_frac_nadir < 0.95`. Because each decision averages 60 one-second
nadir samples over a long along-track segment, these are not necessarily
individual shoreline grid cells. The orbit-sampled mean land fraction is
0.3387. This is plausible for a near-polar ground track, but it is not
directly comparable to an area-weighted global land fraction because the orbit
does not sample Earth uniformly by surface area.

## Cyclic longitude

The raw longitude is retained as metadata. The always-available cyclic features
are:

```text
sin_lon = sin(lon * pi / 180)
cos_lon = cos(lon * pi / 180)
```

They remove the artificial distance between -179 and +179 degrees. Both values
remain within [-1, 1], and the maximum error in `sin_lon² + cos_lon² = 1` is
2.22e-16. Geographic position features carry memorization risk, so a future
evaluation should include held-out longitude sectors and a geometry-only
ablation.

## Autocorrelation diagnostic

Decisions are consecutive, so every pair of rows `k` apart is `k` minutes apart.

| Variable | k=1 (pairs) | k=2 (pairs) | k=3 (pairs) | k=5 (pairs) | k=10 (pairs) | k=30 (pairs) |
|---|---:|---:|---:|---:|---:|---:|
| `preccon_nadir` | 0.1145 (352,799) | 0.0509 (352,798) | 0.0401 (352,797) | 0.0297 (352,795) | -0.0041 (352,790) | -0.0166 (352,770) |
| `prectot_nadir` | 0.1059 (352,799) | 0.0255 (352,798) | 0.0189 (352,797) | 0.0165 (352,795) | 0.0037 (352,790) | -0.0113 (352,770) |
| `tautot_mean` | 0.6388 (352,799) | 0.3813 (352,798) | 0.2371 (352,797) | 0.0656 (352,795) | -0.0427 (352,790) | -0.0366 (352,770) |

The precipitation series fall below 1/e by the first lag, showing weak
precipitation persistence at one-minute spacing (the nadir point moves about
440 km per minute on EarthCARE). `tautot_mean` crosses the 1/e level between lags 2 and 3;
`cldtot_mean` behaves the same (lag-1 0.651) and `lwtup_mean` persists longest
(lag-1 0.838, below 1/e after 6 minutes). This does not prove every sequential
feature is useless; it does show that carrying a precipitation observation
forward at this cadence is likely stale. A 10-second cadence is only a possible
future experiment and was not tested; it would require re-extraction.

## For the RL phase — not implemented in dataset preparation

The following are design requirements for a future environment, not behavior
baked into this parquet:

- CPR information revealed by action `t` may affect observations at `t+1` or
  later, never the decision or score at `t`.
- Every conditional feature needs its value, age, and availability mask. Age
  should be bounded through a decay such as `exp(-age/tau)` or
  `1/(1+age)`; raw unbounded age should not be fed to the agent.
- Availability must be generated during rollout from the agent's own CPR
  actions. Never bake a label-dependent availability mask into the parquet.
- Targets are never observation features.
- A fire-never versus fire-always rollout is a useful bounding experiment before
  implementing conditional-memory channels.

## Limitations

GEOS-5 diagnostics are proxies rather than EarthCARE retrievals; no forward model was
applied. `lwtup_fore` approximates BBR forward geometry but is not a BBR
footprint. Precipitation persistence is weak at one-minute spacing. Realistic
MSI optical-depth retrievals are daylight-limited. EarthCARE samples only about
14:00 and 02:00 local time, so every statistic here is conditional on those
times. Same-minute decision-time causality is not resolved by dataset
preparation and must be enforced by the RL environment. Orbit geometry comes
from the historical TLE set in `missions/earthcare/tle/`; a different orbit
source would require a new geometry calculation.
