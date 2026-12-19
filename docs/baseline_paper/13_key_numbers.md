# 13. Key Numbers and Where They Come From

**Evaluation scope.** Seasonal leave-one-month-out is the primary seasonal robustness evaluation
for EarthCARE, TRMM and FY-3G, separately. See [07_experiments.md](07_experiments.md) for the common fold
protocol and [16_seasonal_results.md](16_seasonal_results.md) for generated monthly results.
The legacy figures and numbers below describe the **Chronological future-season stress test**
(June–September training, October calibration, November–January testing including the partial
February tail), except explicitly labeled legacy E2 LOMO results. A fixed later-season test does
not establish all-season reliability.


Every number used in the paper, with its source. Update this file whenever a dataset is
regenerated.

**Status (18 Oct 2026):** EarthCARE is complete. Every EarthCARE number below comes from the
season-aligned extraction, dataset SHA-256 `9fe09a93c8b0640f73f23d8422f869573ca172c90c242a4536fdd08a3eb82424`
(`missions/earthcare/data/enrich_report.json`), and the baseline run in
`missions/earthcare/results/` (`run_meta.json` records the same hash). The earlier extraction
(351,639 rows, time-shifted weather) is deleted and none of its numbers are used. TRMM numbers are
in the cross-mission section (E12); FY-3G (extracted December 2026) has its own section below and
appears in E12.

## Missions (fixed facts)

| quantity | EarthCARE | TRMM | FY-3G | source |
|---|---|---|---|---|
| NORAD ID | 59908 | 25063 | 56232 | celestrak_satcat (checked Oct 2026) |
| international ID | 2024-101A | 1997-074A | 2023-055A | same |
| launch / end | 2024-05-28 / operating | 1997-11-27 / re-entered 2015-06-16 | 2023-04-16 / operating | same |
| inclination | ~97° (sun-synchronous) | ~35° | 49.99° | same; FY-3G from its TLE set |
| orbit window used | 2025-06-01 → 2026-02-01 15:00 UTC | 2005-06-01 → 2006-02-01 15:00 UTC | 2025-06-01 → 2026-02-01 15:00 UTC | `03_dataset.md` |
| TLE set requested | 2025-05-25 → 2026-02-08 | 2005-05-25 → 2006-02-08 | 2025-05-25 → 2026-02-08 | CelesTrak special request |
| local-time nodes | 13:56–13:57 / 01:56–01:57 | all local times | all local times | equator crossings of the nadir track over the window (EarthCARE) |
| radar swath | nadir only | 247 km (PR, post-boost) | 303 km (PMR, Ku/Ka) | trmm_instruments (verified), yang2025fy3g |
| passive swath | MSI 150 km | VIRS 833 km | MERSI-RM 1000 km | trmm_instruments (verified), chen2024fy3g |
| altitude in window | ~394 km | 398.5–400.6 km | 403–411 km (nominal 407) | TLE sets; yang2025fy3g |
| TLE epochs / largest gap | 593 distinct epochs (618 element sets) / 2 d 13.7 h | 380 (397 element sets) / 3 d 0 h 23 min | 858 element sets at 823 distinct epochs / 7 d 23 h 37 min (across an orbit raise) | TLE sets |
| decisions per dataset | 352,800 | 352,800 | 352,800 | 11,760 G5NR steps × 30 |

## EarthCARE dataset

| quantity | value | source |
|---|---|---|
| decisions (rows) × columns | 352,800 × 40, decisions 0–352,799, no gaps | `enrich_report.json` |
| period (G5NR time) | 2005-06-01 15:00 – 2006-02-01 15:00 UTC (steps 803–12,562) | same |
| orbit time (`time` column) | 2025-06-01 15:00 – 2026-02-01 14:59 UTC | parquet |
| distinct 30-min weather states | 11,760 | parquet |
| weather offset from satellite time | 0–29 min (mean 14.5) | 803 + decision // 30 |
| TLE set | 618 element sets at 593 distinct epochs, 2025-05-25 – 2026-02-08, largest gap 2 d 13.7 h | `missions/earthcare/tle/sat000059908.txt` |
| model resolution | 0.0625° (~7 km), 30 min | G5NR |
| MSI roll / swath | 5.76° / 150 km | `extract_trackwise.py` |
| footprint centroid to nadir | 36–49 km (1st–99th pct., median 41 km) | recomputed from the TLE-set orbit |
| locations replaced by nadir point (> 100 km off) | 5,818 (1.6%) | `enrich_report.json` |
| nadir samples per decision | 60 (1 s) | `extract_trackwise.py` |
| full-download size avoided | ~10.1 TB (9.2 TiB) | `../EarthCare_trackwise_method.md` §3 |
| extraction time / server errors absorbed | 30.6 h, 59 blocks / 3,071 (all recovered) | extraction log; method §7.6 |
| corrupted server response | 3 decisions (block 13), re-downloaded | method §4.5 |
| physical-range audit | 0 out-of-range values in 19 weather columns | notebook §2 |
| invalid target entries | 0 of 352,800 × 8 | `enrich_report.json` |
| `cldtmp_mean` NaN | 17,425 (4.9%; no cloud top in swath, none rainy) | same |
| `lwtup_fore` finite / NaN | 341,040 / 11,760 (one per weather step) | same |
| orbit-sampled land / water mean | 0.339 / 0.661 | same |
| mixed-surface decisions (0.05–0.95 land) | 17.11% | same |
| minutes within 6 h around 14:00/02:00 local | 82% | notebook §4 |
| CPR / ATLID power | ~300 W / ~310 W | earthcare_eoportal / `../feature_set.md` |

## EarthCARE labels (threshold 1 mm/hr = 1/3600 kg m⁻² s⁻¹; all rows finite)

| quantity | value |
|---|---|
| `prectot_nadir` positive rate | 13.65% (whole dataset); 12.76% in the Nov–Jan test block |
| `prectot_swath` positive rate | 29.99% (whole dataset); 27.85% in the test block |
| `preccon_nadir` positive rate | 1.16% |
| `preccon_swath` positive rate | 5.04% |
| swath-label inflation, `prectot` / `preccon` | 2.2× / 4.3× |
| swath-positive but nadir-negative, share of swath positives | 54.5% (54.2% in the test block) |
| nadir-positive but swath-negative | 0 |
| mean `prectot` nadir / swath | 3.01 × 10⁻⁴ / 1.15 × 10⁻³ kg m⁻² s⁻¹ (3.8×) |
| max `prectot` nadir / swath | 247 / 316 mm/hr |
| median-split `fire` threshold | median of `prectot_nadir` = 2.68 × 10⁻⁵ kg m⁻² s⁻¹ (0.097 mm/hr) |

Reproduce with the snippet in `04_label_finding.md`.

## EarthCARE temporal structure

| variable | lag-1 ACF | e-folding lag |
|---|---|---|
| `prectot_nadir` | 0.106 | 1 decision |
| `preccon_nadir` | 0.114 | 1 decision |
| `tautot_mean` | 0.639 | 3 decisions |
| `cldtot_mean` | 0.651 | 3 decisions |
| `lwtup_mean` | 0.838 | 6 decisions |

## The radar's battery (`baselines/battery.py`, §5.3)

| quantity | value | source |
|---|---|---|
| charge per radar minute / per sunlit minute / in eclipse | −5% / +1% / 0 | candela2022dt; eclipse rule ours |
| orbit length, EarthCARE / TRMM / FY-3G | 92.5 / 92.4 / 92.6 min | orbit tracks; FY-3G from its TLE set |
| mean eclipse per orbit | 35 / 34 / 32 min | same, Sun position |
| radar minutes per orbit the battery sustains | 11.5 / 11.7 / 12.1 | sunlit minutes ÷ 5 |
| sensitivity cases | 18 min (3.2% per radar minute), 23 min (2.5%) | 20% of the whole orbit; RainCube's one orbit in four |
| P6 radar minutes used per orbit, test block: mean / 95th percentile / maximum | EarthCARE 11.1 / 18 / 24; TRMM 11.5 / 18 / 27; FY-3G 11.9 / 18 / 31 | E3 |
| real battery use per eclipse with the radar always on | EarthCARE ~11% (calculated), TRMM 14–16% (measured) | earthcare_eoportal, trmm_power |
| real radar observing time | EarthCARE ~96% of the window: outages of 3.1 d (23–26 Jun 2025) and 6.3 d (22–28 Oct 2025) remove 9.4 of 245 days (upper bound; minute-scale transmitter-off events not counted), i.e. ~89 of 92.5 min per orbit; TRMM every orbit | earthcare_cpr_disclaimer, jaxa_cpr_suspension |
| old 20%-of-month rule, P6 Tier A, chronological test block: most radar minutes in one complete orbit | EarthCARE 33 of 93 (35%), TRMM 40 of 92 (43%), FY-3G 36 of 93 (39%); test duty 19.0% / 20.8% / 20.1% | threshold = 80th percentile of validation scores (recomputed 2026-12-19) |

## Historical EarthCARE chronological future-season stress test (Nov 2005 – Jan 2006; `missions/earthcare/results/`)

Split: train Jun–Sep 2005, validation Oct 2005, test Nov 2005 – Jan 2006 (G5NR time), one weather
step dropped at each boundary. Train / val / test rows: 174,750 / 44,580 / 133,350 (120 dropped).
Tier A = 13 inputs (`cldtot_mean`, `cldtmp_mean`, `tautot_mean`, `tautot_max`, `lwtup_mean`,
`lwtup_fore`, `lat`, `sin_sh`, `cos_sh`, `sin_lon`, `cos_lon`, `land_frac_nadir`, `ocean_frac_nadir`).

| policy (E3) | AUC [95% CI] | AP | capture@11min | capture@18min | capture@23min | mass-capture@11min |
|---|---|---|---|---|---|---|
| P1 random | 0.501 | 0.127 | 12.1% | 18.9% | 24.2% | 12.6% |
| P2 geometry LR | 0.593 [0.589, 0.598] | 0.166 | 16.3% | 25.8% | 32.1% | 18.5% |
| P3 latitude band | 0.629 | 0.179 | 17.3% | 27.0% | 33.1% | 21.4% |
| P4 single threshold | 0.718 [0.715, 0.722] | 0.263 | 28.5% | 41.3% | 50.2% | 39.4% |
| P5 logistic regression | 0.837 [0.834, 0.840] | 0.408 | 43.5% | 59.4% | 68.3% | 55.8% |
| P6 LightGBM | **0.893 [0.891, 0.896]** | **0.544** | **48.9%** | **65.3%** | **74.4%** | **56.0%** |
| P7 MLP 64-64 | 0.889 [0.887, 0.891] | 0.527 | 48.6% | 64.3% | 73.2% | 56.5% |
| P8 oracle | 1.000 | 1.000 | 95.2% | 100% | 100% | 82.2% |

| quantity | value | experiment |
|---|---|---|
| P6 vs. random, 11-minute battery | 4.0× random's capture (48.9% / 12.1%); precision ÷ base rate 4.1× | E3 |
| P6 − P7 paired difference | AUC +0.004 [+0.003, +0.005]; capture@11min +0.4 pts [−0.1, +0.9]; capture@18min +1.0 pts [+0.4, +1.6] | E10 |
| P6 − P5 paired difference | AUC +0.056 [+0.054, +0.059]; capture@11min +5.4 pts [+4.7, +6.1] | E10 |
| random vs. time-blocked split (P5) | AUC 0.833 vs. 0.837 | E1 |
| leave-one-month-out AUC (P5 / P6 / P7) | 0.811 – 0.844 / 0.887 – 0.907 / 0.879 – 0.905 over 8 months | E2 |
| Nov–Jan AUC, trained Jun–Sep vs. on the other 7 months (P5 / P6 / P7) | 0.837 → 0.843 / 0.893 → 0.905 / 0.889 → 0.903 (gain +0.006 / +0.012 / +0.014; descriptive protocol difference; confounded by training size and calibration) | E2, E3 |
| nadir-trained policy, capture@11min on nadir / swath labels | 48.9% / 34.7% | E4 |
| swath-trained policy, capture@11min on nadir / swath labels | 48.0% / 35.0% | E4 |
| precision@11min, nadir-trained, on nadir / swath labels (`prectot`) | 52.1% / 80.8% | E4 |
| convective: test positive rate nadir / swath; swath-positive & nadir-negative | 1.2% / 5.2%; 77.3% | E4 |
| convective: precision@11min on nadir / swath labels; AUC range | 8.3% / 35.3%; 0.957–0.965 | E4 |
| day-only radar, capture@11min, Tier A / A without `tautot` / B / C | 75.9% / 51.5% / 46.1% / 37.4% | E5 |
| night-only radar, capture@11min, A without `tautot` / B / C | 55.3% / 53.3% / 38.3% | E5 |
| switched day/night capture@11min, Tier A; retention vs. Tier A | 40.2%; A−τ 83.7%, B 79.7%, C 53.9% | E5 |
| AUC by region | tropics 0.846, subtropics 0.876, mid-latitudes 0.874, polar 0.940, ocean 0.861, land 0.950, mixed 0.912 | E6 |
| share of minutes the radar is on, by region | tropics 19.0%, polar 3.4% | E6 |
| P6 AUC by label | ≥ 0.1 mm/hr 0.926, ≥ 1 0.893, ≥ 5 0.922, convective ≥ 1 0.957, median split 0.926 | E7 |
| capture@11min, ≥ 5 mm/hr / convective | 68.4% / 87.0% (P6) | E7 |
| policy size | P5 16 params, 3.3 kB; P7 5,249 params, 134 kB; P6 18,300 params (300 trees), 1.05 MB | E9 |
| wall time per decision (Python, laptop CPU) | 0.8–1.3 ms for all learned policies (varies ±0.3 ms between runs) | E9 |
| top permutation importance (AUC drop) | `tautot_max` 0.207, `tautot_mean` 0.091, `lwtup_mean` 0.052, `cldtot_mean` 0.038 | E11 |
| best single-feature AUC | `tautot_mean` 0.834, `tautot_max` 0.812, `cldtot_mean` 0.652, `cldtmp_mean` 0.619 (inv.) | E11 |

## FY-3G (`missions/fy3g/results/`)

Dataset SHA-256 `f673f17da3…29de74` (`missions/fy3g/data/enrich_report.json`), 352,800 decisions × 35
columns; extraction 36.1 h, all 59 blocks complete. Label `prectot_radar` (maximum in the 303 km PMR
swath) ≥ 1 mm/hr. Seasonal = mean over eight held-out months (`seasonal_lomo/e2_summary.csv`);
chronological = Nov–Jan test with 1,000 whole-day bootstrap intervals (`e3_capture_table.csv`,
`e10_bootstrap.csv`).

| quantity | value | source |
|---|---|---|
| base rate: PMR swath / MERSI-RM swath / nadir | 44.1% / 66.4% / 16.2% (swath inflation 1.51×) | enrich report, E4 |
| P6 seasonal: AUC (monthly range) / AP / capture@11min ± SD | 0.861 (0.849–0.874) / 0.816 / 25.8% ± 1.4 | seasonal E2 |
| seasonal capture@11min: random / P5 / P7 / oracle | 12.8% / 23.1% / 25.7% / 29.9% | seasonal E2 |
| P6 seasonal mass-capture@11min (oracle) | 45.7% (24.5%) | seasonal E2 |
| P6 seasonal capture@11min by month: range / summer (Jun–Aug) / Sep–Jan | 24.0–27.9% / 24.0–24.6% / 25.8–27.9%; summer base rate 47.2–47.6% | seasonal E2 |
| P6 whole-day bootstrap 95% interval of monthly capture@11min | half-width ±0.4 (Nov) to ±1.1 (Dec) points | seasonal E10 |
| P6 chronological: AUC / capture@11, 18, 23 min | 0.845 [0.842, 0.848] / 25.8% [25.3, 26.4], 38.2%, 47.1% | E3, E10 |
| chronological oracle capture@11min / base rate in test block | 31.3% / 42.0% | E3, E1 |
| scoring against MERSI-RM swath (P6, chronological): precision / capture | 84.1% → 96.7% / 25.8% → 19.8% | E4 |
| switched day/night capture@11min, seasonal: A / A−τ / B / C | 24.8% / 23.7% / 23.5% / 20.3% | seasonal E5 |
| switched day/night retention vs. Tier A, seasonal: A−τ / B / C | 95.6% / 94.8% / 81.9% | seasonal E5 |
| P6 seasonal by stratum, AUC / capture@11min: land / mixed / ocean | 0.907 / 29.7%; 0.889 / 38.5%; 0.836 / 22.9% | seasonal E6 |
| P6 seasonal by latitude, AUC / capture@11min: tropics / subtropics / 35–50° | 0.863 / 32.1%; 0.871 / 21.7%; 0.849 / 21.8% | seasonal E6 |
| permutation importance (AUC drop, monthly mean): top five | mean optical depth 0.184, cloud fraction 0.054, outgoing longwave 0.048, latitude 0.047, maximum optical depth 0.043 | seasonal E11 |
| random vs. time-blocked split, P5 AUC | 0.796 vs. 0.797 | E1 |

## Cross-mission comparison, EarthCARE, TRMM and FY-3G (`missions/comparison/results/`)

TRMM dataset SHA-256 `fab9c8c7eb…7e9c01` (`missions/trmm/data/enrich_report.json`). Training and
testing restricted to |lat| ≤ 35.21° (TRMM's highest latitude): 138,424 EarthCARE, 352,800 TRMM and
190,089 FY-3G decisions. Adding FY-3G left every EarthCARE and TRMM number unchanged. EarthCARE windows = ±1 h of 01:56 and 13:56 local time.

| quantity | value | source |
|---|---|---|
| base rate, own radar label, chronological test block | EarthCARE 17.7% (nadir), TRMM 41.1% (PR swath), FY-3G 46.9% (PMR swath) | E12 comparison |
| swath / radar-label positive rate | EarthCARE 2.23×, TRMM 1.54×, FY-3G 1.46× | E12 comparison |
| P6 AUC / capture@11min (oracle) | EarthCARE 0.855 / 33.2% (56.7%); TRMM 0.849 / 25.6% (30.9%); FY-3G 0.848 / 23.0% (26.6%) | E12 comparison |
| share of in-band minutes the radar is on (P6) | EarthCARE 10.0%, TRMM 12.5%, FY-3G 12.5%; half of EarthCARE's in-band minutes are in eclipse | E12 comparison |
| Tier B retention, 11-minute battery (P6) | EarthCARE 82.8%, TRMM 77.8%, FY-3G 86.0% | E12 comparison |
| base rate, own radar label, in band, seasonal monthly mean | EarthCARE 17.5%, TRMM 41.6%, FY-3G 47.0% (this is the seasonal counterpart of the chronological 46.9% above, not a discrepancy) | seasonal E12 |
| seasonal, in band: P6 AUC / capture@11min (monthly means) | EarthCARE 0.872 / 36.4%; TRMM 0.868 / 26.1%; FY-3G 0.870 / 23.8% | seasonal E12 |
| transfer loss, capture@11min, EarthCARE → TRMM | P6 1.7 points, P5 1.4 (nadir label, shared features); largest to TRMM in any setting 2.7 | E12 transfer |
| transfer loss, EarthCARE → FY-3G | largest in any setting 1.6 points | E12 transfer |
| transfer between TRMM and FY-3G, shared features | |change| ≤ 0.65 points in every setting (seasonal ≤ 0.6) | E12 transfer |
| largest transfer loss, any of the six directions | 3.8 points chronological, 4.8 seasonal mean (FY-3G → EarthCARE, P5, own radar labels) | E12 transfer |
| TRMM capture@11min in EarthCARE windows vs. other hours | P6 26.1% vs. 25.5%, gap 0.6 [−1.6, 2.7] points (radar label); −1.8 to +0.6 for every model and label, all intervals include zero; seasonal P6 mean gap −0.4, both signs across months | E12 local time |
| FY-3G capture@11min in EarthCARE windows vs. other hours | P6 20.7% vs. 23.5%, gap −2.8 [−5.1, −0.6] points (radar label); −2.8 to −1.6 for every model and label, 1 of 4 intervals excludes zero; seasonal mean gap P5 −1.7, P6 −1.4, P7 −2.3 (negative in 7, 6, 8 of 8 months) | E12 local time |
| EarthCARE windows' share of local hours / of rain amount | 16.7% / TRMM 17.2% (land 17.3%, ocean 17.1%), FY-3G 17.4% | E12 diurnal |
| rain-amount peak, local time | TRMM land 16:00, ocean 03:00; FY-3G land 16:00, ocean 04:00 | E12 diurnal |

## Earlier clustering design (`../clustering_method.md`)

| quantity | value |
|---|---|
| clusters poleward of 60°S | 30.5% of clusters in 5.0% of area (6.1× enrichment) |
| largest merged object | ~9.9 × 10⁵ km² |
| max area over-credit to a grazing pass | 39× |
| `lwtup` → `cldtmp` threshold: high-latitude cells flagged | 53.9% → 7.6% |

## External facts

| fact | value | reference |
|---|---|---|
| learned DT vs. best heuristic | IL +10.0%, RL +13.7% | breitfeld2025learning |
| DT flight | CogniSAT-6, 2025 | dt2025cognisat6 |
| DT lookahead lead time | 60–90 s (early experiments) | ubotica_dt |
| Φ-sat-1 onboard CNN | Myriad 2, launched Sept 2020 | giuffrida2022phisat |
| INCUS | 3 smallsats, RainCube-heritage Ka-band radars, launch 2027 | tanelli2023incus |
| G5NR known bias | split ITCZ, weak Hadley circulation | gelaro2015g5nr |
