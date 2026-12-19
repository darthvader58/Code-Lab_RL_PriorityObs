# 9. References

Status key: **✓✓** bibliographic details (venue, volume, pages/DOI) confirmed online during drafting
(Oct 2026) · **✓** source located, some details still to fill · **?** not yet located. Open each
source before citing it and convert to BibTeX in Overleaf.

## Dynamic targeting and onboard autonomy

- ✓✓ **[breitfeld2025learning]** Breitfeld, A., Candela, A., Delfa, J., Kangaslahti, A., Zilberstein,
  I., Chien, S., Wettergreen, D. *Learning-Based Planning for Improving Science Return of Earth
  Observation Satellites.* arXiv:2509.07997, 2025 (also International Workshop on Planning &
  Scheduling for Space, 2025). https://arxiv.org/abs/2509.07997
  — Key facts used: RL and imitation learning on a DP expert; IL +10.0%, RL +13.7% over best
  heuristic; scenarios: cloud avoidance (MODIS), storm hunting (precipitation).
- ✓ **[dt2025cognisat6]** *Flight of Dynamic Targeting on the CogniSAT-6 Spacecraft.* arXiv:2509.05304,
  2025. https://arxiv.org/abs/2509.05304 — author list: copy from the paper.
  — Key facts used: JPL + Ubotica + Open Cosmos; onboard lookahead analysis and retargeting in a
  single overflight; flight demonstration July–September 2025 (per JPL slides). The "within 90
  seconds" figure comes from secondary press coverage; confirm it in the paper before quoting it.
- ✓ **[dt2025astra]** JPL Dynamic Targeting, ESA ASTRA 2025 extended abstract and slides.
  https://ai.jpl.nasa.gov/public/documents/papers/DT-Astra-2025-Extended-Abstract.pdf
- ✓ **[dt2025spaceops]** JPL Dynamic Targeting, SpaceOps 2025.
  https://ai.jpl.nasa.gov/public/documents/papers/dt-spaceops-2025.pdf
- ✓ **[breitfeld2024isairas]** Breitfeld, A., et al. i-SAIRAS 2024.
  https://ai.jpl.nasa.gov/public/documents/papers/breitfeld-isairas-2024.pdf
- ✓ **[chien2023dt]** Chien, S., et al. *Expanding and Maturing Dynamic Targeting.* ESA ASTRA 2023.
  https://robotics.estec.esa.int/ASTRA/Astra2023/2023%20PAPERS/27_Chien_Expanding%20and%20Maturing%20Dynamic%20Targeting.pdf
- ✓ **[ubotica_dt]** Ubotica press release on the JPL partnership (lookahead lead time 60–90 s in
  early experiments).
  https://www.ubotica.com/news/partnership-between-nasa-jpl-and-irish-space-ai-company-ubotica-unveils-breakthrough-research-in-dynamic-targeting-for-earth-observation
- ✓✓ **[swope2024smices]** Swope, J., Chien, S., Bosch-Lluis, X., Dunkel, E., Yue, Q., Ogut, M.,
  Ramos, I., Kangaslahti, P., Deal, W., Cooke, C. *Storm Classification and Dynamic Targeting for a
  Smart Ice Cloud Sensing Satellite.* Journal of Aerospace Information Systems, 21(12), 958–971,
  2024. doi:10.2514/1.I011318
  — Key fact used: "The power constraints of the vehicle mean that the targeting should reach a 20%
  duty cycle". (Its own simulation charges −4% per measurement, +1% per minute off, and starts at
  0%; we take the 5%/1% battery from [candela2022dt].)
- ✓✓ **[candela2022dt]** Candela, A., Swope, J., Chien, S., Su, H., Tavallali, P. *Dynamic Targeting
  for Improved Tracking of Storm Features.* IGARSS 2022 – IEEE International Geoscience and Remote
  Sensing Symposium, 5313–5316, 2022. doi:10.1109/IGARSS46834.2022.9883696
  — Key fact used: "we defined a duty cycle of 20% so each radar measurement consumes 5% while the
  satellite battery recharges 1%".
- ✓✓ **[chien2005eo1]** Chien, S., Sherwood, R., Tran, D., Cichy, B., Rabideau, G., Castaño, R.,
  Davies, A., Mandl, D., Frye, S., Trout, B., Shulman, S., Boyer, D. *Using Autonomy Flight Software
  to Improve Science Return on Earth Observing One.* Journal of Aerospace Computing, Information, and
  Communication, 2(4), 196–216, 2005. doi:10.2514/1.12923

## Onboard ML hardware

- ✓✓ **[giuffrida2022phisat]** Giuffrida, G., et al. *The Φ-Sat-1 Mission: The First On-Board Deep
  Neural Network Demonstrator for Satellite Earth Observation.* IEEE Transactions on Geoscience and
  Remote Sensing, 60, 1–14, 2022. doi:10.1109/TGRS.2021.3125567
  — Key facts used: CloudScout cloud-detection CNN on an Intel Movidius Myriad 2; launched
  3 Sept 2020.

## Sequential decisions, reinforcement learning and safety (Future Work)

Each entry below was checked online in December 2026 against the source named in its note.

- ✓✓ **[mao2019input]** Mao, H., Venkatakrishnan, S. B., Schwarzkopf, M., Alizadeh, M. *Variance
  Reduction for Reinforcement Learning in Input-Driven Environments.* International Conference on
  Learning Representations (ICLR), 2019. arXiv:1807.02264. https://arxiv.org/abs/1807.02264
  — Checked: ICLR 2019 virtual poster page (title, authors). Key fact used: input-dependent baselines
  for policy gradients when an exogenous input process drives the dynamics.
- ✓✓ **[dietterich2018exogenous]** Dietterich, T., Trimponias, G., Chen, Z. *Discovering and Removing
  Exogenous State Variables and Rewards for Reinforcement Learning.* Proc. 35th ICML, PMLR 80,
  1262–1270, 2018. https://proceedings.mlr.press/v80/dietterich18a.html
  — Checked: PMLR page.
- ✓✓ **[helmbold2000apple]** Helmbold, D. P., Littlestone, N., Long, P. M. *Apple Tasting.*
  Information and Computation, 161(2), 85–139, 2000. doi:10.1006/inco.2000.2870
  — Checked: Crossref record. Key fact used: online learning where the label is revealed only when
  the learner accepts (here: fires the radar).
- ✓✓ **[alshiekh2018shielding]** Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S.,
  Topcu, U. *Safe Reinforcement Learning via Shielding.* Proc. AAAI Conference on Artificial
  Intelligence, 32(1), 2669–2678, 2018. doi:10.1609/aaai.v32i1.11797
  — Checked: Crossref record (venue, volume, DOI); pages from the AAAI-18 listing (mlanthology).
- ✓✓ **[garcia2015safe]** García, J., Fernández, F. *A Comprehensive Survey on Safe Reinforcement
  Learning.* Journal of Machine Learning Research, 16(42), 1437–1480, 2015.
  https://jmlr.org/papers/v16/garcia15a.html — Checked: JMLR page.
- ✓✓ **[dulacarnold2021challenges]** Dulac-Arnold, G., Levine, N., Mankowitz, D. J., Li, J., Paduraru,
  C., Gowal, S., Hester, T. *Challenges of Real-World Reinforcement Learning: Definitions, Benchmarks
  and Analysis.* Machine Learning, 110(9), 2419–2468, 2021. doi:10.1007/s10994-021-05961-4
  — Checked: Crossref record; the nine challenges (incl. constraints never violated, partial
  observability/non-stationarity, low-latency actions, offline training from fixed logs,
  explainability) checked in the arXiv text (2003.11881).
- ✓✓ **[herrmann2023agile]** Herrmann, A., Schaub, H. *Reinforcement Learning for the Agile
  Earth-Observing Satellite Scheduling Problem.* IEEE Transactions on Aerospace and Electronic
  Systems, 59(5), 5235–5247, 2023. doi:10.1109/TAES.2023.3251307
  — Checked: CU Boulder publication record. Cited only for the problem it addresses.
- ✓✓ **[herrmann2023comparative]** Herrmann, A., Schaub, H. *A Comparative Analysis of Reinforcement
  Learning Algorithms for Earth-Observing Satellite Scheduling.* Frontiers in Space Technologies, 4,
  1263489, 2023. doi:10.3389/frspt.2023.1263489
  — Checked: Frontiers article page and Crossref. Key facts used: battery, reaction-wheel and
  data-storage constraints; A2C, DQN, PPO, shielded PPO and MCTS-Train compared; Basilisk-based
  environments released as `bsk_rl`.
- ✓✓ **[schulman2017ppo]** Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. *Proximal
  Policy Optimization Algorithms.* arXiv:1707.06347, 2017. — Checked: arXiv page.
- ✓✓ **[ross2011dagger]** Ross, S., Gordon, G., Bagnell, D. *A Reduction of Imitation Learning and
  Structured Prediction to No-Regret Online Learning.* Proc. 14th AISTATS, PMLR 15, 627–635, 2011.
  — Checked: PMLR page.
- ✓✓ **[achiam2017cpo]** Achiam, J., Held, D., Tamar, A., Abbeel, P. *Constrained Policy
  Optimization.* Proc. 34th ICML, PMLR 70, 22–31, 2017. — Checked: PMLR page.
- ✓✓ **[tessler2019rcpo]** Tessler, C., Mankowitz, D. J., Mannor, S. *Reward Constrained Policy
  Optimization.* ICLR 2019. arXiv:1805.11074. — Checked: ICLR 2019 virtual poster page.
- ✓✓ **[altman1999cmdp]** Altman, E. *Constrained Markov Decision Processes.* Chapman & Hall/CRC,
  Stochastic Modeling Series, 1999. — Checked: Routledge (publisher) page.
- ✓✓ **[huang2022masking]** Huang, S., Ontañón, S. *A Closer Look at Invalid Action Masking in Policy
  Gradient Algorithms.* Proc. International FLAIRS Conference, 35, 2022.
  doi:10.32473/flairs.v35i.130584 — Checked: Crossref record and arXiv:2006.14171. Key fact used:
  the masked gradient is a valid policy gradient.

## Missions and instruments

- ✓✓ **[illingworth2015earthcare]** Illingworth, A. J., et al. *The EarthCARE Satellite: The Next Step
  Forward in Global Measurements of Clouds, Aerosols, Precipitation, and Radiation.* Bulletin of the
  American Meteorological Society, 96(8), 1311–1332, 2015. doi:10.1175/BAMS-D-12-00227.1
- ✓✓ **[stephens2002cloudsat]** Stephens, G. L., Vane, D. G., Boain, R. J., et al. *The CloudSat
  Mission and the A-Train: A New Dimension of Space-Based Observations of Clouds and Precipitation.*
  Bulletin of the American Meteorological Society, 83(12), 1771–1790, 2002.
  doi:10.1175/BAMS-83-12-1771
- ✓✓ **[peral2019raincube]** Peral, E., et al. *RainCube: the first ever radar measurements from a
  CubeSat in space.* Journal of Applied Remote Sensing, 13(3), 032504, 2019.
  doi:10.1117/1.JRS.13.032504 — mission ended 24 Dec 2020.
- ✓ **[raincube_eoportal]** eoPortal, RainCube: radar on for one orbit in four.
  https://www.eoportal.org/satellite-missions/raincube
- ✓✓ **[cloudsat_battery]** Witkowski, M., Vane, D., Livermore, T., Rokey, M., Barthuli, M.,
  Gravseth, I. J., Pieper, B., Rodzinak, A., Silva, S., Woznick, P., Nayak, M. *CloudSat Anomaly
  Recovery and Operational Lessons Learned.* SpaceOps 2012 Conference, Stockholm, AIAA, 2012.
  doi:10.2514/6.2012-1295798 · https://ntrs.nasa.gov/citations/20130009146
  — Key fact used: after the April 2011 battery anomaly CloudSat moved to Daylight-Only Operations
  (DO-Op), cycling the payload off at eclipse entry, so the radar collects only in sunlight. (NTRS holds
  the abstract only; open the AIAA paper for the page to quote.)
- ✓✓ **[trmm_power]** Moran, V. E., Flatley, T. P., Shue, J., Gaddy, E. M., Manzer, D., Hicks, E.
  *Design and Early In-flight Performance of the Tropical Rainfall Measuring Mission (TRMM) Power
  Subsystem.* Intersociety Energy Conversion Engineering Conference (IECEC), Colorado Springs, CO,
  2–6 Aug 1998. NTRS 19980236695. https://ntrs.nasa.gov/citations/19980236695
  — Key fact used: "The maximum DOD has been between 14%, at Beta=−58.5°, and 16%, at Beta=0°",
  against a 25% specified maximum (first 70 days in flight).
- ✓ **[earthcare_eoportal]** eoPortal, EarthCARE: battery 324 Ah, power supply.
  https://www.eoportal.org/satellite-missions/earthcare
- ✓ **[earthcare_cpr_disclaimer]** ESA, EarthCARE CPR Level-1 product disclaimer (radar outages).
  https://earthcarehandbook.earth.esa.int/documents/d/earthcare-data-handbook/earthcare-cpr-level-1-product-disclaimer
- ✓ **[jaxa_cpr_suspension]** JAXA G-Portal, CPR suspension, October 2025.
  https://gportal.jaxa.jp/gpr/notice/notice/view/1409
- ✓✓ **[tanelli2023incus]** Tanelli, S., Haddad, Z. S., van den Heever, S. C., et al. *Investigation of
  Convective Updrafts (INCUS): status after phase A.* Proc. SPIE 12689, 1268904, 2023.
  doi:10.1117/12.2677734 — three smallsats, each with a RainCube-heritage Ka-band scanning radar;
  NASA lists launch in 2027. Mission page: https://incus.colostate.edu/mission/overview
- ✓ **[earthcare_status2025]** EarthCARE update, CCRES workshop, May 2025 (notes MSI calibration
  issues).
  https://www.actris.eu/sites/default/files/inline-files/20250520_EarthCARE_Update_CCRES_Work_shop.pptx_.pdf
  — workshop slides; prefer a peer-reviewed EarthCARE commissioning/validation paper if one exists by
  submission.
- ✓ **[nasa_trmm]** NASA, *TRMM mission* and *TRMM satellite* pages.
  https://gpm.nasa.gov/missions/trmm · https://gpm.nasa.gov/missions/TRMM/satellite
  — Key facts used: NASA/JAXA, 1997–2015; PR (active), TMI and VIRS (passive) on one spacecraft;
  non-sun-synchronous, 35° inclination, ~46-day precession relative to the Sun; tropical/subtropical
  coverage; instruments differ in resolution and swath.
- ✓✓ **[kummerow1998trmm]** Kummerow, C., Barnes, W., Kozu, T., Shiue, J., Simpson, J. *The Tropical
  Rainfall Measuring Mission (TRMM) Sensor Package.* Journal of Atmospheric and Oceanic Technology,
  15(3), 809–817, 1998. doi:10.1175/1520-0426(1998)015<0809:TTRMMT>2.0.CO;2 — Checked (Dec 2026):
  AMS/GPM listing.
- ✓ **[celestrak_satcat]** CelesTrak SATCAT and special data requests (historical element sets).
  https://celestrak.org — Key facts used (checked Oct 2026): NORAD IDs EarthCARE 59908 (2024-101A),
  TRMM 25063 (1997-074A, launched 1997-11-27, re-entered 2015-06-16), FY-3G 56232 (2023-055A, launched 2023-04-16; set requested
  2026-10-27, 858 element sets 2025-05-25 → 2026-02-08). Historical TLE sets per mission are obtained through the special data request
  form; cite the request date and record count for each set in the data-availability statement.
- ✓ **[trmm_instruments]** TRMM instrument figures used in §3.7, verified Oct 2026 against the NASA
  GES DISC product pages (TRMM_1B21 for the PR, TRMM_1B01 for VIRS): post-boost (after 24 Aug 2001)
  PR swath 247 km, 5.0 km resolution (pre-boost 215 km, 4.3 km); VIRS swath 833 km, 2.4 km
  resolution (pre-boost ~720 km), channels 0.63, 1.6, 3.75, 10.8, 12 µm. CERES on TRMM operated
  Jan–Aug 1998 and Mar 2000 only (NASA LaRC CERES). Still from recall: TMI 9 channels
  (10.65–85.5 GHz); confirm against [kummerow1998trmm] if TMI is used.
- ✓ **[yang2025fy3g]** Yang, Y., Han, W., Sun, H., Li, J., Yan, J., and Gao, Z. *Reconstruction of 3D
  precipitation measurements from FY-3G MWRI-RM imaging and sounding channels.* Atmospheric
  Measurement Techniques, 18, 4249–4269, 2025. https://amt.copernicus.org/articles/18/4249/2025/
  — Key facts used (checked Oct 2026): PMR is a Ka/Ku dual-frequency radar, ground swath 303 km,
  5 km horizontal resolution at nadir; FY-3G nominal altitude 407 km, inclination 50° ± 1°,
  non-sun-synchronous.
- ✓ **[chen2024fy3g]** Chen, L. *FY-3G* presentation, 11th IPWG Workshop, Tokyo, 2024.
  https://www.eorc.jaxa.jp/IPWG/meetings/tokyo-2024/pdf/Session03/3.3_IPWG-11_Chen_Lin_2.pdf
  — Key facts used: PMR Ku 13.6 GHz and Ka 35.5 GHz, swath > 300 km; MERSI-RM 8 channels, 1000 km
  swath; MWRI-RM 800 km swath. Workshop slides; prefer a peer-reviewed FY-3G instrument paper if one
  is found by submission.
- ✓ **[nsmc_mersirm]** NSMC, *Medium Resolution Spectral Imager-RM (MERSI-RM)* page.
  https://www.nsmc.org.cn/nsmc/en/instrument/MERSI-RM.html — Key facts used: 8 channels (0.65,
  0.865, 0.94, 1.38, 1.64, 3.8, 10.8, 12.0 µm), 500 m resolution.

## Data and simulation

- ✓✓ **[gelaro2015g5nr]** Gelaro, R., Putman, W. M., Pawson, S., Draper, C., Molod, A., et al.
  *Evaluation of the 7-km GEOS-5 Nature Run.* NASA/TM-2014-104606, Vol. 36, Technical Report Series on
  Global Modeling and Data Assimilation, R. D. Koster (ed.), March 2015.
  https://ntrs.nasa.gov/citations/20150011486
  — Key facts used: two-year, 7 km, non-hydrostatic, built for OSSEs; realistic extremes and diurnal
  land precipitation; **known flaw: split ITCZ and a weaker-than-observed Hadley circulation.**
- ✓ **[g5nr_docs]** GMAO, *GEOS-5 Nature Run, Ganymed Release* documentation.
  https://gmao.gsfc.nasa.gov/global_mesoscale/7km-G5NR/docs
- ✓✓ **[lemoigne2017tatc]** Le Moigne, J., Dabney, P., de Weck, O., Foreman, V., Grogan, P., Holland, M.,
  Hughes, S., Nag, S. *Tradespace Analysis Tool for Designing Constellations (TAT-C).* Proc. IGARSS
  2017, 1181–1184. — Checked (Dec 2026): DBLP record conf/igarss/MoigneDWFGHHN17 (no DOI found).
  Related NTRS paper: https://ntrs.nasa.gov/citations/20180005607
- ✓✓ **[trmm_ceres]** NASA GPM, *TRMM: CERES.* https://gpm.nasa.gov/TRMM/CERES — Key fact used: CERES
  on TRMM operated only in January–August 1998 and March 2000.
- ✓✓ **[ke2017lightgbm]** Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y.
  *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information
  Processing Systems 30 (NIPS 2017), 3146–3154. — Checked (Dec 2026): NeurIPS proceedings metadata.
- ✓✓ **[pedregosa2011sklearn]** Pedregosa, F., et al. *Scikit-learn: Machine Learning in Python.*
  Journal of Machine Learning Research, 12(85), 2825–2830, 2011. — Checked (Dec 2026): JMLR page.

## Methods (cite if used)

- ? Pedregosa, F., et al. *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830, 2011.
- ? Ke, G., et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- ? A block-bootstrap reference for time-series resampling (e.g., Künsch 1989, Annals of Statistics).

## Own prior work and data

- ✓ Raj, S. GCSP report, Arizona State University, 2025.
  https://forge.engineering.asu.edu/wp-content/uploads/2025/06/Raj_GCSP.pdf
- Dataset DOI: [create on Zenodo before submission]
- Code DOI / repository tag: [create before submission]
