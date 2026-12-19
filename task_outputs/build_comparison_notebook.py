#!/usr/bin/env python3
"""Build the cross-mission (E12) analysis notebook (cells only; execute it with the trackwise-py kernel).

    python -m baselines.compare_missions                       # writes missions/comparison/results/
    python3 task_outputs/build_comparison_notebook.py
    jupyter nbconvert --to notebook --execute --inplace \\
        --ExecutePreprocessor.kernel_name=trackwise-py missions/comparison/E12_comparison.ipynb

Writes missions/comparison/E12_comparison.ipynb. Every number in the notebook's text is computed from
missions/comparison/results/ when it runs.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "missions" / "comparison" / "E12_comparison.ipynb"


def build():
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    md(r"""
# E12 — EarthCARE, TRMM and FY-3G: comparison and transfer

All three missions fly through the same simulated weather (G5NR, June 2005 – February 2006) with the same
one-minute decisions: should the radar be on this minute, judged from the passive imager and the
orbit geometry? They differ in orbit and radar:

| | EarthCARE | TRMM | FY-3G |
|---|---|---|---|
| orbit | sun-synchronous, ~97°: two local times (~01:56, ~13:56) | precessing, 35°: every local time | precessing, 50°: every local time |
| radar label | rain ≥ 1 mm/hr at **nadir** (CPR) | rain ≥ 1 mm/hr anywhere in the **247 km PR swath** | rain ≥ 1 mm/hr anywhere in the **303 km PMR swath** |
| imager | MSI, 150 km | VIRS, 833 km | MERSI-RM, 1000 km |

This notebook asks four questions (docs/baseline_paper/07_experiments.md, E12):

1. **Side by side.** How do base rate, skill and capture on one battery compare?
2. **Transfer.** Does a policy trained on one mission work on another (all six directions)?
3. **Local time.** Are TRMM's and FY-3G's gates better or worse at EarthCARE's two local times than
   at other hours? FY-3G repeats TRMM's test on a second, independent all-hours orbit.
4. **Diurnal cycle.** How much of the day's rain falls outside EarthCARE's windows?

Every comparison uses only the latitudes all three missions reach (|lat| ≤ TRMM's highest latitude), for
training and testing, so the orbit is compared and not the climate zone. The models are fitted by
`python -m baselines.compare_missions`; this notebook reads its result files.
""")

    code(r"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().resolve().parents[1]                 # notebook lives in missions/comparison/
assert (ROOT / "baselines" / "compare_missions.py").exists(), f"run this notebook from missions/comparison/ ({ROOT})"
RES = ROOT / "missions" / "comparison" / "results"
FIG = ROOT / "docs" / "baseline_paper" / "figures" / "comparison"
meta = json.loads((RES / "run_meta.json").read_text())
read = lambda name: pd.read_csv(RES / f"{name}.csv")
COLOR = {"EarthCARE": "#2a78d6", "TRMM": "#eb6834", "FY-3G": "#6250d6"}
P6, P5 = "P6 gradient boosting", "P5 logistic regression"
NODES, HW = meta["ec_windows"]["nodes_local_hour"], meta["ec_windows"]["half_width_h"]
hhmm = lambda h: f"{int(h):02d}:{round(h % 1 * 60):02d}"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

def shade_windows(ax):
    for n in NODES:
        ax.axvspan(n - HW, n + HW, color="0.9", lw=0, zorder=0)

# the datasets must be the ones E12 was run on
for name, d in meta["data"].items():
    path = ROOT / d["path"]
    report = json.loads((path.parent / "enrich_report.json").read_text())
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    assert h == d["sha256"] == report["sha256"], f"{name}: dataset changed since E12 was run"
    print(f"{name:9s}: {d['path']}  sha256 {h[:12]}...  {d['rows_in_band']:,} decisions in the shared band")
print(f"shared band: |lat| <= {meta['lat_max']:.2f} deg (TRMM's highest latitude)")
print(f"EarthCARE windows: {' and '.join(hhmm(n) for n in NODES)} local time, +/- {HW:g} h")
""")

    md(r"""
## 1. Side by side

Each mission's own policies (P5 logistic regression, P6 gradient boosting; Tier A inputs), trained on
June–September and tested on November–February inside the shared band. The radar runs
on the 11-minute battery, whose clock stops outside the band. Half of EarthCARE's minutes there are in
eclipse, so its radar runs less (`duty`). *Oracle capture* is the best any gate could do on that battery. *Tier B retention* is the share of P6's capture@11min kept without optical depth (the inputs
that also work at night).
""")

    code(r"""
comp = read("e12_comparison")
show = comp.set_index(["mission", "policy"])[["n_test", "base_rate", "swath_rate", "swath_inflation", "auc", "ap",
                                              "capture@11min", "capture@18min", "oracle_capture@11min",
                                              "mass_capture@11min", "tier_b_retention@11min"]]
display(show.style.format({"n_test": "{:,}", "swath_inflation": "{:.2f}x", "auc": "{:.3f}", "ap": "{:.3f}",
                           **{c: "{:.1%}" for c in ["base_rate", "swath_rate", "capture@11min", "capture@18min",
                                                    "oracle_capture@11min", "mass_capture@11min",
                                                    "tier_b_retention@11min"]}}))

curves = read("e12_capture_curves")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, pol in zip(axes, (P5, P6)):
    for name, g in curves[curves.policy == pol].groupby("mission", sort=False):
        ax.plot(g["duty"], g["capture"], color=COLOR[name], lw=2, label=f"{name}")
        ax.plot(g["oracle_duty"], g["oracle"], "--", color=COLOR[name], lw=1, label=f"{name} oracle")
    ax.plot([0, 1], [0, 1], ":", color="0.5", label="random")
    ax.set(title=pol, xlabel="share of minutes the radar is on",
           ylabel="capture (own radar label)", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.show()

e, t, f = (comp[(comp.mission == n) & (comp.policy == P6)].iloc[0] for n in ("EarthCARE", "TRMM", "FY-3G"))
display(Markdown(f'''
**Takeaway.** With similar imager inputs the two gates rank minutes about equally well
(P6 AUC {e.auc:.3f} vs. {t.auc:.3f}) and lose about the same share without optical depth
(Tier B keeps {e["tier_b_retention@11min"]:.0%} vs. {t["tier_b_retention@11min"]:.0%}). They differ in what
the radar sees: TRMM's swath label is positive in {t.base_rate:.0%} of minutes against EarthCARE's
{e.base_rate:.0%} at nadir, so on the 11-minute battery TRMM's gate catches {t["capture@11min"]:.0%} of rainy minutes
out of a possible {t["oracle_capture@11min"]:.0%}, while EarthCARE's catches {e["capture@11min"]:.0%} out of
{e["oracle_capture@11min"]:.0%}. TRMM is limited mostly by its battery, EarthCARE mostly by its skill. Scoring
against the imager swath instead of the radar inflates the positive class
{e.swath_inflation:.2f}x for EarthCARE but only {t.swath_inflation:.2f}x for TRMM, whose radar
already covers a wide swath.

FY-3G, the other scanning radar, behaves like TRMM in the same band: base rate {f.base_rate:.0%},
P6 AUC {f.auc:.3f}, capture {f["capture@11min"]:.0%} out of a possible {f["oracle_capture@11min"]:.0%},
Tier B keeps {f["tier_b_retention@11min"]:.0%}.
'''))
""")

    md(r"""
## 2. Transfer

Train on one mission, test on another, with only the inputs both imagers give: the shared cloud
proxies plus geometry, or geometry alone (Tier C). Two label settings:

- **nadir**: rain at nadir on both sides, so only the sampling (orbit, local time) differs;
- **own radar**: train on the source mission's own label, score the target's own label, as a gate
  carried from one mission to the other would be.

Thresholds come from the target's unlabeled validation scores: the battery rule needs no rain
labels. *Loss* is the target's own policy's capture minus the transferred policy's, in points
(negative: the transferred policy does better).
""")

    code(r"""
tr = read("e12_transfer")
cross = tr[tr.trained_on != tr.tested_on].copy()
cross["direction"] = cross.trained_on + " -> " + cross.tested_on
loss = cross.pivot_table(index=["features", "label", "model"], columns="direction",
                         values="capture_loss_points@11min")
display(Markdown("**Capture loss from transfer, 11-minute battery (points)**"))
display(loss.style.format("{:+.1f}").background_gradient(cmap="RdBu_r", vmin=-5, vmax=5))

full = tr.pivot_table(index=["features", "label", "model", "trained_on"], columns="tested_on",
                      values="capture@11min")
display(Markdown("**Capture on the 11-minute battery, trained on (rows) x tested on (columns)**"))
display(full.style.format("{:.1%}"))

ec_tr = cross[(cross.direction == "EarthCARE -> TRMM") & (cross.features == "shared cloud + geometry")
              & (cross.label == "nadir")].set_index("model")
worst = cross.loc[cross["capture_loss_points@11min"].idxmax()]
tf = cross[(cross.direction == "TRMM -> FY-3G") & (cross.features == "shared cloud + geometry")
           & (cross.label == "own radar")].set_index("model")
display(Markdown(f'''
**Takeaway.** A policy trained on EarthCARE loses
{ec_tr.loc[P6, "capture_loss_points@11min"]:.1f} points of capture on TRMM with gradient boosting
({ec_tr.loc[P5, "capture_loss_points@11min"]:.1f} with logistic regression; nadir label, shared
features). The largest loss in any setting or direction is {worst["capture_loss_points@11min"]:.1f}
points ({worst.direction}, {worst.model}, {worst.label} label, {worst.features}), and
{(cross["capture_loss_points@11min"] < 0).sum()} of {len(cross)} transfers do better than the target's own
policy. Between the two scanning radars, a TRMM gate used on FY-3G (own radar labels, shared
features) loses {tf.loc[P6, "capture_loss_points@11min"]:.1f} points with gradient boosting. Weather seen only at ~14:00 and ~02:00 is enough to rank minutes at every hour about as well
as weather from all hours. Both datasets share the same simulated weather and identically computed
features, so real sensor differences could still widen the gap.
'''))
""")

    md(r"""
## 3. Local time

TRMM's and FY-3G's own policies, each run over whole orbits on the 11-minute battery, then scored
separately inside EarthCARE's windows and at all other hours. `duty` is the share of each group's minutes the radar was
on; read capture next to it. The interval comes from
resampling whole test days (minutes on one day share weather). EarthCARE's own policy, all of whose
minutes are inside the windows, is listed for comparison.
""")

    code(r"""
lt = read("e12_local_time")
gap = read("e12_local_time_gap")
display(gap.set_index(["mission", "label", "model"]).style.format(
    {"capture_in_windows": "{:.1%}", "capture_other_hours": "{:.1%}", "gap_points": "{:+.1f}",
     "gap_ci_low": "{:+.1f}", "gap_ci_high": "{:+.1f}"}))
groups = lt[~lt.group.str.startswith("hour")]
display(groups.set_index(["mission", "label", "model", "group"]).style.format(
    {"n_test": "{:,}", "base_rate": "{:.1%}", "duty": "{:.1%}", "auc": "{:.3f}", "capture@11min": "{:.1%}",
     "lift@11min": "{:.2f}"}))

hourly = lt[(lt.mission == "TRMM") & lt.group.str.startswith("hour")].copy()
hourly["h"] = hourly.group.str[5:].astype(int) + 0.5
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, metric, lab in ((axes[0], "auc", "AUC"), (axes[1], "capture@11min", "capture (11-minute battery)")):
    shade_windows(ax)
    for (label, model), g in hourly.groupby(["label", "model"]):
        ax.plot(g["h"], g[metric], "-o", ms=3, lw=1.4, label=f"{label} label, {model.split()[0]}")
    ax.set(xlabel="local solar hour", ylabel=lab, xlim=(0, 24), xticks=range(0, 25, 3),
           title=f"TRMM {lab.split(' (')[0]} by local hour")
    ax.legend(fontsize=7.5)
fig.suptitle("TRMM's own policy by local hour; EarthCARE's sampling windows shaded", fontsize=10)
plt.tight_layout()
plt.show()

g6 = gap[(gap.label == "TRMM radar") & (gap.model == P6)].iloc[0]
f6 = gap[(gap.label == "FY-3G radar") & (gap.model == P6)].iloc[0]
gt, gf = gap[gap.mission == "TRMM"], gap[gap.mission == "FY-3G"]
excl = (gt.gap_ci_low > 0).all() or (gt.gap_ci_high < 0).all()
f_excl = gf[(gf.gap_ci_low > 0) | (gf.gap_ci_high < 0)]
# the two windows separately: mean of the per-hour capture over each window's hours
h6 = hourly[(hourly.label == "TRMM radar") & (hourly.model == P6)].set_index("h")["capture@11min"]
near = lambda n: np.abs((h6.index - n + 12) % 24 - 12) < HW
night, day = h6[near(NODES[0])].mean(), h6[near(NODES[1])].mean()
rest = h6[~near(NODES[0]) & ~near(NODES[1])].mean()
display(Markdown(f'''
**Takeaway.** Inside EarthCARE's windows TRMM's gate catches {g6.capture_in_windows:.1%} of rainy
minutes on the 11-minute battery, against {g6.capture_other_hours:.1%} at other hours (P6, radar label; gap
{g6.gap_points:+.1f} points, 95% CI [{g6.gap_ci_low:+.1f}, {g6.gap_ci_high:+.1f}]). Across both models and
both labels TRMM's gap is {gt.gap_points.min():+.1f} to {gt.gap_points.max():+.1f} points, and
{"every interval excludes zero" if excl else "the intervals include zero, so no difference is shown: EarthCARE's two sampling times look representative of the full day for this purpose"}.
FY-3G, on an independent orbit, gives {f6.capture_in_windows:.1%} vs. {f6.capture_other_hours:.1%}
(P6, radar label; gap {f6.gap_points:+.1f}, 95% CI [{f6.gap_ci_low:+.1f}, {f6.gap_ci_high:+.1f}]); across its
models and labels the gap is {gf.gap_points.min():+.1f} to {gf.gap_points.max():+.1f} points, every point estimate
{"negative" if (gf.gap_points < 0).all() else "mixed in sign"}, and {len(f_excl)} of {len(gf)} intervals
exclude zero. FY-3G's gate is, if anything, slightly worse at EarthCARE's local times; the
leave-one-month-out section above tests whether that holds month by month.

The two windows are not alike. Averaged over their hours (P6, radar label), capture
is {day:.1%} around {hhmm(NODES[1])} and {night:.1%} around {hhmm(NODES[0])}, against {rest:.1%} at the
other hours.
'''))
""")

    md(r"""
## 4. Diurnal cycle

TRMM and FY-3G sample every local hour almost equally, so their hourly rain rates trace the diurnal cycle, and
hourly means can be summed into a daily total. Land and ocean are split at 50% land fraction at nadir.
""")

    code(r"""
dh = read("e12_diurnal_hourly")
ds = read("e12_diurnal_summary")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, col, lab in ((axes[0], "nadir_rain", "rain >= 1 mm/hr at nadir (share of minutes)"),
                     (axes[1], "rain_amount", "mean PR-swath rain rate (kg m-2 s-1)")):
    shade_windows(ax)
    for name, style in (("TRMM", "-o"), ("FY-3G", "--s")):
        for surf, c in (("land", "#eda100"), ("ocean", "#2a78d6")):
            g = dh[(dh.mission == name) & (dh.surface == surf)]
            ax.plot(g["hour"] + 0.5, g[col], style, ms=3, lw=1.5, color=c, label=f"{name} {surf}")
    ax.set(xlabel="local solar hour", ylabel=lab, xlim=(0, 24), xticks=range(0, 25, 3), ylim=(0, None))
    ax.legend(fontsize=7, ncol=2)
axes[0].set_title("Rain occurrence by local hour")
axes[1].set_title("Rain amount by local hour")
plt.tight_layout()
plt.show()
display(ds.set_index(["mission", "surface"]).style.format(
    {"n": "{:,}", **{c: "{:.1%}" for c in ds.columns if c not in ("mission", "surface", "n", "peak_hour_rain_amount")}}))

a, land, ocean = (ds[(ds.mission == "TRMM") & (ds.surface == s)].iloc[0] for s in ("all", "land", "ocean"))
fa = ds[(ds.mission == "FY-3G") & (ds.surface == "all")].iloc[0]
display(Markdown(f'''
**Takeaway.** EarthCARE's windows cover {a.window_share_of_hours:.1%} of local hours and hold
{1 - a.rain_amount_outside_windows:.1%} of TRMM's rain amount (land {1 - land.rain_amount_outside_windows:.1%},
ocean {1 - ocean.rain_amount_outside_windows:.1%}): the two sampling times neither over- nor under-sample
rain overall, and {a.rain_amount_outside_windows:.1%} of the day's rain falls between them. Rain amount
peaks at {int(land.peak_hour_rain_amount):02d}:00 over land (afternoon convection) and at
{int(ocean.peak_hour_rain_amount):02d}:00 over ocean (the early-morning oceanic maximum), on either side
of the windows; both match the observed diurnal cycle, a check that G5NR's daily cycle and the
local-time column are right. FY-3G's independent sampling puts {1 - fa.rain_amount_outside_windows:.1%}
of the rain amount inside the windows.
'''))
""")

    md(r"""
## 5. Fig. 7 and summary

Fig. 7 of the paper, drawn by `baselines/compare_missions.py` from the same result files.
""")

    code(r"""
display(Image(filename=str(FIG / "fig7_mission_comparison.png")))

e, t, f = (comp[(comp.mission == n) & (comp.policy == P6)].iloc[0] for n in ("EarthCARE", "TRMM", "FY-3G"))
summary = pd.DataFrame([
    ("decisions in the shared band", f"EarthCARE {meta['data']['EarthCARE']['rows_in_band']:,}, TRMM {meta['data']['TRMM']['rows_in_band']:,}, FY-3G {meta['data']['FY-3G']['rows_in_band']:,}"),
    ("base rate, own radar label", f"EarthCARE {e.base_rate:.1%}, TRMM {t.base_rate:.1%}, FY-3G {f.base_rate:.1%}"),
    ("P6 AUC", f"EarthCARE {e.auc:.3f}, TRMM {t.auc:.3f}, FY-3G {f.auc:.3f}"),
    ("P6 capture, 11-minute battery (oracle)", f"EarthCARE {e['capture@11min']:.1%} ({e['oracle_capture@11min']:.0%}), TRMM {t['capture@11min']:.1%} ({t['oracle_capture@11min']:.1%}), FY-3G {f['capture@11min']:.1%} ({f['oracle_capture@11min']:.1%})"),
    ("transfer loss EarthCARE -> TRMM, P6, nadir label", f"{ec_tr.loc[P6, 'capture_loss_points@11min']:.1f} points"),
    ("largest transfer loss, any setting", f"{worst['capture_loss_points@11min']:.1f} points"),
    ("TRMM capture in vs. outside EarthCARE windows (P6)", f"{g6.capture_in_windows:.1%} vs. {g6.capture_other_hours:.1%}, gap {g6.gap_points:+.1f} [{g6.gap_ci_low:+.1f}, {g6.gap_ci_high:+.1f}]"),
    ("FY-3G capture in vs. outside EarthCARE windows (P6)", f"{f6.capture_in_windows:.1%} vs. {f6.capture_other_hours:.1%}, gap {f6.gap_points:+.1f} [{f6.gap_ci_low:+.1f}, {f6.gap_ci_high:+.1f}]"),
    ("rain amount inside EarthCARE windows", f"{1 - a.rain_amount_outside_windows:.1%} of the day's (windows = {a.window_share_of_hours:.1%} of hours)"),
], columns=["quantity", "value"]).set_index("quantity")
display(summary)
""")

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "trackwise-py", "display_name": "trackwise-py",
                                    "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    import sys
    sys.path.insert(0, str(ROOT))
    from baselines.notebook_seasonal import attach
    nbf.write(attach(nb, "comparison"), OUT)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
