"""Draw the dataset-construction schematic (paper Fig. 1).

    python -m baselines.dataset_schematic

(a) One decision on the G5NR grid, in plan view and to scale: EarthCARE's MSI swath for one minute,
    the 60 one-second nadir points and the grid cells they fall in, and the next minute's swath.
(b) Sensor geometry across the track for the three missions: beams, swaths and altitude to scale on
    a flat Earth, the spacecraft drawn as an enlarged glyph.
(c) One real EarthCARE orbit in time: the G5NR snapshot each minute reads, sunlit and eclipse
    minutes, nadir rain, and the charge of the 11-minute battery under the oracle gate.

Swath widths, roll and altitudes come from trackwise_missions.py; the along-track distance per
decision and the cell counts are medians of the datasets; panel (c) is replayed from the data with
baselines/battery.py. Writes docs/baseline_paper/figures/dataset_schematic.png.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle, Wedge

from trackwise_missions import EARTHCARE as X_EC, TRMM as X_TRMM, FY3G as X_FY3G
from .battery import BUDGETS, MAIN, radar_on
from .core import load
from .missions import EARTHCARE, ROOT

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SHADE = "#0b0b0b", "#52514e", "#d9d8d3", "#3b3a37"
PASSIVE, RADAR, SUN = SLOTS[0], SLOTS[1], SLOTS[3]
CELL_DEG = 0.0625
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def swath_edges(inst, altitude_km):
    """Cross-track edges (km from nadir, flat Earth) of a swath centred `roll_deg` off nadir."""
    centre = altitude_km * np.tan(np.radians(inst.roll_deg))
    half = inst.swath_m / 2e3
    return centre - half, centre + half


def geometry_stats(df):
    lat, lon = np.radians(df.lat.to_numpy()), np.radians(df.lon.to_numpy())
    step = 2 * 6371 * np.arcsin(np.sqrt(np.sin(np.diff(lat) / 2) ** 2 + np.cos(lat[:-1])
                                        * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2))
    return float(np.median(step)), int(df.n_swath_cells.median()), int(df.n_nadir_cells.median())


def panel_plan(ax, key, km_per_decision, n_swath, n_nadir):
    """(a) Plan view of one decision. Track along +x, tilted against the lat/lon grid."""
    lat0 = 20.0                                   # illustrative latitude for the cell shape
    dy = CELL_DEG * 111.2                         # km per cell in latitude
    dx = dy * np.cos(np.radians(lat0))            # km per cell in longitude
    tilt = np.radians(4.0)                        # track crosses the grid at a small angle
    u, n = np.array([np.cos(tilt), np.sin(tilt)]), np.array([-np.sin(tilt), np.cos(tilt)])
    left, right = swath_edges(X_EC.passive, X_EC.altitude_m / 1e3)
    L = km_per_decision
    x0, x1, y0, y1 = -12, 1.24 * L, -72, 160
    ix = np.arange(np.floor(x0 / dx) - 1, np.ceil(x1 / dx) + 1)
    iy = np.arange(np.floor(y0 / dy) - 1, np.ceil(y1 / dy) + 1)

    def strip(a, b):                              # swath polygon from along-track a to b
        return np.array([a * u + left * n, b * u + left * n, b * u + right * n, a * u + right * n])

    # cells whose centre lies inside this minute's swath (the extraction's rule)
    from matplotlib.path import Path as MPath
    cx, cy = np.meshgrid((ix + 0.5) * dx, (iy + 0.5) * dy)
    inside = MPath(strip(0, L)).contains_points(np.c_[cx.ravel(), cy.ravel()]).reshape(cx.shape)
    for i, j in zip(*np.nonzero(inside)):
        ax.add_patch(Rectangle((ix[j] * dx, iy[i] * dy), dx, dy, fc=PASSIVE, alpha=0.16, lw=0))
    # cells under the 60 one-second nadir points
    t = (np.arange(60) + 0.5) / 60 * L
    pts = np.outer(t, u)
    under = {(int(np.floor(px / dx)), int(np.floor(py / dy))) for px, py in pts}
    for a, b in under:
        ax.add_patch(Rectangle((a * dx, b * dy), dx, dy, fc=RADAR, alpha=0.85, lw=0))
    for x in ix * dx:
        ax.plot([x, x], [y0, y1], color=GRID, lw=0.35, zorder=1)
    for y in iy * dy:
        ax.plot([x0, x1], [y, y], color=GRID, lw=0.35, zorder=1)
    ax.add_patch(Polygon(strip(0, L), fill=False, ec=PASSIVE, lw=1.4, zorder=3))
    ax.add_patch(Polygon(strip(L, 1.24 * L), fill=False, ec=INK2, lw=1.0, ls=(0, (4, 3)), zorder=3))
    ax.plot(pts[:, 0], pts[:, 1], "o", ms=1.6, color=INK, zorder=4)
    ax.plot(*np.c_[np.zeros(2), 1.24 * L * u], color=INK, lw=0.6, zorder=2)

    # in-plot labels stay short; the key beside the map explains each mark
    a0, a1 = 0 * u + (left - 10) * n, L * u + (left - 10) * n
    ax.annotate("", xy=a1, xytext=a0, arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
    ax.text(*(0.5 * (a0 + a1) - 6 * n), f"60 s of flight \u2248 {L:.0f} km", ha="center", va="top",
            rotation=np.degrees(tilt), rotation_mode="anchor", color=INK)
    f0 = 1.02 * L * u + 10 * n
    ax.annotate("", xy=f0 + 40 * u, xytext=f0, arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
    ax.text(*(f0 + 6 * n), "flight", ha="left", va="bottom", color=INK)
    ax.text(*(1.12 * L * u + (right - 22) * n), "next\ndecision", ha="center", va="center",
            color=INK2)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) One decision on the weather grid (EarthCARE, plan view, to scale)")

    key.axis("off")
    key.set(xlim=(0, 1), ylim=(0, 1))
    rows = [
        (dict(fc=PASSIVE, alpha=0.16, ec=PASSIVE, lw=1.2),
         f"MSI swath of this minute, {X_EC.passive.swath_m / 1e3:.0f} km wide ({-left:.0f} km on one "
         f"side of nadir, {right:.0f} km on the other). The cloud and longwave inputs are means "
         f"(optical depth also a maximum) over the grid cells whose centres fall inside it "
         f"(median {n_swath:,} cells)."),
        (dict(fc=RADAR, alpha=0.85, lw=0),
         f"Cells under the 60 one-second sub-satellite points (dots). The CPR label is the maximum "
         f"precipitation over these cells (median {n_nadir} cells)."),
        (dict(fill=False, ec=INK2, lw=1.0, ls=(0, (4, 3))),
         "Next decision's swath. Its mean outgoing longwave is EarthCARE's forward-view input."),
        (dict(fc="white", ec=INK2, lw=0.8),
         f"One G5NR grid cell, {CELL_DEG}\u00b0 \u2248 7 km."),
    ]
    import textwrap
    y = 0.98
    for style, text in rows:
        key.add_patch(Rectangle((0.0, y - 0.075), 0.075, 0.06, clip_on=False, **style))
        wrapped = textwrap.fill(text, 42)
        key.text(0.11, y - 0.045, wrapped, va="top", ha="left", color=INK, fontsize=6.8,
                 linespacing=1.2)
        y -= 0.066 * (wrapped.count("\n") + 1) + 0.06


ORBIT = {"EarthCARE": "sun-synchronous orbit", "TRMM": "35\u00b0 orbit", "FY-3G": "50\u00b0 orbit"}


def satellite(ax, x, y, s=1.0):
    """A minimal spacecraft drawn with its nadir face at (x, y): a bus, two solar wings, a dish.

    Sizes are in km of the panel but chosen for legibility; the spacecraft is not to scale."""
    bw, bh = 46 * s, 34 * s                       # bus
    ax.add_patch(Rectangle((x - bw / 2, y), bw, bh, fc="white", ec=INK, lw=0.9, zorder=6))
    ax.plot([x - bw / 2, x + bw / 2], [y + 0.55 * bh] * 2, color=INK, lw=0.5, zorder=7)
    wl, wh, gap = 118 * s, 15 * s, 9 * s         # wings on struts, along the cross-track axis
    yc = y + bh / 2
    for side in (-1, 1):
        x0 = x + side * (bw / 2 + gap)
        x1 = x0 + side * wl
        ax.plot([x + side * bw / 2, x0], [yc, yc], color=INK, lw=0.9, zorder=6)
        ax.add_patch(Rectangle((min(x0, x1), yc - wh / 2), wl, wh, fc=INK2, ec=INK, lw=0.7,
                               zorder=6))
        for k in range(1, 4):                     # cell divisions
            xs = min(x0, x1) + k * wl / 4
            ax.plot([xs, xs], [yc - wh / 2, yc + wh / 2], color="white", lw=0.6, zorder=7)
    ax.add_patch(Wedge((x, y), 13 * s, 180, 360, fc=INK, lw=0, zorder=6))   # nadir-facing dish


def dimension(ax, a, b, y, color, text):
    """A width marker under the ground line: |<-- text -->| from a to b at height y."""
    if b - a > 1:
        ax.annotate("", xy=(b, y), xytext=(a, y),
                    arrowprops=dict(arrowstyle="|-|", color=color, lw=1.0,
                                    shrinkA=0, shrinkB=0, mutation_scale=2.5))
    else:
        ax.plot([a], [y], marker="o", ms=3.2, color=color)
    ax.text((a + b) / 2, y - 22, text, ha="center", va="top", color=INK, fontsize=6.8)


def panel_cross(ax, mission, label_passive, label_radar):
    """(b) Cross-track view looking along the flight direction. Beams and swaths are to scale on a
    flat Earth; the spacecraft glyph is enlarged."""
    h = mission.altitude_m / 1e3
    W = 560
    pl, pr = swath_edges(mission.passive, h)
    ax.add_patch(Rectangle((-W, -14), 2 * W, 14, fc=GRID, ec="none", alpha=0.55, zorder=0))
    ax.plot([-W, W], [0, 0], color=INK2, lw=0.8, zorder=1)
    ax.add_patch(Polygon([[0, h], [pl, 0], [pr, 0]], fc=PASSIVE, alpha=0.16, ec=PASSIVE, lw=0.8,
                         zorder=2))
    if mission.radar:
        rl, rr = swath_edges(mission.radar, h)
        ax.add_patch(Polygon([[0, h], [rl, 0], [rr, 0]], fc=RADAR, alpha=0.40, ec=RADAR, lw=0.8,
                             zorder=3))
        dimension(ax, rl, rr, -30, RADAR, f"{label_radar} radar, {mission.radar.swath_m / 1e3:.0f} km")
    else:
        ax.plot([0, 0], [0, h], color=RADAR, lw=2.0, zorder=3)
        dimension(ax, 0, 0, -30, RADAR, f"{label_radar} radar, nadir line only")
        ax.text(pr * 0.62 + 16, h * 0.42, f"{label_passive} tilted\n"
                f"{mission.passive.roll_deg:.1f}\u00b0 off nadir", ha="left", va="center",
                color=INK2, fontsize=6.6)
    extra = "" if mission.radar else f" (\u2212{-pl:.0f} to +{pr:.0f})"
    dimension(ax, pl, pr, -152, PASSIVE,
              f"{label_passive} imager, {mission.passive.swath_m / 1e3:.0f} km{extra}")
    # altitude, to scale, at the left edge
    xa = -W + 40
    ax.annotate("", xy=(xa, h), xytext=(xa, 0),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(xa + 14, h / 2, f"{h:.0f} km", rotation=90, ha="left", va="center", color=INK2,
            fontsize=6.6)
    satellite(ax, 0, h, s=1.6)
    ax.text(0, h + 128, mission.title, ha="center", va="bottom", color=INK, fontweight="bold")
    ax.text(0, h + 120, ORBIT[mission.title], ha="center", va="top", color=INK2, fontsize=6.6)
    ax.set(xlim=(-W, W), ylim=(-250, h + 185), aspect="equal")
    ax.axis("off")


def panel_time(ax, df):
    """(c) One real EarthCARE orbit: snapshots, sunlight, nadir rain and battery charge."""
    cost = BUDGETS[MAIN]
    month = df[df.g5_month == "2005-11"].reset_index(drop=True)
    sun = month.sun_before.to_numpy() - month.sun_before.iloc[0]
    want = (month[EARTHCARE.label_col] >= EARTHCARE.threshold).to_numpy()
    on = radar_on(want, sun, cost)
    lit = ~month.eclipse.to_numpy()
    charge, trace = 100.0, []                     # replay the charge minute by minute
    for k in range(len(month)):
        if k:
            charge = min(100.0, charge + lit[k - 1])
        if on[k]:
            charge -= cost
        trace.append(charge)
    trace = np.array(trace)
    # the orbit with the most charge movement among those with rain in both sun and shadow
    best, score = None, -1
    for o, g in month.groupby("orbit"):
        if len(g) < 88 or o == month.orbit.min():
            continue
        i = g.index.to_numpy()
        refused = int((want[i] & ~on[i]).sum())
        if want[i][lit[i]].any() and want[i][~lit[i]].any() and 2 <= refused <= 6:
            s = trace[i].max() - trace[i].min()
            if s > score:
                best, score = i, s
    i = best
    tmin = np.arange(len(i))
    ax.set(xlim=(-0.5, len(i) - 0.5), ylim=(-62, 112))
    # eclipse shading
    e = ~lit[i]
    for k in np.flatnonzero(e):
        ax.axvspan(k - 0.5, k + 0.5, ymin=0.355, ymax=1, color=SHADE, alpha=0.13, lw=0)
    ax.plot(tmin, trace[i], color=INK, lw=1.6, drawstyle="steps-mid")
    ax.set_ylabel("battery charge (%)")
    # strips below the axis: snapshots, rain at nadir, radar on
    steps = month.g5_step.to_numpy()[i]
    starts = np.r_[0, np.flatnonzero(np.diff(steps)) + 1]
    for a, b in zip(starts, np.r_[starts[1:], len(i)]):
        ax.add_patch(Rectangle((a - 0.5, -60), b - a, 14, fc="white", ec=INK2, lw=0.7))
        ax.text((a + b - 1) / 2, -53, f"snapshot {steps[a] - steps[0] + 1}" if b - a > 6 else "",
                ha="center", va="center", color=INK, fontsize=6.8)
    for k in np.flatnonzero(want[i]):
        ax.add_patch(Rectangle((k - 0.45, -40), 0.9, 12, fc=PASSIVE, lw=0))
    for k in np.flatnonzero(on[i]):
        ax.add_patch(Rectangle((k - 0.45, -24), 0.9, 12, fc=RADAR, lw=0))
    ax.text(-1.2, -34, "rain at nadir", ha="right", va="center", color=INK)
    ax.text(-1.2, -18, "radar on (oracle)", ha="right", va="center", color=INK)
    ax.text(-1.2, -53, "weather read", ha="right", va="center", color=INK)
    def longest(mask):                            # centre of the longest run of True
        edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
        runs = list(zip(edges[::2], edges[1::2]))
        a, b = max(runs, key=lambda r: r[1] - r[0])
        return (a + b - 1) / 2
    ax.text(longest(e), 104, "eclipse: no recharge", ha="center", va="center", color=INK)
    ax.text(longest(~e), 104, "sunlit: +1% per minute", ha="center", va="center", color=INK)
    for k in np.flatnonzero(want[i] & ~on[i]):
        ax.text(k, -24 + 6, "×", ha="center", va="center", color=INK, fontsize=7)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("minute of one EarthCARE orbit (November 2005 weather); "
                  "\u00d7 = rainy minute refused, charge too low")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(-0.5, len(i) - 0.5)
    ax.tick_params(axis="y", length=0)
    ax.yaxis.set_label_coords(-0.058, 0.68)
    ax.set_title("(c) Decisions in time: one minute per decision, a new weather snapshot every 30 minutes")
    return len(i), int(want[i].sum()), int(on[i].sum()), int(e.sum())


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    df = load(EARTHCARE.data_path, EARTHCARE)
    L, n_swath, n_nadir = geometry_stats(df.sort_values("decision"))
    fig = plt.figure(figsize=(7.16, 7.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.85, 1.55, 1.75], hspace=0.32, wspace=0.04)
    top = gs[0, :].subgridspec(1, 2, width_ratios=[2.15, 1.0], wspace=0.03)
    panel_plan(fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1]), L, n_swath, n_nadir)
    for k, (m, p, r) in enumerate([(X_EC, "MSI", "CPR"), (X_TRMM, "VIRS", "PR"),
                                   (X_FY3G, "MERSI-RM", "PMR")]):
        ax = fig.add_subplot(gs[1, k])
        panel_cross(ax, m, p, r)
        if k == 0:
            ax.set_title("(b) Sensors across the track, looking along the flight path (to scale; "
                         "spacecraft enlarged)", loc="left", x=0.0)
    info = panel_time(fig.add_subplot(gs[2, :]), df)
    out = ROOT / "docs" / "baseline_paper" / "figures" / "dataset_schematic.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"wrote {out}; {L:.1f} km/decision, swath cells {n_swath}, nadir cells {n_nadir}; "
          f"orbit minutes/rainy/on/eclipse = {info}")


if __name__ == "__main__":
    main()
