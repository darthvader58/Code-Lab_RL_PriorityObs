"""The radar's energy budget: a battery that recharges only in sunlight.

Why a battery and not a duty cycle: a spacecraft radar draws on stored energy that the solar arrays
replace each orbit, so a gate cannot borrow radar time from a quiet week. A threshold that fires on
20% of a month's minutes is no such limit: it can run the radar for nearly half of a single orbit.

Model, in percent of full charge, at the benchmark's one-minute step:
  - a radar minute uses `cost` percent;
  - every sunlit minute returns 1 percent, eclipse minutes return nothing;
  - the radar is refused while charge < cost; charge is capped at 100 and starts full.

Charge 5 / recharge 1 are the values of JPL's smart-sensing simulations (Candela et al. 2022), which
choose them to give a 20% duty cycle. Adding eclipse leaves 20% of the *sunlit* minutes, about 11 of
each 92-minute orbit. This is a scenario for a power-limited radar, not a property of EarthCARE or
TRMM, whose own radars had the power to run almost continuously. See 05_baselines.md §5.3.
"""
import numpy as np
import pandas as pd

# Radar minutes per orbit (the average the battery can sustain) -> percent of charge per radar minute.
# 58 sunlit minutes / cost = minutes per orbit; the three missions average 58-60 sunlit minutes.
BUDGETS = {11: 5.0, 18: 3.2, 23: 2.5}
MAIN = 11
CURVE = {m: BUDGETS.get(m, 58 / m) for m in (2, 4, 6, 8, 11, 14, 18, 23, 30, 40, 50, 60, 75, 92)}
SPEND = 0.98                    # a threshold must use at least this share of the usable energy
EARTH_KM = 6371.0


def in_eclipse(time, lat, lon, altitude_km):
    """True where the satellite is in the Earth's shadow (sun below its own horizon)."""
    t = pd.to_datetime(pd.Series(np.asarray(time)), utc=True)
    n = ((t - pd.Timestamp("2000-01-01 12:00", tz="UTC")).dt.total_seconds() / 86400).to_numpy()
    g = np.radians(357.528 + 0.9856003 * n)
    lam = np.radians(280.46 + 0.9856474 * n + 1.915 * np.sin(g) + 0.02 * np.sin(2 * g))
    eps = np.radians(23.439 - 4e-7 * n)
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    hour = np.radians((280.46061837 + 360.98564736629 * n) % 360 + np.asarray(lon, float)) - ra
    phi = np.radians(np.asarray(lat, float))
    sin_elev = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(hour)
    return sin_elev < -np.sqrt(1 - (EARTH_KM / (EARTH_KM + altitude_km)) ** 2)


def add_battery_columns(df, altitude_km):
    """Add `eclipse`, `orbit` (ascending-node crossings) and `sun_before` (sunlit minutes so far).

    Computed on every minute of the mission, so filtered or held-out rows still charge the battery.
    """
    lat = df["lat"].to_numpy()
    df["eclipse"] = in_eclipse(df["time"], lat, df["lon"], altitude_km)
    df["orbit"] = np.cumsum(np.r_[False, (lat[:-1] < 0) & (lat[1:] >= 0)])
    return reset_sun(df)


def reset_sun(df):
    """Recount sunlight over the rows of `df` alone: the clock stops outside them (E12's band)."""
    df["sun_before"] = np.r_[0, np.cumsum(~df["eclipse"].to_numpy())[:-1]].astype(float)
    return df


def radar_on(want, sun_before, cost):
    """Which of the wanted minutes the battery can power, in time order."""
    want = np.asarray(want, bool)
    on = np.zeros(len(want), bool)
    idx = np.flatnonzero(want)
    sun = np.asarray(sun_before, float)[idx].tolist()
    charge, last = 100.0, None
    for i, s in zip(idx.tolist(), sun):      # charge only matters at minutes the gate wants
        if last is not None:
            charge = min(100.0, charge + s - last)
        last = s
        if charge >= cost - 1e-9:
            on[i] = True
            charge -= cost
    return on


def gate(scores, frame, threshold, cost):
    """Radar on/off for every row of a time-ordered frame."""
    sun = frame["sun_before"].to_numpy()
    if (np.diff(sun) < 0).any():
        raise ValueError("rows must be in time order")
    return radar_on(np.asarray(scores) >= threshold, sun, cost)


def threshold_for(scores, frame, cost):
    """The strictest threshold that still spends the battery, on calibration rows; needs no labels.

    Too low and charge runs out on poor minutes; too high and charge goes unused. Bisects over the
    sorted scores for the highest threshold using >= SPEND of what an always-on radar would use.
    """
    scores = np.asarray(scores, float)
    need = SPEND * gate(scores, frame, -np.inf, cost).sum()
    ordered = np.sort(scores)
    lo, hi = 0, len(ordered)                 # ordered[lo] always spends enough
    while hi - lo > max(1, len(ordered) // 5000):
        mid = (lo + hi) // 2
        if gate(scores, frame, ordered[mid], cost).sum() >= need:
            lo = mid
        else:
            hi = mid
    return ordered[lo]


def usage(on, frame):
    """Radar minutes per orbit (first and last, usually partial, left out): mean, p95, maximum."""
    per = pd.Series(np.asarray(on)).groupby(frame["orbit"].to_numpy()).sum().iloc[1:-1]
    return {"minutes_per_orbit": per.mean(), "minutes_p95": per.quantile(.95),
            "minutes_max": per.max()}
