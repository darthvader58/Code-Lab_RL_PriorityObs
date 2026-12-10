"""The radar battery: when it can fire, when it recharges, and how the gate threshold is set."""
import unittest

import numpy as np
import pandas as pd

from baselines.battery import (BUDGETS, add_battery_columns, gate, in_eclipse, radar_on,
                               threshold_for)


def slow_radar_on(want, sunlit, cost):
    """The definition, one minute at a time: fire if charged, then recharge if sunlit."""
    charge, on = 100., []
    for w, sun in zip(want, sunlit):
        fire = bool(w) and charge >= cost - 1e-9
        charge -= cost * fire
        charge = min(100., charge + float(sun))
        on.append(fire)
    return np.array(on)


def frame(sunlit):
    sunlit = np.asarray(sunlit, bool)
    return pd.DataFrame({"sun_before": np.r_[0, np.cumsum(sunlit)[:-1]].astype(float),
                         "orbit": np.arange(len(sunlit)) // 92})


class BatteryTests(unittest.TestCase):
    def test_matches_minute_by_minute_definition(self):
        rng = np.random.default_rng(1)
        sunlit = np.arange(5000) % 92 < 58
        f = frame(sunlit)
        for cost in (5., 3.2, 2.5, .6):
            for p in (.05, .3, 1.):
                want = rng.random(5000) < p
                np.testing.assert_array_equal(radar_on(want, f.sun_before, cost),
                                              slow_radar_on(want, sunlit, cost))

    def test_no_recharge_in_eclipse(self):
        on = radar_on(np.ones(200, bool), np.zeros(200), 5.)
        self.assertEqual(on.sum(), 20)                 # one full battery, then nothing
        self.assertTrue(on[:20].all())

    def test_always_wanting_radar_gives_the_nominal_minutes_per_orbit(self):
        sunlit = np.arange(92 * 1000) % 92 < 58
        f = frame(sunlit)
        for minutes, cost in BUDGETS.items():
            on = radar_on(np.ones(len(f), bool), f.sun_before, cost)
            self.assertAlmostEqual(on.sum() / 1000, minutes, delta=.75)

    def test_unscored_minutes_still_charge_the_battery(self):
        f = frame(np.ones(400, bool))
        kept = f.iloc[np.r_[0:40, 300:340]]
        on = radar_on(np.ones(80, bool), kept.sun_before, 5.)
        self.assertGreaterEqual(on[40:].sum(), 20)     # recharged during the gap

    def test_threshold_is_label_free_and_spends_the_energy(self):
        rng = np.random.default_rng(0)
        f = frame(np.arange(20000) % 92 < 58)
        s = rng.random(20000)
        th = threshold_for(s, f, 5.)
        used = radar_on(s >= th, f.sun_before, 5.).sum()
        most = radar_on(np.ones(20000, bool), f.sun_before, 5.).sum()
        self.assertGreaterEqual(used, .97 * most)
        self.assertGreater(th, 0.5)                    # still selective

    def test_gate_rejects_unsorted_rows(self):
        f = frame(np.ones(50, bool)).iloc[::-1]
        with self.assertRaises(ValueError):
            gate(np.ones(50), f, 0.5, 5.)

    def test_eclipse_geometry(self):
        t = pd.Series(pd.to_datetime(["2025-03-20 12:00"] * 2, utc=True))
        # At the equinox, noon at Greenwich is full sun; the far side of the Earth is in shadow.
        self.assertEqual(in_eclipse(t, [0, 0], [0, 180], 400).tolist(), [False, True])
        # Just past the terminator a satellite at 400 km still sees the sun.
        self.assertEqual(in_eclipse(t, [0, 0], [100, 120], 400).tolist(), [False, True])

    def test_add_battery_columns(self):
        n = 400
        df = pd.DataFrame({"time": pd.date_range("2025-06-01", periods=n, freq="min", tz="UTC"),
                           "lat": 30 * np.sin(2 * np.pi * np.arange(n) / 92),
                           "lon": (np.arange(n) * 3.7) % 360 - 180})
        out = add_battery_columns(df, 400)
        self.assertEqual(out.orbit.nunique(), 5)
        self.assertEqual(out.sun_before.iloc[0], 0)
        self.assertTrue(out.sun_before.is_monotonic_increasing)
        self.assertTrue(.2 < out.eclipse.mean() < .5)


if __name__ == "__main__":
    unittest.main()
