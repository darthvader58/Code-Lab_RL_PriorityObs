"""Data loading, splits, policies and metrics.

Definitions follow docs/baseline_paper/05_baselines.md: a policy produces a score per decision; the
gate turns the radar on at scores at or above a threshold *while the battery has charge*
(battery.py). The threshold is set on validation scores and applied unchanged to the test block.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

from .battery import BUDGETS, CURVE, add_battery_columns, gate, radar_on, threshold_for, usage

G5NR_T0 = pd.Timestamp("2005-05-15 21:30")     # G5NR inst30mn axis, step 0
SEED = 0


# ---- data ------------------------------------------------------------------------------------

def load(path, mission):
    """Read an enriched dataset and add the columns every experiment needs."""
    df = pd.read_parquet(path)
    df["g5_time"] = G5NR_T0 + pd.to_timedelta(df["g5_step"] * 30, unit="min")
    df["g5_month"] = df["g5_time"].dt.strftime("%Y-%m")
    df["g5_day"] = df["g5_time"].dt.floor("D")
    sh = 2 * np.pi * df["solar_hour"] / 24
    df["sin_sh"], df["cos_sh"] = np.sin(sh), np.cos(sh)
    df["is_day"] = (df["solar_hour"] >= 6) & (df["solar_hour"] < 18)
    df = df.sort_values("decision").reset_index(drop=True)
    return add_battery_columns(df, mission.altitude_km)


def valid(df, col):
    """Rows where target `col` is usable: validity flag set (if present) and finite."""
    ok = df[col].notna() & np.isfinite(df[col])
    if f"{col}_valid" in df:
        ok &= df[f"{col}_valid"].astype(bool)
    return ok


def blocked_split(df, mission):
    """Train/val/test by G5NR month, dropping one weather step on each side of every boundary."""
    part = pd.Series("drop", index=df.index)
    for name, months in (("train", mission.train_months), ("val", mission.val_months),
                         ("test", mission.test_months)):
        part[df["g5_month"].isin(months)] = name
    steps = df["g5_step"]
    for a, b in (("train", "val"), ("val", "test")):
        last_a, first_b = steps[part == a].max(), steps[part == b].min()
        part[steps.isin([last_a, first_b])] = "drop"
    return part


def random_split(df, frac_test=0.3, frac_val=0.1, seed=SEED):
    """Row-level random split (the leaky comparison in E1)."""
    u = np.random.default_rng(seed).random(len(df))
    return pd.Series(np.where(u < frac_test, "test", np.where(u < frac_test + frac_val, "val",
                                                                 "train")), index=df.index)


@dataclass(frozen=True)
class SeasonalFold:
    """One weather-month holdout. Indices refer to the original loaded frame."""
    held_out_month: str
    train_months: tuple
    train_index: pd.Index
    test_index: pd.Index
    dropped_index: pd.Index
    buffer_steps: tuple

    def frames(self, df, columns=()):
        # Boundaries are defined before filtering invalid labels or geographic strata.
        ok = pd.Series(True, index=df.index)
        for col in columns:
            ok &= valid(df, col)
        return (df.loc[self.train_index.intersection(df.index[ok], sort=False)],
                df.loc[self.test_index.intersection(df.index[ok], sort=False)])


def seasonal_folds(df):
    """Eight G5NR folds, Feb 2006 joined to Jan; purge both sides of each holdout edge.

    This is seasonal interpolation, not forward-only forecasting. No label or feature value
    determines fold membership. The four-step exclusion matches the original E2 protocol.
    """
    month = df["g5_month"].replace({"2006-02": "2006-01"})
    months = tuple(sorted(month.unique()))
    expected = tuple(pd.period_range("2005-06", "2006-01", freq="M").astype(str))
    if months != expected:
        raise ValueError(f"expected eight weather months {expected}, got {months}")
    if not df.index.is_unique:
        raise ValueError("seasonal fold indices must be unique")
    for m in months:
        held = month == m
        lo, hi = df.loc[held, "g5_step"].agg(["min", "max"])
        steps = (int(lo - 1), int(lo), int(hi), int(hi + 1))
        buffer = df["g5_step"].isin(steps)
        yield SeasonalFold(m, tuple(x for x in months if x != m),
                           df.index[~held & ~buffer], df.index[held & ~buffer],
                           df.index[buffer], steps)


def fit_seasonal_policy(policy, train, test, label):
    """Fit the entire pipeline only on seven training months; calibrate on training scores.

    The threshold set from these in-sample scores needs no held-out labels but may be a little off
    in a new month; the battery is enforced there regardless.
    """
    if len(train.index.intersection(test.index)):
        raise ValueError("training and held-out rows overlap")
    policy.fit(train, label(train))
    return policy, policy.score(train), policy.score(test)


# ---- policies --------------------------------------------------------------------------------

def _lr(features):
    pre = ColumnTransformer([("x", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler())]), features)])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000))])


def make_model(kind, features, seed=SEED):
    """Fitted-model factory for learned policies. Every model exposes predict_proba on a frame."""
    if kind == "lr":
        return _lr(features)
    if kind == "lgbm":                  # NaN handled natively
        return Pipeline([("sel", ColumnTransformer([("x", "passthrough", features)],
                                                   verbose_feature_names_out=False)),
                         ("lgbm", LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                                 num_leaves=31, subsample=0.8, subsample_freq=1,
                                                 colsample_bytree=0.9, random_state=seed,
                                                 n_jobs=-1, verbose=-1))])
    if kind == "mlp":
        pre = ColumnTransformer([("x", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler())]), features)])
        return Pipeline([("pre", pre), ("mlp", MLPClassifier((64, 64), max_iter=200,
                                                             early_stopping=True,
                                                             random_state=seed))])
    raise ValueError(kind)


class LearnedPolicy:
    def __init__(self, kind, features, seed=SEED):
        self.kind, self.features = kind, list(features)
        self.model = make_model(kind, self.features, seed)

    def fit(self, X, y):
        self.model.fit(X[self.features], y)
        return self

    def score(self, X):
        return self.model.predict_proba(X[self.features])[:, 1]


class RandomPolicy:
    kind = "random"

    def __init__(self, seed=SEED):
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        return self

    def score(self, X):
        return self.rng.random(len(X))


class LatitudeBandPolicy:
    """P3: score = training positive rate of the decision's latitude band (5° bands)."""
    kind = "lat_band"

    def __init__(self, width=5.0, seed=SEED):
        self.width, self.rng = width, np.random.default_rng(seed)

    def _band(self, X):
        return np.floor(X["lat"].to_numpy() / self.width)

    def fit(self, X, y):
        self.rate = pd.Series(np.asarray(y, float)).groupby(self._band(X)).mean().to_dict()
        self.fallback_rate = float(np.mean(y))
        return self

    def score(self, X):
        s = np.array([self.rate.get(b, self.fallback_rate) for b in self._band(X)])
        return s + 1e-9 * self.rng.random(len(s))      # break ties


class SingleFeaturePolicy:
    """P4: tautot_mean by day, -cldtmp_mean by night, each mapped to its training ECDF so the two
    regimes share one score scale."""
    kind = "threshold"

    def fit(self, X, y):
        self.day_ref = np.sort(X.loc[X["is_day"], "tautot_mean"].dropna().to_numpy())
        self.night_ref = np.sort(-X.loc[~X["is_day"], "cldtmp_mean"].dropna().to_numpy())
        return self

    @staticmethod
    def _ecdf(ref, v):
        out = np.searchsorted(ref, v, side="right") / max(len(ref), 1)
        return np.where(np.isnan(v), -1.0, out)

    def score(self, X):
        day = X["is_day"].to_numpy()
        s = np.empty(len(X))
        s[day] = self._ecdf(self.day_ref, X.loc[day, "tautot_mean"].to_numpy())
        s[~day] = self._ecdf(self.night_ref, -X.loc[~day, "cldtmp_mean"].to_numpy())
        return s


class SwitchedPolicy:
    """Day/night switch: one learned policy for day decisions, another for night (E5)."""

    def __init__(self, day_policy, night_policy):
        self.day, self.night = day_policy, night_policy

    def fit(self, X, y):
        y = np.asarray(y)
        d = X["is_day"].to_numpy()
        self.day.fit(X[d], y[d])
        self.night.fit(X[~d], y[~d])
        return self

    def score(self, X):
        d = X["is_day"].to_numpy()
        s = np.empty(len(X))
        s[d] = self.day.score(X[d])
        s[~d] = self.night.score(X[~d])
        return s


# ---- metrics ---------------------------------------------------------------------------------

def gate_metrics(fire, y, r, scores=None):
    """Capture, mass-capture, precision, lift and duty of a firing pattern (and AUC, AP)."""
    fire, y = np.asarray(fire, bool), np.asarray(y, bool)
    r = np.clip(np.nan_to_num(np.asarray(r, float)), 0, None)
    out = {"duty": fire.mean() if len(y) else np.nan,
           "capture": fire[y].mean() if y.any() else np.nan,
           "mass_capture": r[fire].sum() / r.sum() if r.sum() else np.nan,
           "precision": y[fire].mean() if fire.any() else np.nan,
           "base_rate": y.mean() if len(y) else np.nan}
    out["lift"] = out["capture"] / out["duty"] if out["duty"] else np.nan
    if scores is not None:
        out["auc"] = roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan
        out["ap"] = average_precision_score(y, scores) if y.any() else np.nan
    return out


def fires(s_cal, cal, s_test, test, minutes):
    """Run the battery gate: threshold from calibration rows, radar on/off for the test rows."""
    cost = CURVE[minutes]
    return gate(s_test, test, threshold_for(s_cal, cal, cost), cost)


def oracle_fires(y, test, minutes):
    """P8: knows the rain. Firing on every rainy minute the battery allows catches the most rainy
    minutes possible: all are worth the same and waiting can only waste charge at the cap."""
    return radar_on(y, test["sun_before"].to_numpy(), CURVE[minutes])


def evaluate(policy, train, val, test, label, mass_col, budgets=tuple(BUDGETS)):
    """Fit on train, set each budget's threshold on val, score test; mass-capture is weighted by
    `mass_col`. Budgets are radar minutes per orbit (battery.py). Returns (rows, test scores)."""
    policy.fit(train, label(train))
    s_val, s_test = policy.score(val), policy.score(test)
    y, r = label(test), test[mass_col].to_numpy()
    rows = []
    for b in budgets:
        fire = fires(s_val, val, s_test, test, b)
        rows.append({"budget": b, **gate_metrics(fire, y, r, s_test), **usage(fire, test)})
    return rows, s_test


def oracle_rows(test, label, mass_col, budgets=tuple(BUDGETS)):
    y, r = label(test), test[mass_col].to_numpy()
    rows = []
    for b in budgets:
        fire = oracle_fires(y, test, b)
        rows.append({"budget": b, **gate_metrics(fire, y, r, y.astype(float)), **usage(fire, test)})
    return rows
