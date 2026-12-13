import numpy as np
import pandas as pd

from healloop.data.clean import Cleaner, _hampel_causal
from healloop.data.features import _rolling_slope, build_features
from healloop.data.ingest import load_subset
from healloop.data.validate import fit_ranges, inject_gaps, validate


def _fd001_small(n_units=8):
    tr, te = load_subset("FD001")
    return tr[tr["unit"] <= n_units].copy(), te[te["unit"] <= n_units].copy()


def test_ingest_shapes_and_rul():
    tr, te = load_subset("FD001")
    assert tr["unit"].nunique() == 100 and te["unit"].nunique() == 100
    last = tr.sort_values("cycle").groupby("unit").tail(1)
    assert (last["rul"] == 0).all()                      # run to failure
    assert (te.groupby("unit")["rul"].min() > 0).all()   # test stops before failure


def test_validation_quarantines_bad_rows():
    tr, _ = _fd001_small()
    bad = pd.concat([tr, tr.iloc[[5]]])                  # duplicate cycle
    bad.loc[bad.index[0], "s2"] = 1e6                    # absurd reading
    ok, q, rep = validate(bad, fit_ranges(tr))
    assert rep.rows_quarantined == 2
    assert set(q["reason"]) == {"duplicate_cycle", "out_of_range:s2"}


def test_gaps_are_filled_and_long_gaps_flagged():
    tr, _ = _fd001_small()
    cl = Cleaner(1).fit(tr)
    gappy = inject_gaps(tr, frac=0.02, seed=1)
    out = cl.transform(gappy)
    assert not out[cl.sensors].isna().any().any()
    long_gap = tr.copy()
    long_gap.loc[(long_gap["unit"] == 1) & long_gap["cycle"].between(50, 70), "s2"] = np.nan
    out2 = cl.transform(long_gap)
    assert out2.loc[(out2["unit"] == 1) & out2["cycle"].between(58, 62), "dq_flag"].eq(1).all()


def test_hampel_clamps_spike_only():
    x = np.r_[np.random.default_rng(0).normal(0, 1, 50), 40.0, np.random.default_rng(1).normal(0, 1, 20)]
    y, n = _hampel_causal(x)
    assert n >= 1 and abs(y[50]) < 5


def test_flat_sensors_dropped_by_rule():
    tr, _ = load_subset("FD001")
    cl = Cleaner(1).fit(tr)
    for s in ("s1", "s5", "s10", "s16", "s18", "s19"):
        assert s in cl.dropped


def test_features_are_causal():
    """Features at cycle c must not change when cycles after c are removed (no look-ahead)."""
    tr, _ = _fd001_small(3)
    cl = Cleaner(1).fit(tr)
    full = build_features(cl.transform(tr), cl.sensors)
    cut = build_features(cl.transform(tr[tr["cycle"] <= 60]), cl.sensors)
    a = full[full["cycle"] <= 60].reset_index(drop=True)
    b = cut.reset_index(drop=True)
    cols = [c for c in b.columns if c not in ("subset",)]
    pd.testing.assert_frame_equal(a[cols], b[cols], check_dtype=False, atol=1e-9)


def test_rolling_slope_matches_polyfit():
    y = np.arange(40, dtype=float) * 0.5 + 3
    assert np.allclose(_rolling_slope(y, 10)[15:], 0.5)
