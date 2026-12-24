"""NeQuick G against the benchmark of the JRC reference implementation (EUPL v1.2)."""

import os

import pytest

from gnsslab import nequick as nq

HERE = os.path.join(os.path.dirname(__file__), "data")

pytestmark = pytest.mark.skipif(not nq.available(), reason="NeQuick G data files missing")


@pytest.mark.parametrize("name", ["benchmarkHigh", "benchmarkMid", "benchmarkLow"])
def test_benchmark(name):
    lines = open(os.path.join(HERE, name)).read().split("\n")
    ai = [float(x) for x in lines[0].split()]
    n = 0
    for line in lines[1:]:
        v = line.split()
        if len(v) < 9:
            continue
        m, ut, lon1, lat1, h1, lon2, lat2, h2, ref = map(float, v)
        got = nq.stec(ai, int(m), ut, (lat1, lon1, h1), (lat2, lon2, h2))
        assert got == pytest.approx(ref, abs=1e-4)
        n += 1
    assert n == 36


def test_modip_and_az():
    assert nq.modip(90.0, 0.0) == 90.0
    assert -90 < nq.modip(50.0, 7.0) < 90
    assert nq.effective_ionisation([0, 0, 0], 40.0) == 63.7
    assert nq.effective_ionisation([1000, 0, 0], 40.0) == 400.0


def test_delay_for_is_cached_and_scaled():
    ai = {"ai0": 130.0, "ai1": -0.26, "ai2": -0.0073}
    rx, sat = (50.0, 7.0, 100.0), (30.0, 10.0, 23.2e6)
    d1 = nq.delay_for(ai, rx, sat, 2448, 300000.0)
    d5 = nq.delay_for(ai, rx, sat, 2448, 300000.0, f_hz=1176.45e6)
    assert d1 > 0 and d5 / d1 == pytest.approx((1575.42 / 1176.45) ** 2)


def test_delay_for_absurd_input_gives_zero():
    """A solution gone astray must not raise (live run ended with OverflowError)."""
    ai = {"ai0": 130.0, "ai1": -0.26, "ai2": -0.007}
    sat = (20.0, 10.0, 23.2e6)
    assert nq.delay_for(ai, (50.0, 7.0, 100.0), sat, 10**9, 0.0) == 0.0
    assert nq.delay_for(ai, (50.0, 7.0, 100.0), sat, 2400, float("nan")) == 0.0
    assert nq.delay_for(ai, (50.0, 7.0, 5e7), sat, 2400, 1000.0) == 0.0


def test_all_systems_use_nequick_once_received():
    """GPS too (L1 and, scaled, L2C); BeiDou keeps its BDGIM; without a week Klobuchar."""
    from gnsslab import cnav
    from gnsslab import navigation as nv
    from gnsslab import position as po
    lla = (50.0, 7.0, 100.0)
    rx, tow = po.lla_to_ecef(*lla), 345600.0 + 79200.0                # 22 h UT
    ai = {"ai0": 78.0, "ai1": 0.105, "ai2": -0.0032}
    eph = max((nv.example_ephemeris(p, nv.toe_for(tow), 2448) for p in range(1, 33)),
              key=lambda e: po.azimuth_elevation(rx, po.satellite_position(e, tow))[1])

    eph["week"] = 2448

    def iono(eph, **models):
        def model(**kw):
            return po.sat_model(eph, tow, rx, po.Corrections(troposphere=False, **kw),
                                nv.EXAMPLE_IONO_UTC, lla)
        m = model(**models)
        want = nq.delay_for(ai, lla, po.ecef_to_lla(m.sat), 2448, tow)
        return m.model - model(ionosphere=False).model, want
    d, want = iono(eph, nequick=ai)
    assert d == pytest.approx(want, abs=0.02) and 0.2 < d < 1.4
    assert iono(eph)[0] > 1.45                       # Klobuchar's night value: 5 ns
    l2 = max((cnav.example_ephemeris(p, nv.toe_for(tow), 2448, "l2c") for p in range(1, 33)),
             key=lambda e: po.azimuth_elevation(rx, po.satellite_position(e, tow))[1])
    l2["week"] = 2448
    d, want = iono(l2, nequick=ai)
    assert d == pytest.approx(want * (1575.42 / 1227.6) ** 2, abs=0.03)
    assert iono(dict(eph, week=None), nequick=ai)[0] == pytest.approx(iono(eph)[0], abs=1e-6)
