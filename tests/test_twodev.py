"""Stage 16: two HackRFs, one position (tie of the second stream to the first)."""
import numpy as np
import pytest

from gnsslab import navigation as nv
from gnsslab import position as po
from gnsslab import twodev

T_START = 345600.0 + 3600.0
WEEK = 2448


def _channel(prn, rx, eps, start_s, fs, duration=60.0, period=0.1, l2c=False,
             eps_rate=0.0, delay_m=0.0, iono=None):
    """Channel of a receiver whose clock runs fast by eps (+ eps_rate per second:
    a crystal still warming up) and whose stream starts at the GPS time
    T_START + start_s (sample 0); delay_m delays the signal (hardware)."""
    eph = nv.example_ephemeris(prn, nv.toe_for(T_START), WEEK)
    if l2c:
        from gnsslab import cnav
        eph = cnav.example_ephemeris(prn, nv.toe_for(T_START), WEEK, "l2c")
        prn = prn + po.L2C_ID
    t_true = T_START + start_s + np.linspace(-1.0, duration + 1.0, 800)
    tsv = np.array([po.signal_time(eph, rx, t, iono)[0] for t in t_true])
    k_sv = np.arange(np.ceil(tsv[0] / period), np.floor(tsv[-1] / period)) * period
    t_at = np.interp(k_sv, tsv, t_true)              # true receive time of each period
    tau = t_at - T_START - start_s + delay_m / 299792458.0
    sample = (tau * (1.0 + eps) + 0.5 * eps_rate * tau ** 2) * fs
    ok = (sample >= 0) & (sample <= duration * fs)
    sample, k_sv = sample[ok], k_sv[ok]
    return po.Channel(prn, eph, sample, np.ones(len(sample), bool), 0, float(k_sv[0]),
                      period_s=period)


def _visible(rx, n):
    els = []
    for prn in range(1, 33):
        eph = nv.example_ephemeris(prn, nv.toe_for(T_START), WEEK)
        _, _, el = po.signal_time(eph, rx, T_START, atmosphere=False)
        if el > 10:
            els.append((el, prn))
    return [p for _, p in sorted(els, reverse=True)[:n]]


@pytest.fixture(scope="module")
def scene():
    f = po.maidenhead_square("JN58")
    rx = po.lla_to_ecef(f["lat"], f["lon"], 80.0)
    return rx, _visible(rx, 7)


def _fix(chans, fs, rx):
    sols = po.positions(chans, fs, 2.0)
    assert sols
    return max(np.linalg.norm(s.ecef - rx) for s in sols)


def test_free_running_clocks(scene):
    """Two crystals, 0.8 ppm apart, B starts 3.2 ms later: the tie finds both, and
    A's four satellites plus B's two give one position."""
    rx, prns = scene
    fs_a, fs_b = 4e6, 20e6
    a = [_channel(p, rx, 0.5e-6, 0.0, fs_a, l2c=True) for p in prns[:4]]
    b = [_channel(p, rx, -0.3e-6, 0.0032, fs_b) for p in prns[4:6]]
    tie = twodev.estimate(a, b, fs_a, fs_b)
    assert tie.rate_ppm == pytest.approx(-0.8, abs=0.01)
    # t_B = t_A + Δ: B's clock reads 3.2 ms less at the same moment
    assert tie.delta0_s == pytest.approx(-0.0032, abs=2e-7)
    assert tie.spread_m < 1.0
    joint = twodev.joint_channels(a, b, tie, fs_a, fs_b)
    assert [k.device for k in joint] == [0, 0, 0, 0, 1, 1]
    assert _fix(joint, fs_a, rx) < 1.0


def test_synchronised_clocks(scene):
    """Common clock: only the start offset is estimated."""
    rx, prns = scene
    a = [_channel(p, rx, 0.4e-6, 0.0, 4e6) for p in prns[:3]]
    b = [_channel(p, rx, 0.4e-6, -0.0005, 4e6, l2c=True) for p in prns[3:6]]
    tie = twodev.estimate(a, b, 4e6, 4e6, sync=True)
    assert tie.sync and tie.rate == 0.0
    assert tie.delta0_s == pytest.approx(0.0005 * (1 + 0.4e-6), abs=2e-7)
    assert _fix(twodev.joint_channels(a, b, tie, 4e6, 4e6), 4e6, rx) < 1.0
    assert "common clock" in tie.text()


def test_sync_claimed_but_clocks_differ(scene):
    """--sync with two free-running crystals: the constant offset does not fit, and
    the tie says so."""
    rx, prns = scene
    a = [_channel(p, rx, 0.4e-6, 0.0, 4e6) for p in prns[:4]]
    b = [_channel(p, rx, 0.2e-6, 0.0, 4e6, l2c=True) for p in prns[4:6]]
    tie = twodev.estimate(a, b, 4e6, 4e6, sync=True)
    assert tie.spread_m > 100
    assert "not synchronised" in tie.text()


def test_too_few_satellites(scene):
    rx, prns = scene
    a = [_channel(p, rx, 0.0, 0.0, 4e6) for p in prns[:3]]
    b = [_channel(p, rx, 0.0, 0.0, 4e6, l2c=True) for p in prns[3:4]]
    assert twodev.estimate(a, b, 4e6, 4e6) is None


def test_carrier_in_the_clock_of_a(scene):
    """The carrier of B is moved by δ·f, so B's Dopplers fit A's crystal."""
    rx, prns = scene
    k = _channel(prns[0], rx, 0.0, 0.0, 4e6)
    k = po.replace(k, f_carrier=np.full(len(k.sample), 100.0),
                   carrier_phase=np.zeros(len(k.sample)))
    tie = twodev.Tie(0.0, -0.2e-6)
    m = twodev.to_frame(k, tie, 4e6, 4e6)
    assert m.f_carrier[0] == pytest.approx(100.0 - 0.2e-6 * 1575.42e6)
    assert m.device == 1


def test_drift_per_serial(tmp_path):
    """Each HackRF keeps its own crystal value; the top level stays as it was."""
    from gnsslab import drift
    f = str(tmp_path / "drift.json")
    assert drift.store(0.348, "live", f)
    assert drift.store(0.186, "live", f, serial="b1")
    assert drift.load(f)["drift_ppm"] == 0.348
    assert drift.load(f, "b1")["drift_ppm"] == 0.186
    assert drift.load(f, "new")["drift_ppm"] == 0.348         # not seen yet: fallback
    assert drift.store(0.35, "x.bin", f)                     # top level keeps the devices
    assert drift.load(f, "b1")["drift_ppm"] == 0.186
    assert "HackRF …b1" in drift.start_offset(f, "b1")["offset_source"]


def test_crystal_still_warming_up(scene):
    """21 December 2026: the crystal of the second HackRF changed its rate during
    the run. A line over the whole recording lags; the tie over 60 s together
    with the remaining offset in the solution keeps the position."""
    rx, prns = scene
    a = [_channel(p, rx, 0.3e-6, 0.0, 4e6, duration=240.0, l2c=True) for p in prns[:4]]
    b = [_channel(p, rx, 0.1e-6, 0.001, 4e6, duration=240.0, eps_rate=1e-10)
         for p in prns[4:7]]
    line = twodev.estimate(a, b, 4e6, 4e6, window_s=0)
    tie = twodev.estimate(a, b, 4e6, 4e6)
    assert line.spread_m > 50
    assert tie.spread_m < 5
    # the remaining offset in the solution takes up even the lagging line …
    assert _fix(twodev.joint_channels(a, b, line, 4e6, 4e6), 4e6, rx) < 1
    # … and with the 60-s tie it is small (the filter keeps it as a slow mean)
    sols = po.positions(twodev.joint_channels(a, b, tie, 4e6, 4e6), 4e6, 5.0)
    assert max(abs(s.dev_m) for s in sols) < 10      # 10× the real warm-up
    assert max(np.linalg.norm(s.ecef - rx) for s in sols) < 1


def test_remaining_offset_of_the_second_hackrf(scene):
    """A delay of the second band that the tie did not see (here: B channels
    tied with the delay, then 25 m more) is estimated in the solution."""
    rx, prns = scene
    a = [_channel(p, rx, 0.3e-6, 0.0, 4e6, l2c=True) for p in prns[:4]]
    b = [_channel(p, rx, 0.3e-6, 0.0, 4e6) for p in prns[4:7]]
    tie = twodev.estimate(a, b, 4e6, 4e6, sync=True)
    late = [_channel(p, rx, 0.3e-6, 0.0, 4e6, delay_m=25.0) for p in prns[4:7]]
    joint = twodev.joint_channels(a, late, tie, 4e6, 4e6)
    sols = po.positions(joint, 4e6, 5.0)
    assert all(s.dev_m == pytest.approx(25.0, abs=1.0) for s in sols)
    assert max(np.linalg.norm(s.ecef - rx) for s in sols) < 1.0


def test_ionosphere_free(scene):
    """An ionosphere the model does not know (2–9 m on L1, (f1/f2)² more on L2C):
    one band alone is metres off, the combination of L1 and L2C is not."""
    from gnsslab import estimation as es
    from gnsslab import ionofree
    rx, prns = scene
    extra = dict(zip(prns[:5], (2.0, 9.0, 4.0, 7.0, 3.0)))      # [m] on L1
    g = (1575.42e6 / 1227.6e6) ** 2
    a = [_channel(p, rx, 0.3e-6, 0.0, 4e6, l2c=True, delay_m=g * extra[p]) for p in prns[:5]]
    b = [_channel(p, rx, 0.3e-6, 0.0, 4e6, delay_m=extra[p]) for p in prns[:5]]
    tie = twodev.estimate(a, b, 4e6, 4e6, sync=True)
    joint = twodev.joint_channels(a, b, tie, 4e6, 4e6)

    def worst(ionofree_on):
        par = es.EstimatorParams(solver="ls", smoothing=False, velocity=False,
                                 ionofree=ionofree_on)
        sols = po.positions(joint, 4e6, 5.0, estimator=es.Estimator(4e6, par, 5.0))
        return max(np.linalg.norm(s.ecef - rx) for s in sols), sols

    single, _ = worst(False)
    free, sols = worst(True)
    assert single > 3.0
    assert free < 0.5
    assert all(po.is_if(p) for p in sols[-1].sats)
    assert ionofree.noise_factor(1227.6e6) == pytest.approx(2.98, abs=0.01)
    assert po.sat_label(po.IF_ID + 7) == "G07 IF"


def test_ionofree_pairs_only_gps():
    from gnsslab import ionofree
    ids = [5, po.L2C_ID + 5, 7, po.GAL_ID + 3, po.L5_ID + 9, 9, po.L2C_ID + 11]
    assert ionofree.pairs(ids) == [(5, po.L2C_ID + 5), (9, po.L5_ID + 9)]
