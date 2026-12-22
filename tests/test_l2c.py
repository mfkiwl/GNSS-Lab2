"""Stage 15: GPS L2C (IS-GPS-200) – codes, search, tracking on CL, CNAV, position, live."""

from types import SimpleNamespace

import numpy as np
import pytest

from gnsslab import acquisition as acq, cnav, l2c, navigation as nav, position as po
from gnsslab import signalgen as sg, tracking as tk
from gnsslab.l2ctracking import L2cTracker

T0 = 345598.5


def _scenario(dur, sats=4, cn0=(40, 44), **kw):
    f = po.maidenhead_square("JN58")
    return po.scenario_from_orbits(f["lat"], f["lon"], 75.0, T0, dur, fs=4e6, max_sats=sats,
                                   seed=4, ppm=0.5, l2c=True, cn0=cn0, **kw)


def _samples(sz, dur):
    n = int(dur * sz.fs)
    gen = sg.Generator(sz, n)
    return np.concatenate([gen.block(i, min(1 << 20, n - i))
                           for i in range(0, n, 1 << 20)]).astype(np.complex64)


def test_codes():
    """The registers end in the states of table 3-IIa (PRN 1 and 2)."""
    for comp, n, last in (("CM", l2c.CM_LEN, (0o552566002, 0o034445034)),
                          ("CL", l2c.CL_LEN, (0o267724236, 0o167516066))):
        start = l2c.CM_INIT if comp == "CM" else l2c.CL_INIT
        assert (l2c.CM_LEN, l2c.CL_LEN) == (10230, 767250)
        for prn in (1, 2):
            assert l2c.register(start[prn - 1], n)[1] == last[prn - 1], (comp, prn)
    cm, cl = l2c.code(5), l2c.code(5, "CL")
    assert cm.size == 20460 and cl.size == 75 * cm.size
    assert not cm[1::2].any() and not cl[0::2].any()             # chip by chip in turn
    rows = l2c.segments(5)
    assert rows.shape == (20, 1023 + 4) and np.array_equal(rows[:, 2:-2].ravel(), cm)
    assert rows[0, 1] == cm[-1] and rows[0, 0] == cm[-2]


def test_names_and_carrier():
    i = po.sat_id("l2c", 7)
    assert po.sat_label(i) == "G07 L2C" and po.system_of(i) == "l2c"
    assert po.carrier_hz(i) == l2c.F_L2 == 1227.6e6
    b2b = po.sat_id("b2b", 25)
    assert po.is_b2b(b2b) and not po.is_b2b(i) and po.sat_label(b2b) == "C25 B2b"


def test_message_of_12_s():
    """50 symbols per second: a message lasts 12 s, its TOW count still counts 6 s."""
    sym, _ = cnav.encode_symbols(5, 2448, 345600.0, 1800, system="l2c")
    bits, q = cnav.viterbi_stream(sym.astype(float))
    starts = cnav.find_messages(bits)
    assert q > 0.99 and len(starts) >= 2
    tows = [cnav._uint(bits[j:j + 300] ^ np.uint8(v), 21, 17) * cnav.TOW_S for j, v in starts[:2]]
    assert tows[1] - tows[0] == 12.0
    eph = cnav.example_ephemeris(5, nav.toe_for(T0), 2448, "l2c")
    l5 = cnav.example_ephemeris(5, nav.toe_for(T0), 2448)
    assert eph["system"] == "l2c"
    assert np.allclose(po.satellite_position(eph, T0), po.satellite_position(l5, T0))
    assert nav.clock_correction(eph, T0) - nav.clock_correction(l5, T0) == \
        pytest.approx(eph["isc_l2c"] - l5["isc_l5i5"], abs=1e-12)


def test_search_and_no_false_detection():
    sz, _ = _scenario(1.0, sats=3)
    x = _samples(sz, 0.1)
    prns = sorted(s.prn for s in sz.sats)
    others = [p for p in range(1, 33) if p not in prns][:5]
    res = acq.acquire(x, l2c.acq_params(fs=sz.fs, prns=prns + others, doppler_max=4000))
    assert sorted(k.prn for k in res.found()) == prns
    for k in res.found():
        s = next(q for q in sz.sats if q.prn == k.prn)
        assert abs(k.doppler - sz.measured_doppler(s)) < 13
        # the generator places the CM period by the transmit time: whole ms aside
        chips = (-k.code_phase_samples * 1.023e6 / sz.fs + s.code_phase) % 1023
        assert min(chips, 1023 - chips) < 0.3 or min(
            (k.code_phase_samples * 1.023e6 / sz.fs - s.code_phase) % 1023, 1023) < 0.3


def test_weak_satellite_is_followed_on_the_pilot():
    """30 dB-Hz per component: CL is found in the first moments, every symbol is right;
    its start gives the time modulo 1.5 s."""
    dur = 5.0
    weak, _ = _scenario(dur, sats=1, cn0=(33, 33))
    strong, _ = _scenario(dur, sats=1, cn0=(46, 46))
    s = weak.sats[0]
    res = acq.acquire(_samples(strong, 0.1), l2c.acq_params(fs=weak.fs, prns=[s.prn],
                                                            doppler_max=4000))
    start = tk.starts_from_acq(res.as_dict())[0]
    x = _samples(weak, dur)
    v = L2cTracker(SimpleNamespace(get=lambda pos, m: x[pos:pos + m]), start,
                   tk.TrackParams(fs=weak.fs))
    v.advance(len(x))
    v.finish()
    d = v.track().data
    assert v.status == "tracking" and v.pilot_from < 1.5 and v.bit_boundary == 0
    assert np.nanmedian(d["lock"][-2000:]) > 0.8
    assert abs(np.nanmedian(d["f_carrier"][-2000:]) - weak.measured_doppler(s)) < 5
    # CL starts at multiples of 1.5 s of the satellite time
    eph = cnav.example_ephemeris(s.prn, nav.toe_for(T0), 2448, "l2c")
    rx = po.lla_to_ecef(*[po.maidenhead_square("JN58")[k] for k in ("lat", "lon")], 75.0)
    k = len(d["sample"]) - 1
    t_sv = po.signal_time(eph, rx, T0 + d["sample"][k] / weak.fs / (1 + 0.5e-6))[0]     # crystal: +0.5 ppm
    off = (t_sv - ((k - v.pilot_start) % 1500) / 1000) % 1.5
    assert min(off, 1.5 - off) < 3e-7


def test_position_from_a_file(tmp_path):
    dur = 50.0
    sz, rx = _scenario(dur, sats=5)
    path = str(tmp_path / "l2.bin")
    sg.generate_file(path, sz, dur)
    starts = [tk.ChannelStart(s.prn, k.doppler, k.code_phase_samples, system="l2c")
              for s in sz.sats
              for k in [acq.acquire(_samples_of(path, sz.fs),
                                    l2c.acq_params(fs=sz.fs, prns=[s.prn],
                                                   doppler_max=4000)).channels[0]]]
    trs = tk.track_all(path, starts, tk.TrackParams(fs=sz.fs))
    nc = cnav.decode(trs)
    assert all(c.system == "l2c" and c.ephemeris is not None for c in nc)
    chans, without = po.channels_from(trs, nc)
    assert len(chans) == 5 and not without
    sol = po.positions(chans, sz.fs, 1.0, po.Corrections(iono_params=nc[0].iono))
    off = np.mean([s.ecef for s in sol], axis=0) - rx
    assert np.linalg.norm(off) < 10.0


def _samples_of(path, fs):
    from gnsslab.iq import read_iq
    return read_iq(path, "int8", 0, int(0.1 * fs), remove_dc=True)


def _receiver():
    from gnsslab import live
    return live.LiveReceiver(live.Source(4e6, "int8"), live.LiveParams(
        fs=4e6, systems=("l2c",), cache=None, guard=False, spaceweather=False))


def test_time_from_the_pilot_after_a_gap():
    """5.5 ms are missing since the last position: the CL codes give the time without
    a message – if two satellites agree."""
    from gnsslab import live
    from gnsslab.tracking import MODE_PLL
    gap, n = 0.0055, 2000
    sz, pos = _scenario(1.0, sats=3)
    rx = _receiver()
    rx.ring.end = int(5 * rx.fs)
    rx.ggto = rx.bgto = None

    def fill(wrong=0, moved=100.0):
        rx.solutions = [SimpleNamespace(ecef=pos + [moved, 0, 0], sample=0.0, t_gps=T0)]
        truth = {}
        for i, s in enumerate(sz.sats):
            eph = cnav.example_ephemeris(s.prn, nav.toe_for(T0), 2448, "l2c")
            a, b = (po.signal_time(eph, pos, T0 + t + gap)[0] for t in (2.0, 4.99))
            first = int(np.ceil(a * 50)) * 20                       # a CM period
            periods = first + np.arange(n)
            data = {"sample": (2.0 + (periods / 1000 - a) * 2.99 / (b - a)) * rx.fs,
                    "mode": np.full(n, MODE_PLL), "cn0": np.full(n, 40.0)}
            tr = SimpleNamespace(data=data, k0=0, bit_boundary=0)
            v = SimpleNamespace(SYSTEM="l2c", SYNC_PERIOD=20, prn=s.prn,
                                pilot_start=-(first % 1500) + (20 * wrong if i == 0 else 0),
                                track=lambda copy, tr=tr: tr)
            sid = po.sat_id("l2c", s.prn)
            rx.channels[sid] = lc = live.LiveChannel(v, 0, sid)
            lc.eph, truth[sid] = dict(eph), first / 1000
        return truth

    truth = fill()
    rx._share_time()
    for sid, lc in rx.channels.items():
        assert lc.time_mark is lc.shared is not None
        assert abs(lc.time_mark[1] - lc.time_mark[0] / 1000 - truth[sid]) < 1e-6
    assert any("5.50 ms" in str(m) for m in rx.messages)
    # CL one position off; or so far from the last position that 1.5 s more or less
    # cannot be told apart: the messages have to give the time
    for kw in ({"wrong": 1}, {"moved": 3000.0}):
        fill(**kw)
        rx._share_time()
        assert all(lc.time_mark is None for lc in rx.channels.values())


def test_live_replay_with_a_gap(tmp_path):
    """Live receiver: search, tracking, 5.5 ms missing – noticed by the common shift of
    the codes, all satellites back at once."""
    from gnsslab import live
    sz, _ = _scenario(16.0, sats=4)
    path = str(tmp_path / "gap.bin")
    x = str(tmp_path / "l2.bin")
    sg.generate_file(x, sz, 16.0)
    raw = np.fromfile(x, dtype=np.int8).reshape(-1, 2)
    cut, m = int(11.0 * sz.fs), int(0.0055 * sz.fs)
    np.concatenate([raw[:cut], raw[cut + m:]]).tofile(path)
    prns = [s.prn for s in sz.sats]
    rx = live.LiveReceiver(live.FileSource(path, sz.fs, speed=0), live.LiveParams(
        fs=sz.fs, systems=("l2c",), cache=None, spaceweather=False, wait_for_search=True))
    rx.run()
    text = "\n".join(str(m) for m in rx.messages)
    assert sorted(lc.tracker.prn for lc in rx.channels.values()) == sorted(prns), text
    assert rx.jumps == 1 and abs(rx.data_gaps[0]["t"] - 11.0) < 1.5, text
    assert text.count("back after the jump") == 4, text
    assert all(lc.tracker.pilot_start is not None for lc in rx.channels.values())


@pytest.mark.parametrize("gap, unknown", [(6.5, True), (0.0055, True), (3.2, True), (0.0, False)])
def test_time_from_the_pilot_after_a_gap_of_unknown_length(gap, unknown):
    """The pilot repeats after 1.5 s: a longer gap was taken for its rest (replay of
    22 Dec 2026: 6.5 s for 0.5 s, 15 km off). The codes of all satellites tell it."""
    from gnsslab import live
    f = po.maidenhead_square("JN58")
    rx = po.lla_to_ecef(f["lat"], f["lon"], 75.0)
    fs, t_last, dt = 4e6, T0 + 0.3, 8.0                          # last position 8 s ago
    ephs = {p: nav.example_ephemeris(p, nav.toe_for(T0), 2448) for p in range(1, 33)}
    sats = [p for p, e in ephs.items()
            if po.signal_time(e, rx, T0, atmosphere=False)[2] > 15]
    rng = np.random.default_rng(1)

    def run(prns):
        lcs, k = [], 5000
        for p in prns:
            t_sv = po.signal_time(ephs[p], rx, t_last + dt + gap, atmosphere=False)[0]
            t_sv += rng.normal(0, 10.0) / 299792458.0            # code noise 10 m
            # newest period k starts at whole ms of satellite time
            ms = int(np.floor(t_sv * 1000))
            lcs.append(SimpleNamespace(
                prn=po.sat_id("l2c", p), eph=ephs[p], periods_per_s=1000, time_mark=None,
                tracker=SimpleNamespace(pilot_start=k - ms % l2c.CL_MS), true=ms / 1000.0,
                sample=(dt - (t_sv - ms / 1000.0)) * fs))
        said = []
        me = SimpleNamespace(fs=fs, report=said.append, **{
            n: getattr(live.LiveReceiver, n) for n in
            ("SHARE_TOL_S", "PILOT_KNOWN_S", "PILOT_FIT_S", "PILOT_NOISE_S", "PILOT_TRIES")})
        live.LiveReceiver._pilot_time(me, lcs, SimpleNamespace(t_gps=t_last, sample=0.0), rx,
                                      lambda lc: (k, lc.sample, 0))
        return lcs, said
    lcs, said = run(sats[:4])
    assert len(said) == 1 and f"{1000 * gap:.2f}" in said[0].replace("-0.00", "0.00")
    for lc in lcs:
        assert lc.time_mark[0] == 5000 and abs(lc.time_mark[1] - lc.true) < 1e-6
    # never a wrong time, whichever two satellites are there
    for a in range(len(sats)):
        for b in range(a):
            for lc in run([sats[a], sats[b]])[0]:
                assert lc.time_mark is None or abs(lc.time_mark[1] - lc.true) < 1e-6
