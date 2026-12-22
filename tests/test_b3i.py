"""Stage 19: BeiDou B3I (BDS-SIS-ICD-B3I-1.0) – codes, search, tracking, D1/D2, position,
live, gap search. Synthetic signals only (files, never transmitted)."""

import numpy as np
import pytest

from gnsslab import acquisition as acq, b3i, bands, d1nav, gaps, navigation as nav
from gnsslab import position as po, signalgen as sg, tracking as tk
from gnsslab.iq import read_iq

T0, DUR, FS = 300634.0, 36.0, 10e6       # the D1 frame starts 10 s in: subframes 1–3 fit


def test_g2_phases_of_table_4_1():
    """The two columns of the table (shift count and register state) agree."""
    assert sorted(b3i.G2_INIT) == list(range(1, 64)) == list(b3i.PRNS)
    for prn, (shifts, state) in b3i.G2_INIT.items():
        assert b3i.shifted_state(shifts) == state, prn


def test_code_structure():
    g1 = b3i._g1()
    assert np.array_equal(g1[8190:], g1[:2040]) and g1[:13].all()     # reset after 8190 chips
    # the full G1 sequence has one chip more
    full = b3i._register(b3i.G1_TAPS, [1] * 13, 8191 + 13)
    assert np.array_equal(full[8191:], full[:13]) and not np.array_equal(full[8190:8203], full[:13])
    c = b3i.code(10)
    assert c.size == 10230 and abs(c.sum()) < 400
    spec = np.conj(np.fft.fft(c))
    for prn in (9, 11, 59):
        x = np.fft.ifft(np.fft.fft(b3i.code(prn)) * spec).real
        assert np.abs(x).max() < 500, prn
    with pytest.raises(ValueError):
        b3i.code_bits(64)


def test_ids_and_band():
    i = po.sat_id("b3i", 30)
    assert po.sat_label(i) == "C30 B3I" and po.system_of(i) == "b3i"
    assert po.system_of(po.sat_id("e6", 11)) == "e6"
    assert po.carrier_hz(i) == b3i.F_B3I == 1268.52e6
    assert bands.band_for_system("b3i").name == "b3" and "b3i" in bands.OWN_BANDS


def test_clock_without_group_delay():
    """a0 refers to B3I (ICD 4.2.10): B1I subtracts TGD1, B3I nothing."""
    e = d1nav.position_ephemeris(d1nav.example_ephemeris(30, nav.toe_for(T0), 1092), 30)
    e["tgd"] = e["tgd1"] = 12e-9
    d = nav.clock_correction(dict(e, system="b3i"), T0) - nav.clock_correction(e, T0)
    assert d == pytest.approx(12e-9, abs=1e-15)


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """Four MEO/IGSO satellites (D1) and one GEO (D2)."""
    path = str(tmp_path_factory.mktemp("b3i") / "b3i.bin")
    sz, rx = po.scenario_from_orbits(50.0, 8.0, 100.0, T0, DUR, fs=FS, max_sats=4, b3i=True,
                                     b3i_geo=True, cn0=(44, 48), seed=3)
    assert sz.fc == 1268.52e6
    sg.generate_file(path, sz, DUR)
    yield path, sz, rx
    import os
    os.remove(path)


def test_search_finds_only_the_sent_ones(recording):
    path, sz, _ = recording
    res = acq.acquire(read_iq(path, "int8", 0, int(0.02 * FS)), b3i.acq_params(FS))
    found = {k.prn: k for k in res.channels if k.ok}
    assert sorted(found) == sorted(s.prn for s in sz.sats)
    for s in sz.sats:
        assert found[s.prn].doppler == pytest.approx(sz.measured_doppler(s), abs=60)


def test_position_from_a_file(recording):
    path, sz, rx = recording
    res = acq.acquire(read_iq(path, "int8", 0, int(0.02 * FS)),
                      b3i.acq_params(FS, prns=[s.prn for s in sz.sats]))
    starts = [tk.ChannelStart(k.prn, k.doppler, k.code_phase_samples, system="b3i")
              for k in res.channels]
    trs = tk.track_all(path, starts, tk.TrackParams(fs=FS))
    nc = d1nav.decode(trs)
    assert all(c.system == "b3i" and c.ephemeris["system"] == "b3i"
               and c.ephemeris["tgd"] == 0.0 for c in nc)
    assert sum(bool(c.ephemeris["geo"]) for c in nc) == 1
    chans, _ = po.channels_from(trs, nc)
    sol = po.positions(chans, FS, 1.0, po.Corrections())
    assert np.median([np.linalg.norm(s.ecef - rx) for s in sol]) < 3.0


def test_live(recording):
    from gnsslab import live
    path, sz, rx = recording
    r = live.LiveReceiver(live.FileSource(path, FS, speed=0), live.LiveParams(
        fs=FS, systems=("b3i",), cache=None, guard=False, spaceweather=False,
        wait_for_search=True))
    r.run()
    text = "\n".join(str(m) for m in r.messages)
    assert sorted(lc.tracker.prn for lc in r.channels.values()) == \
        sorted(s.prn for s in sz.sats), text
    assert all(lc.eph["system"] == "b3i" for lc in r.channels.values()), text
    assert r.solutions and np.linalg.norm(r.solutions[-1].ecef - rx) < 5.0, text
    assert not r.jumps, text


def _short(dur, tmp_path, missing=0, cut_s=0.0):
    sats = [("b3i", 9, 1500.0, 44), ("b3i", 23, -2100.0, 45), ("b3i", 30, 900.0, 46),
            ("b3i", 5, 20.0, 45)]
    sz = sg.Scenario(fs=FS, ppm=0.3, seed=4, fc=b3i.F_B3I, sats=[
        sg.SatSignal(prn=p, system=s, doppler=d, cn0=c, seed=i, code_phase=2300.3 * (i + 1))
        for i, (s, p, d, c) in enumerate(sats)])
    full, path = str(tmp_path / "x.bin"), str(tmp_path / "gap.bin")
    sg.generate_file(full, sz, dur)
    raw = np.fromfile(full, dtype=np.int8).reshape(-1, 2)
    cut = int(cut_s * FS)
    np.concatenate([raw[:cut], raw[cut + missing:]]).tofile(path)
    return path, cut


def test_gap_search(tmp_path):
    path, cut = _short(5.2, tmp_path, 3400, 2.6)                    # 0.34 ms
    r = gaps.find_gaps(path, fs=FS, band="b3i", fc=b3i.F_B3I)
    assert len(r.prns) == 4 and len(r.gaps) == 1, (r.prns, r.gaps, r.notes)
    assert abs(r.gaps[0].sample - cut) <= 20000
    assert r.gaps[0].missing == pytest.approx(3400, abs=4.0)


def test_live_gap(tmp_path):
    """5.5 ms missing: noticed, all satellites back."""
    from gnsslab import live
    path, _ = _short(14.0, tmp_path, 55000, 9.0)
    r = live.LiveReceiver(live.FileSource(path, FS, speed=0), live.LiveParams(
        fs=FS, systems=("b3i",), cache=None, spaceweather=False, wait_for_search=True))
    r.run()
    text = "\n".join(str(m) for m in r.messages)
    assert r.jumps == 1 and abs(r.data_gaps[0]["t"] - 9.0) < 1.5, text
    assert text.count("back after the jump") == 4, text
