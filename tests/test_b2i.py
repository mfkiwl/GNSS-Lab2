"""Stage 22: BeiDou B2I in the E5b band – search, tracking, D1/D2,
position together with E5b and B2b, live. Synthetic signals only (files, never transmitted)."""

import os

import numpy as np
import pytest

from gnsslab import acquisition as acq, b1i, b2i, bands, d1nav, navigation as nav
from gnsslab import position as po, signalgen as sg, tracking as tk
from gnsslab.iq import read_iq

T0, DUR, FS = 300634.0, 36.0, 4e6        # the D1 frame starts 10 s in: subframes 1–3 fit


def test_ids_band_and_code():
    i = po.sat_id("b2i", 11)
    assert po.sat_label(i) == "C11 B2I" and po.system_of(i) == "b2i"
    assert po.system_of(po.sat_id("g2", 14)) == "g2"
    assert po.carrier_hz(i) == b2i.F_B2I == 1207.14e6
    assert bands.band_for_system("b2i").name == bands.band_for_system("e5b+b2b+b2i").name == "e5b"
    assert np.array_equal(b2i.code(11), b1i.b1i_code(11)) and list(b2i.PRNS) == list(range(1, 19))


def test_clock_with_tgd2():
    """a0 refers to B3I: B1I subtracts TGD1, B2I TGD2."""
    e = d1nav.position_ephemeris(d1nav.example_ephemeris(11, nav.toe_for(T0), 1092), 11)
    e.update(tgd=12e-9, tgd1=12e-9, tgd2=-5e-9)
    d = nav.clock_correction(dict(e, system="b2i"), T0) - nav.clock_correction(e, T0)
    assert d == pytest.approx(17e-9, abs=1e-15)
    ch = d1nav.as_system(d1nav.D1Channel(prn=11, ephemeris=e), "b2i")
    assert ch.system == ch.ephemeris["system"] == "b2i" and ch.ephemeris["tgd"] == -5e-9


def test_who_sends_it():
    from gnsslab import forecast as fc
    old, new = {"system": "beidou", "prn": 11}, {"system": "beidou", "prn": 30}
    assert fc.sends(old, ("b2i",)) and not fc.sends(new, ("b2i",)) and not fc.sends(old, ("b2b",))
    assert fc.sends(new, ("e5b", "b2b", "b2i")) and fc.sends(old, ("b1i",))


def test_guard_pair_and_band_name(tmp_path):
    import json
    from gnsslab import guard as gd
    assert gd.same_satellite([po.B1I_ID + 11, po.B2I_ID + 11]) == [(po.B1I_ID + 11, po.B2I_ID + 11)]
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"epochs": [{"t_gps": T0, "ecef": [1.0, 2.0, 3.0],
                                         "satellites": [po.B2I_ID + 11]}]}))
    assert gd.second_band_positions(str(p))[0] == "E5b band (B2I)"


def test_bias_belongs_to_e5b_whatever_the_reference():
    """E5b or B2b may be the clock reference; the filter keeps the B2I bias against E5b."""
    from gnsslab import estimation as es
    ids = [po.sat_id("e5b", 1), po.sat_id("b2b", 20), po.sat_id("b2i", 11)]

    def snap(sats=ids, **kw):
        sol = po.Solution.__new__(po.Solution)
        sol.__dict__.update({f: None for f in po.Solution.__dataclass_fields__}, sats=sats, **kw)
        return sol
    est = es.Estimator(1e6)
    est._average_biases(snap(isb_b2b_m=12.0, isb_b2i_m=5.0))
    est._average_biases(snap(isb_e5b_m=-12.0, isb_b2i_m=-7.0))
    assert est.isb_b2b == pytest.approx(12.0) and est.isb_b2i == pytest.approx(5.0)
    est = es.Estimator(1e6)                      # first without Galileo
    est._average_biases(snap(ids[1:], isb_b2i_m=-7.0))
    est._average_biases(snap(isb_b2b_m=12.0, isb_b2i_m=5.0))
    assert est.isb_b2i == pytest.approx(5.0)


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """Three MEO/IGSO satellites (D1) and the visible GEOs (D2); 4 MS/s are enough for B2I alone."""
    path = str(tmp_path_factory.mktemp("b2i") / "b2i.bin")
    sz, rx = po.scenario_from_orbits(45.0, 25.0, 100.0, T0, DUR, fs=FS, max_sats=4,
                                     b2i=True, b2i_geo=True, cn0=(44, 48), seed=3)
    assert sz.fc == 1207.14e6 and {s.system for s in sz.sats} == {"b2i"}
    sg.generate_file(path, sz, DUR)
    yield path, sz, rx
    os.remove(path)


def test_file(recording):
    """Search, tracking, messages, position."""
    path, sz, rx = recording
    assert sum(not b1i.is_geo(s.prn) for s in sz.sats) == 3 and len(sz.sats) == 5
    res = acq.acquire(read_iq(path, "int8", 0, int(0.02 * FS)), b2i.acq_params(FS))
    found = {k.prn: k for k in res.channels if k.ok}
    assert sorted(found) == sorted(s.prn for s in sz.sats)
    for s in sz.sats:
        assert found[s.prn].doppler == pytest.approx(sz.measured_doppler(s), abs=60)
    trs = tk.track_all(path, [tk.ChannelStart(k.prn, k.doppler, k.code_phase_samples, system="b2i")
                              for k in found.values()], tk.TrackParams(fs=FS))
    nc = d1nav.decode(trs)
    assert all(c.ephemeris and c.ephemeris["system"] == "b2i"
               and c.ephemeris["tgd"] == c.ephemeris["tgd2"] for c in nc), [c.note for c in nc]
    chans, _ = po.channels_from(trs, nc)
    sol = po.positions(chans, FS, 1.0, po.Corrections())
    assert np.median([np.linalg.norm(s.ecef - rx) for s in sol]) < 6.0


def _live(path, fs, systems):
    from gnsslab import live
    r = live.LiveReceiver(live.FileSource(path, fs, speed=0), live.LiveParams(
        fs=fs, systems=systems, cache=None, guard=False, spaceweather=False,
        wait_for_search=True))
    r.run()
    return r, "\n".join(str(m) for m in r.messages)


def test_live(recording):
    path, sz, rx = recording
    r, text = _live(path, FS, ("b2i",))
    assert sorted(lc.tracker.prn for lc in r.channels.values()) == \
        sorted(s.prn for s in sz.sats), text
    assert all(lc.eph["system"] == "b2i" for lc in r.channels.values()), text
    assert np.linalg.norm(r.solutions[-1].ecef - rx) < 6.0 and not r.jumps, text


def test_live_whole_band(tmp_path):
    """E5b, B2b and B2I of one recording in one position; three satellites each: with two there is
    no redundancy (three coordinates, clock, two biases)."""
    path = str(tmp_path / "band.bin")
    sz, rx = po.scenario_from_orbits(45.0, 25.0, 100.0, T0, DUR, fs=8e6, max_sats=3, e5b=True,
                                     b2b=True, b2i=True, cn0=(46, 48), seed=3)
    assert len(sz.sats) == 9
    sg.generate_file(path, sz, DUR)
    r, text = _live(path, 8e6, ("e5b", "b2b", "b2i"))
    assert {(lc.system, lc.tracker.prn) for lc in r.channels.values()} == \
        {(s.system, s.prn) for s in sz.sats}, text
    assert r.solutions, text
    last = r.solutions[-1]
    assert {po.system_of(p) for p in last.sats} == {"e5b", "b2b", "b2i"}, text
    assert np.linalg.norm(last.ecef - rx) < 15.0 and not r.jumps, text
    assert r.state()["solution"]["isb_b2i_m"] is not None


def test_command_line(recording, capsys):
    from gnsslab.cli import main
    path, _, _ = recording
    tracks = path + ".npz"
    main(["acq", path, "--system", "b2i", "--fs", "4M"])
    assert "BeiDou B2I (2046 chips, 1 ms)" in capsys.readouterr().out
    main(["track", path, "--system", "b2i", "--fs", "4M", "--npz", tracks, "--no-stored-drift"])
    main(["nav", path, "--system", "b2i", "--fs", "4M", "--tracks", tracks])
    out = capsys.readouterr().out
    assert "TGD2 " in out and "GEO, D2" in out and " B2I:" in out, out
    main(["pos", path, "--system", "b2i", "--fs", "4M", "--tracks", tracks, "--reference",
          "KN25", "--no-stored-drift", "--no-spaceweather"])
    out = capsys.readouterr().out
    assert "centre of KN25" in out and " B2I  " in out, out
    # a small file of the whole band
    small = path + ".synth"
    main(["synth", small, "--e5b", "--b2b", "--b2i", "--count", "2", "--duration", "0.2",
          "--fs", "10M", "--seed", "3"])
    assert "Galileo E5b + BeiDou B2b + BeiDou B2I" in capsys.readouterr().out
    os.remove(small)
