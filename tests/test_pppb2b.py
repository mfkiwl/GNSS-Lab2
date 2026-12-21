"""Stage 18: BeiDou PPP-B2b (BDS-SIS-ICD-PPP-B2b-1.0) – GEO codes, messages, frames,
the corrections and their use in the position; checked with synthetic signals
only (the GEOs are not in view from Central Europe)."""
import json

import numpy as np
import pytest

from gnsslab import (acquisition as acq, b2b, bcnav3, iq, navigation as nav, position as po,
                     pppb2b as pp, signalgen as sg, tracking as tk)
from gnsslab.cli import main
from gnsslab.constants import C

T0 = 345600.0 + 3600.0 + 14.0          # GPS time = a whole BDT second (frame start)


def test_geo_codes_match_table_5_1():
    assert sorted(b2b.GEO_DATA) == [1, 2, 3, 4, 5, 59, 60, 61, 62, 63]
    for prn, (_, first, last) in b2b.GEO_DATA.items():
        bits = b2b.code_bits(prn)
        assert b2b.octal(bits[:24]) == first and b2b.octal(bits[-24:]) == last, prn
    # the GEO codes are as far apart from the MEO codes as these among themselves
    c60 = b2b.code(60)
    assert max(abs(float(np.dot(c60, b2b.code(p)))) for p in (19, 30, 46, 59, 61)) < 700


def _corr(n_gps=26):
    sats = [("gps", 3, 45), ("bds", 30, 22), ("galileo", 11, 101)] + \
        [("gps", k, 7) for k in range(4, 4 + n_gps)]
    return pp.example_corrections(sats)


def test_messages_round_trip():
    corr = _corr()
    msgs = pp.schedule(corr, 3600)
    assert [m["mt"] for m in msgs] == [1, 3, 3, 3, 2, 2, 2, 2, 2, 4, 6, 5, 7, 63]
    for m in msgs:
        bits = pp.encode_message(m)
        assert bits.size == pp.MSG_BITS and pp._crc_ok(bits)
        back = pp.parse_message(bits)
        assert back["mt"] == m["mt"]
        if m["mt"] == 1:
            assert back["slots"] == sorted(corr) and back["iodp"] == 3
        if m["mt"] == 2:
            for a, b in zip(m["orbits"], back["orbits"]):
                assert (a["slot"], a["iodn"], a["iod_corr"], a["urai"]) == \
                    (b["slot"], b["iodn"], b["iod_corr"], b["urai"])
                assert b["radial"] == pytest.approx(a["radial"], abs=0.0008)
                assert b["along"] == pytest.approx(a["along"], abs=0.0032)
        if m["mt"] == 4:
            assert [c["c0"] for c in back["clocks"]] == pytest.approx(
                [c["c0"] for c in m["clocks"]], abs=0.0008)
        if m["mt"] == 6:
            assert back["numc"] == 6 and back["numo"] == 0 and back["slot_s"] == 24
        if m["mt"] == 7:
            assert back["clocks"][0]["slot"] == m["clocks"][0]["slot"]
    # the most negative value lies outside the effective range: invalid
    m = {"mt": 4, "epoch": 0, "iod_ssr": 0, "iodp": 0, "subtype": 0,
         "clocks": [{"iod_corr": 2, "c0": None}, {"iod_corr": 2, "c0": 26.2128}]}
    back = pp.parse_message(pp.encode_message(m))
    assert back["clocks"][0]["c0"] is None and back["clocks"][1]["c0"] == pytest.approx(26.2128)
    assert pp.ura_mm(0) is None and pp.ura_mm(0o76) == pytest.approx(5466.5)
    assert pp.ura_mm(0o77) == np.inf
    assert pp.slot_sat(64) == ("gps", 1) and pp.slot_sat(137) == ("galileo", 37)
    assert pp.slot_sat(175) is None


def test_frames_with_noise_polarity_and_service_flag():
    sym, lead = pp.encode_symbols(60, T0 + 0.25, 4500, _corr(), unavailable=True)
    assert lead == 250
    soft = -1.0 * sym[lead:lead + 4400].astype(np.float64)
    soft += np.random.default_rng(1).normal(0, 0.6, soft.size)
    frames, failed = bcnav3.decode_frames(soft, 60)
    assert [i for i, _ in frames] == [750, 1750, 2750] and failed == 0
    assert [pp.parse_message(b)["mt"] for _, b in frames] == [3, 3, 3]


def _gps_eph():
    e = nav.example_ephemeris(7, 345600.0, 2448)
    e["tgd"] = 4e-9
    return e


def _store(eph, rac=(0.0, 0.0, 0.0), c0=0.0, dcb=None, t=345600.0, prn=7):
    c = pp.PppCorrections()
    c.orbit[("gps", prn)] = (eph["iodc"] % 1024, 2) + tuple(rac) + (0o12, t, 1)
    c.clock[("gps", prn)] = (c0, 2, t, 1)
    if dcb is not None:
        c.dcb[("gps", prn)] = ({0: dcb}, t, 1)
    return c


def test_sat_model_with_ppp_b2b():
    eph = _gps_eph()
    rx = po.lla_to_ecef(50.0, 7.0, 100.0)
    tsv = 345605.0
    ref = po.sat_model(eph, tsv, rx, po.Corrections(), {}, None)
    # DCB = c·T_GD, no orbit and clock correction: the same model as with the group delay
    c = _store(eph, dcb=C * eph["tgd"])
    m = po.sat_model(eph, tsv, rx, po.Corrections(ppp=c), {}, None, sat_number=7)
    assert c.used == 1 and abs(m.model - ref.model) < 1e-3
    # without a code bias the broadcast group delay stays
    m0 = po.sat_model(eph, tsv, rx, po.Corrections(ppp=_store(eph)), {}, None, sat_number=7)
    assert abs(m0.model - ref.model) < 1e-3
    # X = X_broadcast − δX: radial +1 m brings the satellite 1 m closer to the Earth's
    # centre; t = t_broadcast − C0/c
    m2 = po.sat_model(eph, tsv, rx, po.Corrections(ppp=_store(eph, (1.0, 0, 0), c0=3.0)), {},
                      None, sat_number=7)
    assert np.linalg.norm(m0.sat) - np.linalg.norm(m2.sat) == pytest.approx(1.0, abs=0.01)
    assert (m0.dtsv - m2.dtsv) * C == pytest.approx(3.0, abs=1e-6)
    # along +1 m: along the velocity (at right angles to radial and cross)
    m3 = po.sat_model(eph, tsv, rx, po.Corrections(ppp=_store(eph, (0, 1.0, 0))), {}, None,
                      sat_number=7)
    v = po.satellite_position(eph, m0.t_tx + 0.5) - po.satellite_position(eph, m0.t_tx - 0.5)
    assert float((m0.sat - m3.sat) @ v / np.linalg.norm(v)) == pytest.approx(1.0, abs=0.01)


def test_ppp_rules():
    eph = _gps_eph()
    iodn = eph["iodc"] % 1024
    c = _store(eph)
    assert c.for_sat("gps", 7, eph, 345600.0 + 10) is not None
    assert c.for_sat("gps", 7, dict(eph, iodc=iodn + 1), 345610.0) is None   # other ephemeris
    assert c.for_sat("gps", 7, eph, 345600.0 + 20) is None                    # clock: 12 s
    assert c.for_sat("l2c", 7, eph, 345610.0) is None                        # CNAV: no
    c.clock[("gps", 7)] = (0.1, 3, 345600.0, 1)
    assert c.for_sat("gps", 7, eph, 345610.0) is None                         # other IOD Corr
    c.clock[("gps", 7)] = (None, 2, 345600.0, 1)
    assert c.for_sat("gps", 7, eph, 345610.0) is None                         # C0 invalid
    c.clock[("gps", 7)] = (0.1, 2, 345600.0, 1)
    c.ura[("gps", 7)] = (0, 345600.0)
    assert c.for_sat("gps", 7, eph, 345610.0) is None                         # URA unknown
    assert set(c.rejected) == {"other ephemeris (IODN)", "expired",
                               "clock of another IOD Corr or IOD SSR",
                               "value outside the range (invalid)", "URA unknown (not reliable)"}
    # clocks of type 4 need the mask of their IODP; a flagged frame is not used
    c = pp.PppCorrections()
    clk = {"mt": 4, "epoch": 3600, "iod_ssr": 1, "iodp": 5, "subtype": 0,
           "clocks": [{"iod_corr": 1, "c0": 0.5}]}
    c.add(clk, T0)
    assert not c.clock and c.skipped == {"no mask of this IODP": 1}
    c.add({"mt": 1, "epoch": 3600, "iod_ssr": 1, "iodp": 5, "slots": [pp.sat_slot("gps", 7)]},
          T0, unavailable=True)
    assert c.unavailable == 1 and not c.masks
    c.add({"mt": 1, "epoch": 3600, "iod_ssr": 1, "iodp": 5, "slots": [pp.sat_slot("gps", 7)]},
          T0)
    c.add(clk, T0 + 1)
    assert c.clock[("gps", 7)] == (0.5, 1, 345600.0 + 3600 + 14, 1)


def test_epoch_of_the_day_and_history():
    # BDT second of the day 86390 received 5 s into the next BDT day: the day before
    t_rx = 2 * 86400.0 + 5.0 + 14.0
    assert pp.epoch_to_gps(86390, t_rx) == 86400.0 + 86390 + 14.0
    eph = _gps_eph()
    c = pp.PppCorrections()
    c._keep("orbit", ("gps", 7), 345601.0, (eph["iodc"] % 1024, 2, 0, 0, 0, 10, 345600.0, 1))
    c._keep("clock", ("gps", 7), 345601.0, (1.0, 2, 345600.0, 1))
    c._keep("clock", ("gps", 7), 345607.0, (2.0, 2, 345606.0, 1))
    assert c.for_sat("gps", 7, eph, 345600.5) is None              # nothing received yet
    assert c.for_sat("gps", 7, eph, 345603.0)["c0_m"] == 1.0
    assert c.for_sat("gps", 7, eph, 345608.0)["c0_m"] == 2.0


def test_common_part_per_system():
    e7, e9 = _gps_eph(), nav.example_ephemeris(9, 345600.0, 2448)
    e9["tgd"] = -2e-9
    c = _store(e7, c0=0.5, dcb=1.0)
    c.orbit[("gps", 9)] = (e9["iodc"] % 1024, 2, 0.0, 0.0, 0.0, 0o12, 345600.0, 1)
    c.clock[("gps", 9)] = (-0.3, 2, 345600.0, 1)
    c.set_datum([("gps", 7, e7, 345605.0), ("gps", 9, e9, 345605.0)])
    ch7 = 0.5 + 1.0 - C * e7["tgd"]
    ch9 = -0.3
    assert c.datum["gps"] == pytest.approx((ch7 + ch9) / 2)
    assert c.used == 0 and not c.rejected


def test_search_tracking_and_messages_of_a_geo(tmp_path):
    """A GEO (C60) with PPP-B2b and an MEO (C30) with B-CNAV3 in one E5b recording,
    18 s at 8 MS/s: found, tracked, all frames decoded, the corrections complete."""
    fs, dur = 8e6, 18.0
    corr = _corr(n_gps=8)
    geo, _ = pp.encode_symbols(60, T0, int(dur * 1000) + 100, corr)
    sats = [sg.SatSignal(prn=60, doppler=-180.0, code_phase=2000.3, cn0=44, system="b2b",
                         nav_bits=geo),
            sg.SatSignal(prn=30, doppler=2300.0, code_phase=7000.6, cn0=45, system="b2b",
                         nav_tow_s=T0, nav_week=2448)]
    sz = sg.Scenario(fs=fs, ppm=0.3, seed=5, sats=sats, fc=b2b.F_B2B)
    path = str(tmp_path / "e5b.bin")
    sg.generate_file(path, sz, dur)
    x = iq.read_iq(path, "int8", 0, int(0.02 * fs), remove_dc=True)
    res = acq.acquire(x, b2b.acq_params(fs=fs, prns=[30, 59, 60, 61]))
    assert sorted(k.prn for k in res.found()) == [30, 60]
    tracks = tk.track_all(path, tk.starts_from_acq(res.as_dict()), tk.TrackParams(fs=fs),
                          processes=1)
    tr = next(t for t in tracks if t.prn == 60)
    assert tr.status == "tracking" and np.nanmedian(tr.data["cn0"]) > 41
    ch = pp.decode_track(tr)
    periods = [f.period for f in ch.frames]
    assert len(periods) >= 15 and np.all(np.diff(periods) == 1000)
    assert ch.failed == 0 and not any(f.unavailable for f in ch.frames)
    # frame start = whole BDT second: at the start of the file plus the code delay
    assert (ch.frames[0].sample / fs) % 1.0 == pytest.approx(2000.3 / 10.23e6, abs=2e-6)
    store = pp.PppCorrections()
    for f in ch.frames:
        store.add(f.fields, T0 + f.sample / fs)
    assert set(store.orbit) == set(store.clock) == {pp.slot_sat(s) for s in corr}
    want = corr[pp.sat_slot("gps", 3)]
    assert store.clock[("gps", 3)][0] == pytest.approx(want["clock"]["c0"], abs=0.0008)
    assert store.dcb[("gps", 3)][0][0] == pytest.approx(want["dcb"][0], abs=0.009)


def test_cli_pppb2b_and_pos(tmp_path, capsys):
    fs, dur = 8e6, 16.0
    corr = _corr(n_gps=2)
    geo, _ = pp.encode_symbols(60, T0, int(dur * 1000) + 100, corr)
    sz = sg.Scenario(fs=fs, ppm=0.3, seed=6, fc=b2b.F_B2B, sats=[
        sg.SatSignal(prn=60, doppler=120.0, code_phase=500.0, cn0=46, system="b2b",
                     nav_bits=geo)])
    path = str(tmp_path / "geo.bin")
    sg.generate_file(path, sz, dur)
    meta = {"fs": fs, "fc": b2b.F_B2B, "start_utc": "2026-12-22 01:00:14.000", "format": "int8"}
    (tmp_path / "geo.bin.rec.json").write_text(json.dumps(meta))
    out = str(tmp_path / "ppp.json")
    main(["pppb2b", path, "--json", out])
    text = capsys.readouterr().out
    assert "GEOs found: C60" in text and "mask IODP 3 (IOD SSR 1): 1 BDS, 1 Galileo, 3 GPS" in text
    assert "failed 0" in text
    j = json.loads(open(out).read())
    assert j["t0_gps_tow"] is not None and len(j["messages"]) >= 8
    store = pp.PppCorrections.from_json(out)
    assert ("gps", 3) in store.orbit and ("gps", 3) in store.clock
    # the corrections in the position (here only checked for being read: no L1 file)
    with pytest.raises(SystemExit):
        main(["pos", path, "--pppb2b", out, "--has", out])


def test_position_with_ppp_b2b_corrections():
    """Pseudoranges of satellites whose true orbit and clock are the broadcast ones
    corrected by PPP-B2b (orbit up to 2 m, clock up to 3 m, code biases): with the
    corrections the position is exact, without them off by metres."""
    rx = po.lla_to_ecef(48.0, 11.0, 500.0)
    t_rx = 345605.0
    ephs = {}
    for prn in range(1, 33):
        e = nav.example_ephemeris(prn, 345600.0, 2448)
        if po.azimuth_elevation(rx, po.satellite_position(e, t_rx - 0.07))[1] > 10:
            ephs[prn] = e
    assert len(ephs) >= 6
    r = np.random.default_rng(3)
    store = pp.PppCorrections()
    for prn, e in ephs.items():
        store.orbit[("gps", prn)] = (e["iodc"] % 1024, 1) + tuple(r.uniform(-2, 2, 3)) + \
            (0o12, 345600.0, 1)
        store.clock[("gps", prn)] = (float(r.uniform(-3, 3)), 1, 345600.0, 1)
        store.dcb[("gps", prn)] = ({0: float(r.uniform(-2, 2))}, 345600.0, 1)
    base = dict(ionosphere=False, troposphere=False)
    truth = po.Corrections(ppp=store, **base)
    meas = []
    for prn, e in ephs.items():
        tsv = t_rx - 0.07
        for _ in range(6):
            g = po.sat_model(e, tsv, rx, truth, {}, (48.0, 11.0, 500.0), sat_number=prn)
            tsv = t_rx - (g.model + 1234.5) / C
        meas.append((prn, tsv))
    x0, *_ = po._least_squares(meas, ephs, t_rx, po.Corrections(**base))
    x1, *_ = po._least_squares(meas, ephs, t_rx, po.Corrections(ppp=store, **base))
    assert np.linalg.norm(x0 - rx) > 1.0 and np.linalg.norm(x1 - rx) < 0.02
