"""Stage 14: the E5b band – Galileo E5b (OS SIS ICD 2.3) and BeiDou B2b
(BDS-SIS-ICD-B2b-1.0): codes, messages, tracking, position."""

import numpy as np
import pytest

from gnsslab import (acquisition as acq, b2b, bcnav1, bcnav3, e5b, inav, iq, navigation as nav,
                     position as po, signalgen as sg, tracking as tk)

T0 = 345598.5


def test_e5b_codes_match_tables_19_and_20():
    for comp, table in (("I", e5b.START_I), ("Q", e5b.START_Q)):
        assert len(table) == 50
        for n, (_, first) in table.items():
            assert int(e5b.first_chips_hex(n, comp), 16) == first, (comp, n)
    assert list(e5b.CS4_SIGN) == [-1, -1, -1, 1]                          # 1110
    assert e5b.secondary_q(1).size == 100 and len(set(e5b.CS100.values())) == 50
    c = e5b.code(5)
    assert max(abs(np.dot(c, e5b.code(p, q))) for p in (6, 7) for q in "IQ") < 600


def test_b2b_codes_match_table_5_1():
    assert sorted(b2b.DATA) == list(range(6, 59))
    for prn, (_, first, last) in b2b.DATA.items():
        bits = b2b.code_bits(prn)
        assert b2b.octal(bits[:24]) == first and b2b.octal(bits[-24:]) == last, prn


# ICD annex (1): LDPC(162,81) encoding example
_CODEWORD = (
    "001010 110010 010011 100001 001010 100110 010000 101001 101100 101111 011100 000101 "
    "001110 111010 001001 110100 100010 111111 000101 011100 000110 111101 000000 110001 "
    "110100 110111 000101 011001 010000 110011 011011 111010 001011 010000 001001 001000 "
    "110111 100101 100011 001001 110110 100111 010110 100000 011001 000100 001111 000111 "
    "001011 001111 011010 000011 111001 111100 011111 011111 010101 111001 010111 000111 "
    "110001 011000 001111 011001 000110 001000 111100 111101 100100 000011 001111 010110 "
    "110100 000000 000010 001010 101001 101110 101001 011100 100011 100100 101110 111001 "
    "000000 110111 000001 010110 101101 110010 001001 011011 001001 011010 000011 001011 "
    "101001 010101 011111 001101 101011 011110 001101 111101 011111 010100 001000 000110 "
    "100100 000011 101101 001100 111001 111011 010111 001010 101011 101101 111111 000001 "
    "111100 001111 101111 001010 000110 101000 111000 011000 000010 010011 010011 101110 "
    "101011 010011 111101 011010 000001 000111 111101 001011 110111 110000 101011 110001 "
    "101100 110010 011011 011111 011011 001100 111100 110011 111010 001111 000110 011101 "
    "111101 100111 100110 000101 110101 100010 "
)


def test_ldpc_matches_icd_example():
    cw = np.array([int(c) for c in _CODEWORD.replace(" ", "")], dtype=np.int8)
    assert cw.size == 972
    assert not bcnav1.syndrome(bcnav1.bits_to_gf(cw), 162).any()
    assert np.array_equal(bcnav1.ldpc_encode(cw[:486]), cw)


def test_bcnav3_messages_and_ephemeris():
    raw = bcnav3._raw_example(25, 345600.0, 1092)
    for mt in bcnav3.TYPES:
        bits = bcnav3.encode_message(bcnav3.message_values(mt, 345588.0, raw, 1092))
        assert bits.size == 486 and bcnav3._crc_ok(bits)
        f = bcnav3.parse_message(bits)
        assert (f["mt"], f["sow"]) == (mt, 345588)
    e = bcnav3.example_ephemeris(25, 345600.0, 1092)
    assert e["system"] == "b2b" and e["week"] == 2448 and e["health"] == 0
    t = 345590.0 + bcnav3.BDT_GPS_S
    assert abs(nav.clock_correction(e, t) - nav.clock_correction(e, t, with_tgd=False)
               + e["tgd_b2bi"]) < 1e-15                                   # equation 7-4
    b1c = dict(e, system="beidou")
    assert np.allclose(po.satellite_position(e, t), po.satellite_position(b1c, t))
    # no issue number: a clock of another reference time must not be used
    ch = bcnav3.Bcnav3Channel(prn=25)
    for mt, toe in ((10, 345600.0), (30, 349200.0)):
        r = bcnav3._raw_example(25, toe, 1092)
        f = bcnav3.parse_message(bcnav3.encode_message(bcnav3.message_values(mt, toe, r, 1092)))
        ch.frames.append(bcnav3.Frame(0, 0, 0.0, f, toe))
    bcnav3.assemble(ch)
    assert ch.ephemeris is None and "type 30" in ch.note


def test_bcnav3_frames_with_noise_and_changing_polarity():
    sym, lead = bcnav3.encode_symbols(25, 2448, T0, 5000)
    assert lead == 500
    soft = -1.0 * sym[lead:lead + 4600].astype(np.float64)
    soft[2000:] *= -1.0                       # half-cycle slip inside the second frame
    rng = np.random.default_rng(1)
    soft += rng.normal(0, 0.6, soft.size)     # about 5 % wrong symbols
    frames, failed = bcnav3.decode_frames(soft, 25)
    assert [i for i, _ in frames] == [500, 2500, 3500] and failed == 1
    assert [bcnav3.parse_message(b)["sow"] for _, b in frames] == [345585, 345587, 345588]
    again, _ = bcnav3.decode_frames(soft, 25, skip={500, 2500})
    assert [i for i, _ in again] == [3500]


def test_bcnav3_weak_signal_with_phase_noise():
    """35 dB-Hz and a wandering phase error of the PLL: the smoothed phase saves
    frames; with a phase error that changes within a few ms the phase of the PLL
    is the better one and has to remain as second try."""
    from types import SimpleNamespace
    from gnsslab.tracking import MODE_PLL
    sym, _ = bcnav3.encode_symbols(25, 2448, T0, 20000)
    n = sym.size
    sigma = np.sqrt(1.0 / (2.0 * 10 ** 3.5 * 1e-3))            # per component, 1 ms
    mode = np.full(n, MODE_PLL)
    mode[:50] = 0

    def frames(width, deg):
        rng = np.random.default_rng(1)
        ph = np.convolve(rng.normal(size=n + width), np.hanning(width), mode="valid")[:n]
        ph *= np.radians(deg) / ph.std()
        z = (1.0 - 2.0 * sym) * np.exp(1j * ph) \
            + sigma * (rng.normal(size=n) + 1j * rng.normal(size=n))
        tr = SimpleNamespace(prn=25, k0=0, data={"ip": z.real, "qp": z.imag, "mode": mode,
                                                 "sample": np.arange(n)})
        one = [bcnav3.soft_symbols(tr, smooth) for smooth in (True, False)]
        assert all(np.isnan(x[:50]).all() and np.isfinite(x[50:]).all() for x in one)
        ch = bcnav3.decode_track(tr)
        periods = [f.period for f in ch.frames]
        assert periods == sorted(set(periods))
        return [len(bcnav3.decode_frames(x, 25)[0]) for x in one] + [len(periods)]

    smooth, plain, both = frames(60, 55.0)
    assert smooth >= plain + 5 and both >= smooth
    smooth, plain, both = frames(20, 35.0)
    assert plain >= smooth + 5 and both >= plain


def test_e5b_clock_uses_the_scaled_group_delay():
    e = inav.example_ephemeris_e5b(11, 345600.0, 1424)
    assert e["system"] == "e5b" and e["health"] == 0
    assert abs(e["tgd"] - (1575.42 / 1207.14) ** 2 * e["bgd_e1e5b"]) < 1e-18


def test_satellite_ids():
    for system, prn, label in (("e5b", 36, "E36 E5b"), ("b2b", 19, "C19 B2b")):
        i = po.sat_id(system, prn)
        assert po.system_of(i) == system and po.sat_label(i) == label
        assert po.carrier_hz(i) == 1207.14e6
    assert po.system_of(po.sat_id("b2a", 58)) == "b2a" and not po.is_b2a(po.sat_id("e5b", 1))


def _track(path, sz, fs, system, mod, ms):
    prns = [s.prn for s in sz.sats if s.system == system]
    x = iq.read_iq(path, "int8", 0, int(ms / 1000 * fs), remove_dc=True)
    res = acq.acquire(x, mod.acq_params(fs=fs, ms=ms, prns=prns + [50 if system == "b2b" else 2]))
    assert sorted(k.prn for k in res.found()) == sorted(prns)
    for k in res.found():
        s = next(q for q in sz.sats if q.prn == k.prn and q.system == system)
        assert abs(k.doppler - sz.measured_doppler(s)) < 120
    return tk.track_all(path, tk.starts_from_acq(res.as_dict()), tk.TrackParams(fs=fs),
                        processes=1)


def test_search_tracking_messages_and_position(tmp_path):
    """Three Galileo and three BeiDou satellites in one E5b recording, 32 s at 8 MS/s."""
    fs, dur = 8e6, 32.0
    f = po.maidenhead_square("JN58")
    sz, rx = po.scenario_from_orbits(f["lat"], f["lon"], 75.0, T0, dur, fs=fs, max_sats=3, seed=4,
                                     ppm=0.5, e5b=True, b2b=True, cn0=(44, 46))
    assert sorted(s.system for s in sz.sats) == ["b2b"] * 3 + ["e5b"] * 3
    path = str(tmp_path / "e5b.bin")
    sg.generate_file(path, sz, dur)
    gal = _track(path, sz, fs, "e5b", e5b, 10)
    bds = _track(path, sz, fs, "b2b", b2b, 20)
    for tr in gal + bds:
        assert tr.status == "tracking", tr.name
        assert np.nanmedian(tr.data["cn0"]) > (40 if tr.system == "e5b" else 43)
    navc = inav.decode(gal) + bcnav3.decode(bds)
    for k in navc:
        tm = k.time_mark()
        scale = bcnav3.BDT_GPS_S if k.system == "b2b" else 0.0
        assert tm is not None and (tm["tow_s"] - scale) % (1 if scale else 2) == 0, k.note
        assert 0.06 < tm["sample"] / fs - (tm["tow_s"] - T0) < 0.1, k.prn      # travel time
        assert k.ephemeris is not None and k.ephemeris["system"] == k.system, k.note
        if k.system == "e5b":
            assert k.crc_errors == 0
        else:
            assert len(k.frames) >= 29 and k.failed == 0
    chans, notes = po.channels_from(gal + bds, navc)
    assert len(chans) == 6, notes
    sols = po.positions(chans, fs, 1.0, po.Corrections(isb="fixed"))
    err = [np.linalg.norm(s.ecef - rx) for s in sols]
    assert len(err) >= 20 and np.median(err) < 15, (len(err), np.median(err))


def test_pilot_secondary_code_is_found():
    rng = np.random.default_rng(2)
    sec = e5b.secondary_q(12).astype(float)
    noise = (rng.normal(size=200) + 1j * rng.normal(size=200)) / np.sqrt(2)
    k = 60 + np.arange(200)                                       # 60 ms after a symbol start
    for start, sign in ((36, 1.0), (92, -1.0)):
        p = sign * np.sqrt(10 ** 2.8 / 1000) * sec[(k - start) % 100] + noise      # 28 dB-Hz
        assert tk.pilot_sync(p, 60, sec, 4, 20)[:2] == (start, sign)
        # 40 Hz off, the NCO wandering meanwhile
        nco = 0.3 * np.sin(np.arange(200) / 15.0)
        turned = p * np.exp(2j * np.pi * (0.04 * np.arange(200) - nco))
        found = tk.pilot_sync(turned, 60, sec, 4, 20, nco)
        assert found[0] == start and abs(found[2] - 40.0) < 1.5
    assert tk.pilot_sync(noise, 60, sec, 4, 20) is None
    assert tk.pilot_sync(0 * noise, 60, sec, 4, 20) is None


def test_cn0_of_the_pilot_is_steady_for_weak_and_strong_signals():
    rng = np.random.default_rng(1)
    for cn0 in (28.0, 35.0, 45.0, 52.0):
        a = np.sqrt(10 ** (cn0 / 10) / 1000)
        est = []
        for _ in range(200):                       # windows of 200 ms, phase wobbling 5°
            p = a * np.exp(1j * np.repeat(rng.normal(0, 0.09, 10), 20)) \
                + (rng.normal(size=200) + 1j * rng.normal(size=200)) / np.sqrt(2)
            b = p.reshape(10, 20)
            est.append(tk._cn0_pilot(b.sum(axis=1), (np.abs(b) ** 2).sum(axis=1), 20))
        assert abs(np.median(est) - cn0) < 0.4 and np.std(est) < 2.0 and min(est) > cn0 - 8


def test_weak_e5b_satellite_is_followed_on_the_pilot_and_found_again_after_a_gap():
    """28 dB-Hz: the data component alone does not hold it. 8 missing ms put the
    secondary code of the pilot out of step: it is searched again."""
    from types import SimpleNamespace
    from gnsslab.e5btracking import E5bTracker
    fs, dur, cut, gap = 8e6, 14.0, int(8 * 8e6), int(0.008 * 8e6)
    f = po.maidenhead_square("JN58")
    weak, strong = (po.scenario_from_orbits(
        f["lat"], f["lon"], 75.0, T0, dur, fs=fs, max_sats=1, seed=4, ppm=0.5, e5b=True,
        cn0=(c, c))[0] for c in (31, 46))                        # both components together
    s, n = weak.sats[0], int(dur * fs)
    gen = sg.Generator(weak, n)
    x = np.concatenate([gen.block(i, min(1 << 20, n - i)) for i in range(0, n, 1 << 20)])
    x = np.concatenate([x[:cut], x[cut + gap:]]).astype(np.complex64)
    res = acq.acquire(sg.Generator(strong, n).block(0, int(0.02 * fs)).astype(np.complex64),
                      e5b.acq_params(fs=fs, ms=10, prns=[s.prn]))     # start values only
    start = tk.starts_from_acq(res.as_dict())[0]
    src = SimpleNamespace(get=lambda pos, m: x[pos:pos + m])
    out = {}
    for pilot in (True, False):
        v = E5bTracker(src, start, tk.TrackParams(fs=fs, pilot=pilot))
        v.advance(x.size)
        v.finish()
        out[pilot] = v
    v = out[True]
    d = v.track().data
    assert v.status == "tracking" and v.pilot_from < 1.0
    lock = np.asarray(d["lock"])
    assert np.nanmedian(lock[4000:7800]) > 0.85 and np.nanmedian(lock[-3000:]) > 0.85
    assert abs(np.nanmedian(d["f_carrier"][-3000:]) - weak.measured_doppler(s)) < 25
    other = out[False]
    assert other.pilot_from is None
    assert other.status != "tracking" or np.nanmedian(other.track().data["lock"][4000:]) < 0.7


def test_tracks_of_two_systems_with_the_same_number_are_kept_apart(tmp_path):
    par = tk.TrackParams()
    trs = [tk.Track(prn=21, fs=4e6, data={key: np.full(3, v) for key in tk.FIELDS}, system=s,
                    pilot_from_s=p,
                    start=tk.ChannelStart(21, 0.0, 0.0, system=s))
           for s, v, p in (("e5b", 1.0, 1.5), ("b2b", 2.0, None), ("gps", 3.0, None))]
    path = str(tmp_path / "t.npz")
    tk.save(path, trs, par, "x")
    back, _ = tk.load(path)
    assert [(t.system, t.data["ip"][0], t.pilot_from_s) for t in back] == \
        [("e5b", 1.0, 1.5), ("b2b", 2.0, None), ("gps", 3.0, None)]


def test_live_receiver_finds_a_gap_of_whole_code_periods(tmp_path, monkeypatch):
    """Live replay with one satellite of each system and 8 ms missing after 11 s: code
    phase and CS4 raster stay, so only the time marks show the gap."""
    from gnsslab import live
    fs, dur, cut, gap = 8e6, 40.0, int(11 * 8e6), int(0.008 * 8e6)
    f = po.maidenhead_square("JN58")
    sz, _ = po.scenario_from_orbits(f["lat"], f["lon"], 75.0, T0, dur, fs=fs, max_sats=1, seed=4,
                                    ppm=0.5, e5b=True, b2b=True, cn0=(46, 46))
    path = str(tmp_path / "live.bin")
    gen, n, pos = sg.Generator(sz, int(dur * fs)), int(dur * fs), 0
    while pos < n:
        x = gen.block(pos, min(1 << 20, n - pos))
        i = np.arange(pos, pos + x.size)
        iq.write_iq(path, x[(i < cut) | (i >= cut + gap)], "int8", append=pos > 0)
        pos += x.size
    prn = {s.system: s.prn for s in sz.sats}
    for system, p in prn.items():
        info = live.SYSTEM_INFO[system]
        monkeypatch.setitem(live.SYSTEM_INFO, system, info[:2] + ([p],) + info[3:])
    msgs = []
    q = live.FileSource(path, fs, speed=0)
    r = live.LiveReceiver(q, live.LiveParams(fs=fs, systems=("e5b", "b2b"), min_sats=1,
                                             wait_for_search=True, spaceweather=False),
                          message=msgs.append)
    z = r.run()
    text = "\n".join(msgs)
    for name, scale in ((f"E{prn['e5b']:02d} E5b", "GST"), (f"C{prn['b2b']:02d} B2b", "BDT")):
        assert f"new {name}" in text and f"{name}: ephemeris received" in text, text
        assert f"{name}: back after the jump" in text, text
        assert next(c for c in z["channels"] if c["name"] == name)["subframes"] >= 4
    assert text.count("signal jump") == 1 and "moved by +8 ms" in text, text
    assert "OSNMA" not in text and "Guard alarm" not in text, text
    for lc in r.channels.values():                 # marks of the time after the gap
        per, tow = lc.time_mark
        v = lc.tracker
        sample = v.data["sample"][per - v.k0] + gap
        assert 0.06 < sample / fs - (tow - T0) < 0.1
        assert lc.eph["system"] == lc.system and live._health_text(lc.eph)


def test_command_line_position(tmp_path, capsys):
    """synth → nav → pos for the two systems together."""
    from gnsslab.cli import main
    path, tracks = str(tmp_path / "c.bin"), str(tmp_path / "t.npz")
    main(["synth", path, "--e5b", "--b2b", "--locator", "JN58", "--count", "3", "--duration", "32",
          "--fs", "8M", "--tow", str(T0), "--cn0-min", "45", "--cn0-max", "47"])
    main(["track", path, "--system", "e5b+b2b", "--npz", tracks, "--no-stored-drift"])
    main(["nav", path, "--system", "e5b+b2b", "--tracks", tracks])
    out = capsys.readouterr().out
    assert "Galileo E5b" in out and "E5b  " in out and "TGD B2bI" in out and "BGD(E1,E5b)" in out
    main(["pos", path, "--system", "e5b+b2b", "--tracks", tracks, "--reference", "JN58",
          "--no-stored-drift", "--no-spaceweather"])
    out = capsys.readouterr().out
    assert "BDGIM" in out and "locator JN58" in out, out
    assert "B2b bias" in out or "E5b bias" in out, out


def test_filter_keeps_the_bias_when_the_clock_reference_changes():
    """E5b and B2b are each other's clock reference, whichever has more satellites:
    the filter keeps one bias, with its sign, instead of one per reference."""
    from unittest import mock
    from gnsslab import estimation as es
    est = es.Estimator(1e6)
    seen = []

    def solve(meas, ephs, t_rx, corr, mask, sample=0.0, **kw):
        seen.append(corr)
        sol = po.Solution.__new__(po.Solution)
        sol.__dict__.update({f: None for f in po.Solution.__dataclass_fields__})
        bias = {"isb_b2b_m": 12.0} if len(seen) == 1 else {"isb_e5b_m": -12.0}
        sol.__dict__.update(bias, sats=[])
        return sol

    ch = [mock.Mock(prn=po.E5B_ID + i, t_sv=lambda s: 1.0, cn0_at=lambda s: 40.0,
                    phase=lambda s: None, doppler=lambda *a: None) for i in range(1, 5)]
    est.par.solver, est.par.smoothing = "ls", False
    with mock.patch.object(po, "solve", solve):
        for s in (1.0, 2.0, 3.0):
            est.epoch(ch, s, 1.07)
    assert est.isb_b2b == 12.0


@pytest.mark.parametrize("cn0, seed", ((32.0, 1), (32.0, 2), (30.0, 3)))
def test_weak_b2b_is_held(tmp_path, cn0, seed):
    """At 32 dB-Hz the PLL was lost in 11 of 12 cases: the FLL, noisy from ms to ms, gave a
    wrong start and disturbed it (27 Dec 2026). Now the squared prompts of the first second
    give the frequency."""
    fs, dur, fd, sigma = 8e6, 6.0, 1500.0, 20.0
    rng = np.random.default_rng(seed)
    code = b2b.code(25).astype(np.float32)
    symbols = rng.integers(0, 2, int(dur * 1000) + 20) * 2 - 1
    n, block = int(dur * fs), int(fs / 2)
    path = str(tmp_path / "weak.bin")
    with open(path, "wb") as fh:
        for begin in range(0, n, block):
            k = np.arange(begin, begin + block, dtype=np.float64)
            chip = (k * b2b.F_CHIP * (1 + fd / b2b.F_B2B) / fs).astype(np.int64)
            s = np.sqrt(10 ** (cn0 / 10) * 2 * sigma ** 2 / fs) * code[chip % code.size] \
                * symbols[chip // code.size] * np.exp(2j * np.pi * (fd * k / fs % 1.0))
            y = np.stack([s.real, s.imag], 1) + rng.normal(0, sigma, (block, 2))
            np.clip(np.round(y), -127, 127).astype(np.int8).tofile(fh)
    start = tk.ChannelStart(prn=25, doppler=fd + 20.0, code_start_sample=0.0, system="b2b")
    tr = tk.track_channel(path, start, tk.TrackParams(fs=fs))
    assert tr.status == "tracking"
    f = tr.data["f_carrier"][3000:]
    assert abs(f.mean() - fd) < 0.5 and f.std() < 4.0
    m = min(len(tr.data["ip"]), symbols.size)
    right = np.mean(np.sign(tr.data["ip"][3000:m]) == symbols[3000:m])
    assert max(right, 1 - right) > 0.88
