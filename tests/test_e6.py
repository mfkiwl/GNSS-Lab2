"""Stage 17: Galileo E6 – E6-B/C codes (Codes Technical Note, issue 1), C/NAV and
the High Accuracy Service (HAS SIS ICD 1.0): codes, pages, Reed-Solomon,
message type 1, tracking with synthetic signals."""

import hashlib
import json

import numpy as np
import pytest

from gnsslab import acquisition as acq, e6, e6codes, has, iq, signalgen as sg, tracking as tk
from gnsslab.cli import main

# HAS SIS ICD 1.0, annex C: a C/NAV page and the 15 encoded pages of a message
_CNAV_PAGE = (
    "fffc17b8 de11ef1d 27adf5c5 d0911e23 ed151a46 30009cab af05524b 31bad569 62038986 "
    "eb8c5c68 8f742f95 8bf235bf 623988a7 0a79f632 677d0c46 90000000 "
)
_PAGES = {
    55: ("132 123 199 73 235 125 113 116 36 71 136 251 69 70 145 140 0 39 42 235 193 84 146 "
         "204 110 181 90 88 128 226 97 186 227 23 26 35 221 11 229 98 252 141 111 216 142 98 "
         "41 194 158 125 140 153 223 "),
    56: ("52 154 227 99 77 33 11 173 50 147 166 127 182 33 1 233 221 84 48 123 198 121 237 105 "
         "155 213 12 174 174 197 100 133 243 248 22 84 12 174 206 164 198 22 146 238 91 24 202 "
         "171 181 189 162 121 57 "),
    57: ("85 1 29 145 14 230 225 85 194 242 140 77 215 250 214 40 200 226 106 5 171 215 135 "
         "151 77 226 225 111 142 246 176 156 0 215 18 228 41 8 34 151 24 174 236 105 28 5 39 "
         "243 194 63 128 181 19 "),
    58: ("44 163 27 35 21 83 238 106 156 122 59 255 250 132 43 45 12 243 8 9 16 185 194 2 126 "
         "136 115 220 237 47 141 167 212 35 164 47 217 206 88 195 238 68 125 44 175 49 177 138 "
         "4 213 165 186 120 "),
    59: ("55 190 96 216 35 121 141 182 26 28 152 34 238 248 75 122 213 237 99 213 34 61 152 "
         "173 145 204 133 143 64 117 119 92 224 76 187 36 160 208 177 95 127 213 58 214 134 44 "
         "121 248 82 63 169 191 75 "),
    174: ("187 28 69 29 89 4 160 228 22 185 43 88 154 12 86 206 43 199 115 152 40 239 11 192 73 "
         "228 145 24 154 41 63 49 40 36 224 176 100 94 31 100 152 109 111 135 185 118 207 58 "
         "18 247 59 144 33 "),
    175: ("117 25 72 154 251 194 111 69 202 191 253 159 120 178 246 68 171 41 251 163 124 202 "
         "254 239 152 25 2 5 204 223 192 231 250 120 193 179 234 80 108 166 166 167 210 195 99 "
         "135 159 118 132 143 164 128 36 "),
    176: ("143 12 156 52 139 203 193 61 89 3 53 84 14 168 101 194 207 61 113 59 188 39 200 99 "
         "26 41 88 222 211 134 178 117 71 15 136 150 150 65 88 124 204 128 23 28 51 166 204 "
         "221 251 63 53 44 190 "),
    187: ("203 226 36 10 145 27 54 129 243 142 43 63 242 57 243 98 229 59 74 201 41 44 96 199 "
         "124 97 197 70 118 78 134 66 106 138 68 197 64 140 187 91 201 10 138 135 16 254 109 "
         "113 144 220 128 204 93 "),
    188: ("29 55 158 167 195 223 144 158 158 116 87 219 101 36 71 28 189 52 215 17 199 92 176 "
         "139 74 132 108 3 25 126 46 191 226 239 14 161 44 70 247 253 202 246 58 36 35 29 77 "
         "144 52 14 217 139 221 "),
    239: ("122 57 40 21 48 65 99 21 77 50 204 30 233 166 117 3 48 3 115 250 224 78 143 108 245 "
         "144 255 199 147 114 161 38 145 41 107 172 132 82 95 202 166 152 75 83 88 143 25 25 "
         "186 202 151 159 222 "),
    240: ("125 19 56 207 112 92 184 147 239 181 113 209 24 245 173 57 173 51 3 160 148 255 182 "
         "92 140 168 146 194 234 61 53 190 137 15 91 228 231 9 111 222 52 62 205 189 90 185 "
         "129 222 74 19 154 94 29 "),
    241: ("161 204 117 222 253 61 201 66 207 106 21 166 117 149 224 164 249 50 45 172 71 205 29 "
         "87 112 81 177 95 215 130 214 162 83 43 182 9 188 112 183 111 5 174 231 176 103 151 "
         "117 7 232 167 19 33 234 "),
    252: ("207 147 205 21 140 244 31 178 149 173 157 33 161 85 130 130 237 116 136 51 54 137 "
         "106 123 126 234 208 57 145 34 116 229 209 226 26 86 63 239 245 210 21 211 61 189 43 "
         "85 215 103 160 170 234 163 56 "),
    253: ("215 200 167 19 210 166 18 96 224 77 5 145 106 148 222 103 157 196 233 132 109 61 229 "
         "187 163 152 17 62 27 210 42 67 181 2 23 108 68 206 189 76 58 39 164 43 254 9 87 41 "
         "18 228 135 212 165 "),
}
_MESSAGE_SHA256 = "3f896fde679ee458634eed9e0ad782d637845916f01d00997a2c3bbd0f9293f1"   # its decoded message (795 octets)
_MESSAGE_HEAD = "000cc00b20ffdfffff008100f7ffff7df55ffdfe0beee8a7"


def _pages():
    return {p: bytes(int(x) for x in s.split()) for p, s in _PAGES.items()}


def test_codes_from_the_technical_note():
    assert len(e6codes.E6B) == len(e6codes.E6C) == len(e6codes.CS100) == 50
    for comp in "BC":
        bits = [e6.code_bits(n, comp) for n in range(1, 51)]
        assert all(b.size == 5115 for b in bits)
        assert all(abs(int(b.sum()) * 2 - 5115) <= 1 for b in bits)       # balanced
        assert len({b.tobytes() for b in bits}) == 50
    # first chips, as the table starts: E6-B code 1 "E6648AA5…"
    assert "".join(map(str, e6.code_bits(1, "B")[:16])) == "1110011001100100"
    # every code ends with one filled-up zero (1279 hex symbols)
    assert all(int(h[-1], 16) & 1 == 0 for h in e6codes.E6B + e6codes.E6C)
    c = e6.code(7)
    f = np.fft.fft(c)
    for other in (e6.code(8), e6.code(7, "C")):
        cross = np.abs(np.fft.ifft(f * np.conj(np.fft.fft(other))).real).max()
        assert cross < 0.07 * 5115
    s = e6.secondary_c(1)
    assert s.size == 100 and "".join("0" if v > 0 else "1" for v in s[:8]) == "10000011"  # 83…


def test_icd_page_header_and_crc():
    bits, ok = has.page_from_hex(_CNAV_PAGE)
    assert ok
    p = has.parse_page(bits)
    assert (p.hass, p.mt, p.mid, p.ms, p.pid) == (0, 1, 15, 15, 55)
    assert list(p.octets) == [int(x) for x in _PAGES[55].split()]
    bad = bits.copy()
    bad[100] ^= 1
    assert has.parse_page(bad).octets != p.octets


def test_reed_solomon_decodes_the_icd_example():
    pages = _pages()
    msg = has.rs_decode(pages, 15)
    assert hashlib.sha256(msg).hexdigest() == _MESSAGE_SHA256
    assert msg.hex().startswith(_MESSAGE_HEAD)
    # any 15 of the 255 encoded pages give it back
    enc = has.rs_encode(msg, 15)
    assert all(enc[p - 1] == v for p, v in pages.items())
    assert has.rs_decode({p: enc[p - 1] for p in range(200, 215)}, 15) == msg
    assert has.rs_decode(dict(list(pages.items())[:14]), 15) is None
    G = has.generator_matrix()
    assert G.shape == (255, 32) and np.array_equal(G[:32], np.eye(32, dtype=np.int64))


def test_type_1_message_of_the_icd_example():
    msg = has.rs_decode(_pages(), 15)
    m = has.parse_mt1(msg, {})
    assert m.flags == (True, True, False, False, True, True) and not m.note
    gps, gal = m.mask
    assert (gps.gnss, len(gps.prns), 11 not in gps.prns) == ("gps", 31, True)
    assert (gal.gnss, len(gal.prns)) == ("galileo", 22)
    assert gal.signals == [1, 4, 7, 13]                    # E1-C, E5a-Q, E5b-Q, E6-C
    r = np.array([v[1:] for v in m.orbit.values()])
    assert len(r) > 40 and np.abs(r).max() < 5.0          # orbit corrections: decimetres to metres
    assert all(abs(v) < 20 for row in m.code_bias.values() for v in row.values())
    # a message with only clocks needs the mask of an earlier one
    masks = {m.mask_id: m.mask}
    clk = has.Mt1(toh=10, flags=(False, False, True, False, False, False), mask_id=m.mask_id,
                  iod_set=m.iod_set, mask=m.mask, clock={("gps", 1): 0.5, ("galileo", 3): None})
    data, k = has.encode_mt1(clk)
    got = has.parse_mt1(data, masks)
    assert got.clock[("gps", 1)] == pytest.approx(0.5) and got.clock[("galileo", 3)] is None
    assert has.parse_mt1(data, {}).note == f"mask {m.mask_id} not received yet"


def test_type_1_round_trip_and_time_of_hour():
    m = has.example_mt1(prns=(2, 5, 30), seed=4)
    data, k = has.encode_mt1(m)
    got = has.parse_mt1(data, {})
    assert got.mask == m.mask and (got.toh, got.mask_id, got.iod_set) == (1200, 3, 7)
    for key, (iod, *v) in m.orbit.items():
        assert got.orbit[key][0] == iod
        assert np.allclose(got.orbit[key][1:], v, atol=0.005)
    for key, v in m.clock.items():
        assert got.clock[key] == pytest.approx(v, abs=0.0013)
    assert got.code_bias[("galileo", 5)]["E6-C"] == pytest.approx(
        m.code_bias[("galileo", 5)]["E6-C"], abs=0.011)
    assert has.message_time(1200, 7200 + 1250) == 7200 + 1200
    assert has.message_time(3590, 7200 + 5) == 3600 + 3590        # hour changed meanwhile


def test_cnav_page_with_noise_and_inverted_polarity():
    rng = np.random.default_rng(1)
    body = has.header_bits(1, 1, 9, 2, 77) + list(rng.integers(0, 2, 424))
    sym = has.page_symbols(body)
    assert sym.size == 1000 and np.array_equal(sym[:16], 1 - 2.0 * has.SYNC)
    soft = sym[16:] + rng.normal(0, 0.8, 984)
    bits, q = has.read_page(soft)
    assert bits is not None and list(bits) == body and q > 0.3
    p = has.parse_page(bits)
    assert (p.hass, p.mid, p.ms, p.pid, p.status) == (1, 9, 2, 77, "operational")
    assert has.read_page(-soft)[0] is None                             # polarity matters
    dummy = has._to_bits(has.DUMMY_HEADER, 24) + [0] * 424
    assert has.parse_page(dummy) is None
    col = has.HasCollector()
    assert col.add(None) is None and col.dummies == 1


def test_search_tracking_pages_and_messages(tmp_path):
    """Three satellites in an E6 recording, 5 s at 12 MS/s: pilot found, C/NAV
    pages without CRC errors, page starts on whole GST seconds, the type-1
    message completed from the pages of all three."""
    fs, dur, tow = 12e6, 5.0, 345600.3
    sats = [sg.SatSignal(prn=p, doppler=d, code_phase=c, cn0=46, system="e6", nav_tow_s=tow)
            for p, d, c in ((3, 1200, 100.5), (11, -2500, 3000.2), (24, 300, 4800.7))]
    sz = sg.Scenario(fs=fs, ppm=0.5, seed=3, sats=sats, fc=e6.F_E6)
    path = str(tmp_path / "e6.bin")
    sg.generate_file(path, sz, dur)
    x = iq.read_iq(path, "int8", 0, int(0.02 * fs), remove_dc=True)
    res = acq.acquire(x, e6.acq_params(fs=fs, prns=[3, 11, 24, 7]))
    assert sorted(k.prn for k in res.found()) == [3, 11, 24]
    for k in res.found():
        s = next(q for q in sats if q.prn == k.prn)
        assert abs(k.doppler - sz.measured_doppler(s)) < 60
    tracks = tk.track_all(path, tk.starts_from_acq(res.as_dict()), tk.TrackParams(fs=fs),
                          processes=1)
    for tr in tracks:
        assert tr.status == "tracking" and tr.name.endswith(" E6")
        assert tr.pilot_from_s is not None and tr.pilot_from_s < 1.0
        assert np.nanmedian(tr.data["cn0"]) > 41
    chans, col = has.decode(tracks)
    for ch in chans:
        assert ch.crc_ok >= 4 and ch.crc_bad == 0
        # page start = whole GST second: 0.7 s after the start plus the travel time
        assert ch.page_start_sample / fs == pytest.approx(0.7, abs=0.002)
    ref = has.example_mt1()
    assert len(col.messages) == 1 and col.repeats >= 3          # the same message every second
    m = col.messages[0]
    assert m.prns and m.k == has.encode_mt1(ref)[1]
    got = has.parse_mt1(m.data, {})
    assert got.mask == ref.mask and set(got.orbit) == set(ref.orbit)


def test_cli_has(tmp_path, capsys):
    fs = 12e6
    sats = [sg.SatSignal(prn=p, doppler=d, code_phase=c, cn0=47, system="e6",
                         nav_tow_s=345600.0) for p, d, c in ((5, 800, 10.0), (19, -1500, 2500.0))]
    path = str(tmp_path / "e6.bin")
    sg.generate_file(path, sg.Scenario(fs=fs, seed=5, sats=sats, fc=e6.F_E6), 3.5)
    js = str(tmp_path / "has.json")
    assert main(["has", path, "--fs", "12e6", "--fc", "1278.75e6", "--processes", "1",
                 "--json", js]) in (0, None)
    out = capsys.readouterr().out
    assert "found: E05" in out and "E19" in out and "received again" in out
    assert "mask: galileo 3 satellites" in out and "orbit: 3 satellites" in out
    with open(js, encoding="utf-8") as fh:
        j = json.load(fh)
    assert j["stage"] == "has" and j["messages"] and j["messages"][0]["blocks"][:2] == ["mask", "orbit"]
    with pytest.raises(SystemExit):
        main(["has", path, "--fs", "12e6", "--fc", "1176.45e6"])


# --- applying the corrections (ICD section 7) ---------------------------------
def _gps_eph():
    from gnsslab import navigation as nav
    e = nav.example_ephemeris(7, 345600.0, 2448)
    e.setdefault("iode", 33)
    e["tgd"] = 5e-9
    return e


def _store(eph, cb, ntw=(0.0, 0.0, 0.0), dc=0.0, t=345600.0, iod=None):
    h = has.HasCorrections()
    key = ("gps", 7)
    h.orbit[key] = (eph["iode"] if iod is None else iod, *ntw, t, 300.0, 1)
    h.clock[key] = (dc, t, 60.0, 1)
    h.code_bias[key] = {"L1 C/A": cb}
    return h


def test_ntw_rotation():
    x = np.array([26.56e6, 0.0, 0.0])
    v = np.array([0.0, 3.87e3, 0.0])
    assert np.allclose(has.ntw_to_ecef(x, v, (1.0, 0.0, 0.0)), [1, 0, 0])     # radial: outwards
    assert np.allclose(has.ntw_to_ecef(x, v, (0.0, 2.0, 0.0)), [0, 2, 0])     # along the velocity
    assert np.allclose(has.ntw_to_ecef(x, v, (0.0, 0.0, 3.0)), [0, 0, 3])     # x × v


def test_sat_model_with_has():
    from gnsslab import position as po
    from gnsslab.constants import C
    eph = _gps_eph()
    rx = po.lla_to_ecef(50.0, 7.0, 100.0)
    tsv = 345610.0
    plain = po.Corrections()
    ref = po.sat_model(eph, tsv, rx, plain, {}, None)
    # code bias = −c·T_GD, no orbit and clock correction: the same model (Kepler and x·v
    # relativity agree for an orbit of the broadcast model)
    h = _store(eph, -C * eph["tgd"])
    m = po.sat_model(eph, tsv, rx, po.Corrections(has=h), {}, None, sat_number=7)
    assert h.used == 1 and abs(m.model - ref.model) < 0.02
    assert np.linalg.norm(m.sat - ref.sat) < 1e-3
    # radial 1 m: the satellite 1 m further from the Earth's centre; δC 3 m: clock + 3 m
    m2 = po.sat_model(eph, tsv, rx, po.Corrections(has=_store(eph, -C * eph["tgd"],
                                                              ntw=(1.0, 0, 0), dc=3.0)), {}, None,
                      sat_number=7)
    assert np.linalg.norm(m2.sat) - np.linalg.norm(m.sat) == pytest.approx(1.0, abs=0.01)
    assert (m2.dtsv - m.dtsv) * C == pytest.approx(3.0, abs=1e-6)


def test_has_rules():
    eph = _gps_eph()
    h = _store(eph, 1.0)
    assert h.for_sat("gps", 7, eph["iode"], 345600.0 + 30) is not None
    assert h.for_sat("gps", 7, eph["iode"] + 1, 345630.0) is None           # other ephemeris
    assert h.for_sat("gps", 7, eph["iode"], 345600.0 + 100) is None         # clock expired (60 s)
    assert h.for_sat("l2c", 7, eph["iode"], 345630.0) is None               # CNAV: not corrected
    h.clock[("gps", 7)] = (None, 345600.0, 60.0, 1)
    assert h.for_sat("gps", 7, eph["iode"], 345630.0) is None                # "do not use"
    h.clock[("gps", 7)] = (0.1, 345600.0, 60.0, 2)
    assert h.for_sat("gps", 7, eph["iode"], 345630.0) is None                # other IOD set
    h.clock[("gps", 7)] = (0.1, 345600.0, 60.0, 1)
    h.code_bias[("gps", 7)] = {}
    assert h.for_sat("gps", 7, eph["iode"], 345630.0) is None
    assert set(h.rejected) == {"other ephemeris (IOD)", "expired", "do not use",
                               "clock of another IOD set", "no code bias"}
    # week start: a message of TOH 3590 received at 5 s into the week belongs to the last week
    week, tow = has.gps_tow_from_utc("2026-12-21 19:05:00.559")
    assert week == 2450 and tow == pytest.approx(86400 + 19 * 3600 + 300 + 18.559)


def test_has_json_round_trip(tmp_path):
    msg = has.example_mt1(prns=(4, 9))
    data, k = has.encode_mt1(msg)
    j = {"stage": "has", "t0_gps_tow": 345600.0 + 1300.0,
         "messages": [{"t_s": 2.0, "hex": data.hex()}]}
    path = tmp_path / "h.json"
    path.write_text(json.dumps(j))
    h = has.HasCorrections.from_json(str(path))
    o = h.orbit[("galileo", 4)]
    assert o[0] == msg.orbit[("galileo", 4)][0] and o[4] == 345600.0 + 1200.0   # TOH in the hour
    assert h.clock[("galileo", 9)][1] == 345600.0 + 1200.0
    path.write_text(json.dumps(dict(j, t0_gps_tow=None)))
    with pytest.raises(ValueError):
        has.HasCorrections.from_json(str(path))


def test_has_uses_what_was_received_by_then():
    msg = has.example_mt1(prns=(4,))
    h = has.HasCorrections()
    t0 = 345600.0 + 1300.0
    h.add(msg, t0)                                    # TOH 1200 → reference 345600 + 1200
    later = has.example_mt1(prns=(4,))
    later.toh = 1290
    h.add(later, t0 + 90.0)
    iod = msg.orbit[("galileo", 4)][0]
    assert h._at("clock", ("galileo", 4), t0 + 10)[1] == 345600.0 + 1200.0
    assert h._at("clock", ("galileo", 4), t0 + 95)[1] == 345600.0 + 1290.0
    assert h._at("clock", ("galileo", 4), t0 - 1) is None      # nothing received yet
    assert h.for_sat("galileo", 4, iod, t0 - 1) is None


def test_has_common_part_per_system():
    from gnsslab import navigation as nav
    from gnsslab.constants import C
    e7, e9 = _gps_eph(), nav.example_ephemeris(9, 345600.0, 2448)
    e9["tgd"] = -2e-9
    h = _store(e7, 1.0, dc=0.5)
    h.orbit[("gps", 9)] = (e9["iode"], 0.0, 0.0, 0.0, 345600.0, 300.0, 1)
    h.clock[("gps", 9)] = (-0.3, 345600.0, 60.0, 1)
    h.code_bias[("gps", 9)] = {"L1 C/A": 2.0}
    h.set_datum([("gps", 7, e7, 345610.0), ("gps", 9, e9, 345610.0)])
    ch7 = -C * e7["tgd"] - 0.5 - 1.0
    ch9 = -C * e9["tgd"] + 0.3 - 2.0
    assert h.datum["gps"] == pytest.approx((ch7 + ch9) / 2)
    assert h.used == 0 and not h.rejected            # the datum does not count as use


def test_live_e6_band_and_labels():
    from gnsslab import cli, live, position as po
    fs, fc, bw, systems = cli._second_band("e6")
    assert (fs, fc, bw, systems) == (6e6, e6.F_E6, 5e6, ("e6",))
    assert cli._second_band("e6", 12e6)[2] == e6.FILTER_HZ
    i = po.sat_id("e6", 15)
    assert po.sat_label(i) == "E15 E6" and po.system_of(i) == "e6" and not po.is_if(i)

    class Fmt:
        offset = 0
    iq = live.raw_to_iq(np.array([1, -2, 3, 4, 5], np.int8), Fmt)    # odd byte left out
    assert iq.dtype == np.complex64 and list(iq) == [1 - 2j, 3 + 4j]
