"""Stage 18: BeiDou PPP-B2b – precise corrections from the BeiDou-3 GEO satellites.

Source: BDS-SIS-ICD-PPP-B2b-1.0 (China Satellite Navigation Office, July 2020).

Signal. PPP-B2b_I is sent by the BeiDou-3 GEO satellites on 1207.14 MHz (the
E5b band), BPSK(10) with a 10230-chip code of the B2b generator (own start
values, table 5-1; `b2b.GEO_DATA`) and 1000 symbols/s.

Frames (6.1). The frame is that of B-CNAV3 (`bcnav3`): 1 s = 1000 symbols,

    preamble 0xEB90 (16) | PRN (6) | reserved flags (6) | 972 symbols: LDPC(162,81)

with the same 64-ary LDPC code and parity-check matrix and CRC-24Q. The frame
starts at a whole second of the satellite time. The highest reserved flag set
means "PPP service of this satellite unavailable". The 486 message bits:

    message type (6) | 456 bits of the type | CRC (24)

There is no time of week in the frame: the messages carry the epoch of their
corrections as BDT second of the day (17 bits).

Message types (6.2): 1 satellite mask (255 slots: BDS 1–63, GPS 64–100,
Galileo 101–137, GLONASS 138–174), 2 orbit corrections of 6 satellites
(radial, along, cross; IODN, IOD Corr, URAI), 3 differential code biases,
4 clock corrections C0 of 23 satellites of the mask (SubType1), 5 URAI of 70
satellites (SubType2), 6 and 7 clock and orbit corrections combined (6 by
position in the mask, 7 by slot), 63 null message.

Issue numbers (6.2.1.2): IOD SSR must be equal in all data used together;
IODP ties types 4, 5 and 6 to the mask of type 1; IODN is the issue of the
broadcast ephemeris (BDS: IODC of B-CNAV1, GPS: IODC of LNAV, Galileo: IOD nav
of I/NAV); orbit and clock belong together when their IOD Corr is equal.

User algorithms (7.3–7.5, signs from the formula images of the ICD):
    X = X_broadcast − δX,  δX = [e_radial e_along e_cross]·δO,
        e_radial = r/|r|, e_cross = r×ṙ/|r×ṙ|, e_along = e_cross × e_radial
    t_satellite = t_broadcast − C0/c
    l̃_sig = l_sig − DCB_sig      (replaces the broadcast group delay)
Nominal validity (table 6-12): orbit 96 s, clock 12 s, DCB 86400 s, URAI 96 s.

Target signals (7.1): BDS B1C (B-CNAV1), GPS LNAV, Galileo I/NAV, GLONASS
L1OCd. In GNSS-Lab: GPS L1 C/A, BeiDou B1C, Galileo E1 and E5b. (GLONASS
L1OCd is not tracked; B2b/B2a carry no IODC that could be matched.)

Reception. The service area is China and its surroundings: the GEOs stand at
80° E (C60), 110.5° E (C61), 140° E (C59) and 130° E (C62). In Central Europe
only C60 rises above the horizon, by about 2°. This stage is therefore checked
with synthetic signals only (docs/stage18_pppb2b.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import bcnav1 as b1
from . import bcnav3 as b3
from .inav import crc24q

GEO_PRNS = (59, 60, 61, 62)
GEO_LON = {59: 140.0, 60: 80.0, 61: 110.5, 62: 130.0}   # nominal slots [° E]
MSG_BITS = 486
BDT_GPS_S = 14.0
DAY_S = 86400.0
WEEK_S = 604800.0

NAMES = {1: "mask", 2: "orbit", 3: "code biases", 4: "clock", 5: "URA",
         6: "clock + orbit (1)", 7: "clock + orbit (2)", 63: "null"}
VALIDITY_S = {"orbit": 96.0, "clock": 12.0, "dcb": 86400.0, "ura": 96.0}

# satellite slots of the mask (table 6-2)
SLOTS = (("bds", 1, 63), ("gps", 64, 100), ("galileo", 101, 137), ("glonass", 138, 174))

# signal and tracking mode of the code biases (table 6-5)
SIGNAL_MODES = {
    "bds": {0: "B1I", 1: "B1C(D)", 2: "B1C(P)", 4: "B2a(D)", 5: "B2a(P)", 7: "B2b-I",
            8: "B2b-Q", 12: "B3 I"},
    "gps": {0: "L1 C/A", 1: "L1 P", 4: "L1C(P)", 5: "L1C(D+P)", 7: "L2C(L)", 8: "L2C(M+L)",
            11: "L5 I", 12: "L5 Q", 13: "L5 I+Q"},
    "glonass": {0: "G1 C/A", 1: "G1 P", 2: "G2 C/A"},
    "galileo": {1: "E1 B", 2: "E1 C", 4: "E5a Q", 5: "E5a I", 7: "E5b I", 8: "E5b Q",
                11: "E6 C"},
}
# GNSS-Lab's systems: the PPP-B2b system and the code bias of the tracked signal, in
# order of preference (B1C and E5b: pilot first, as tracked; E1: E1-C pilot)
SYSTEM = {"gps": ("gps", (0,)), "beidou": ("bds", (2, 1)), "galileo": ("galileo", (2, 1)),
          "e5b": ("galileo", (8, 7))}

ORBIT_BITS = 69                 # slot 9, IODN 10, IOD Corr 3, radial 15, along 13, cross 13, URAI 6
RADIAL_LSB, ALONG_LSB, C0_LSB, DCB_LSB = 0.0016, 0.0064, 0.0016, 0.017


def slot_sat(slot: int) -> Optional[Tuple[str, int]]:
    """(system, PRN or slot number) of a mask slot 1–255, None for reserved slots."""
    for name, lo, hi in SLOTS:
        if lo <= slot <= hi:
            return name, slot - lo + 1
    return None


def sat_slot(system: str, prn: int) -> int:
    lo = {name: lo for name, lo, _ in SLOTS}[system]
    return lo + prn - 1


# ---------------------------------------------------------------------------
# bit fields
# ---------------------------------------------------------------------------
class _Reader:
    def __init__(self, bits: Sequence[int], pos: int = 6):
        self.b = np.asarray(bits, dtype=np.int64)
        self.p = pos

    def u(self, n: int) -> int:
        v = 0
        for x in self.b[self.p:self.p + n]:
            v = (v << 1) | int(x)
        self.p += n
        return v

    def s(self, n: int) -> int:
        v = self.u(n)
        return v - (1 << n) if v >> (n - 1) else v


class _Writer:
    def __init__(self, mt: int):
        self.b: List[int] = []
        self.put(mt, 6)

    def put(self, v: int, n: int) -> None:
        v = int(v) & ((1 << n) - 1)
        self.b.extend((v >> (n - 1 - i)) & 1 for i in range(n))

    def bits(self) -> np.ndarray:
        if len(self.b) > MSG_BITS - 24:
            raise ValueError(f"message of {len(self.b)} bits (at most {MSG_BITS - 24})")
        b = np.array(self.b + [0] * (MSG_BITS - 24 - len(self.b)), dtype=np.int8)
        crc = crc24q(b)
        return np.concatenate([b, [(crc >> (23 - i)) & 1 for i in range(24)]]).astype(np.int8)


def _scaled(raw: int, n: int, lsb: float) -> Optional[float]:
    """Two's complement value; the most negative one lies outside the effective
    range given by the ICD ("invalid if the value exceeds the effective range")."""
    return None if raw == -(1 << (n - 1)) else raw * lsb


def _q(value: Optional[float], n: int, lsb: float) -> int:
    if value is None:
        return -(1 << (n - 1))
    lim = (1 << (n - 1)) - 1
    return int(max(-lim, min(lim, round(value / lsb))))


def ura_mm(urai: int) -> Optional[float]:
    """User range accuracy [mm] (equation 6-2); None: unknown (URAI 0, not reliable)."""
    if urai == 0:
        return None
    if urai == 0o77:                    # "URA > 5466.5 mm"
        return math.inf
    cls, val = urai >> 3, urai & 7
    return 3.0 ** cls * (1.0 + 0.25 * val) - 1.0


def _read_orbit(r: _Reader) -> dict:
    slot, iodn, iodc = r.u(9), r.u(10), r.u(3)
    rad, alo, cro = r.s(15), r.s(13), r.s(13)
    urai = r.u(6)
    return {"slot": slot, "iodn": iodn, "iod_corr": iodc,
            "radial": _scaled(rad, 15, RADIAL_LSB), "along": _scaled(alo, 13, ALONG_LSB),
            "cross": _scaled(cro, 13, ALONG_LSB), "urai": urai}


def _write_orbit(w: _Writer, o: dict) -> None:
    w.put(o["slot"], 9)
    w.put(o["iodn"], 10)
    w.put(o["iod_corr"], 3)
    w.put(_q(o["radial"], 15, RADIAL_LSB), 15)
    w.put(_q(o["along"], 13, ALONG_LSB), 13)
    w.put(_q(o["cross"], 13, ALONG_LSB), 13)
    w.put(o.get("urai", 0), 6)


def _read_clock(r: _Reader) -> dict:
    iodc = r.u(3)
    return {"iod_corr": iodc, "c0": _scaled(r.s(15), 15, C0_LSB)}


def _write_clock(w: _Writer, c: dict) -> None:
    w.put(c["iod_corr"], 3)
    w.put(_q(c["c0"], 15, C0_LSB), 15)


def parse_message(bits: Sequence[int]) -> dict:
    """The fields of one 486-bit message (CRC already checked)."""
    r = _Reader(bits, 0)
    mt = r.u(6)
    m: dict = {"mt": mt}
    if mt in (1, 2, 3, 4, 5):
        m["epoch"] = r.u(17)
        r.u(4)
        m["iod_ssr"] = r.u(2)
    if mt == 1:
        m["iodp"] = r.u(4)
        m["slots"] = [i + 1 for i in range(255) if r.u(1)]
    elif mt == 2:
        m["orbits"] = [o for o in (_read_orbit(r) for _ in range(6)) if o["slot"]]
    elif mt == 3:
        n = r.u(5)
        m["dcb"] = []
        for _ in range(n):
            slot, k = r.u(9), r.u(4)
            m["dcb"].append({"slot": slot, "biases": {
                mode: _scaled(v, 12, DCB_LSB) for mode, v in ((r.u(4), r.s(12))
                                                               for _ in range(k))}})
    elif mt == 4:
        m["iodp"] = r.u(4)
        m["subtype"] = r.u(5)
        m["clocks"] = [_read_clock(r) for _ in range(23)]
    elif mt == 5:
        m["iodp"] = r.u(4)
        m["subtype"] = r.u(3)
        m["urai"] = [r.u(6) for _ in range(70)]
    elif mt in (6, 7):
        numc, numo = r.u(5), r.u(3)
        m["numc"], m["numo"] = numc, numo
        if numc:
            m["epoch"] = r.u(17)
            r.u(4)
            m["iod_ssr"] = r.u(2)
            if mt == 6:
                m["iodp"] = r.u(4)
                m["slot_s"] = r.u(9)
                m["clocks"] = [_read_clock(r) for _ in range(numc)]
            else:
                m["clocks"] = [dict(slot=r.u(9), **_read_clock(r)) for _ in range(numc)]
        if numo:
            m["epoch_orbit"] = r.u(17)
            r.u(4)
            m["iod_ssr_orbit"] = r.u(2)
            m["orbits"] = [_read_orbit(r) for _ in range(numo)]
    return m


def encode_message(m: dict) -> np.ndarray:
    """486 message bits (with CRC) of the fields as parse_message gives them."""
    mt = m["mt"]
    w = _Writer(mt)
    if mt in (1, 2, 3, 4, 5):
        w.put(m["epoch"], 17)
        w.put(0, 4)
        w.put(m["iod_ssr"], 2)
    if mt == 1:
        w.put(m["iodp"], 4)
        on = set(m["slots"])
        for i in range(255):
            w.put(1 if i + 1 in on else 0, 1)
    elif mt == 2:
        orbits = list(m["orbits"])[:6]
        for o in orbits:
            _write_orbit(w, o)
        for _ in range(6 - len(orbits)):
            w.put(0, ORBIT_BITS)
    elif mt == 3:
        w.put(len(m["dcb"]), 5)
        for d in m["dcb"]:
            w.put(d["slot"], 9)
            w.put(len(d["biases"]), 4)
            for mode, v in d["biases"].items():
                w.put(mode, 4)
                w.put(_q(v, 12, DCB_LSB), 12)
    elif mt == 4:
        w.put(m["iodp"], 4)
        w.put(m["subtype"], 5)
        clocks = list(m["clocks"])[:23]
        for c in clocks:
            _write_clock(w, c)
        for _ in range(23 - len(clocks)):
            _write_clock(w, {"iod_corr": 0, "c0": None})
    elif mt == 5:
        w.put(m["iodp"], 4)
        w.put(m["subtype"], 3)
        u = list(m["urai"])[:70]
        for v in u + [0] * (70 - len(u)):
            w.put(v, 6)
    elif mt in (6, 7):
        clocks, orbits = list(m.get("clocks") or []), list(m.get("orbits") or [])
        w.put(len(clocks), 5)
        w.put(len(orbits), 3)
        if clocks:
            w.put(m["epoch"], 17)
            w.put(0, 4)
            w.put(m["iod_ssr"], 2)
            if mt == 6:
                w.put(m["iodp"], 4)
                w.put(m["slot_s"], 9)
                for c in clocks:
                    _write_clock(w, c)
            else:
                for c in clocks:
                    w.put(c["slot"], 9)
                    _write_clock(w, c)
        if orbits:
            w.put(m.get("epoch_orbit", m.get("epoch", 0)), 17)
            w.put(0, 4)
            w.put(m.get("iod_ssr_orbit", m.get("iod_ssr", 0)), 2)
            for o in orbits:
                _write_orbit(w, o)
    elif mt != 63:
        raise ValueError(f"message type {mt} is not defined (1–7, 63)")
    return w.bits()


def frame_symbols(prn: int, message: dict, unavailable: bool = False) -> np.ndarray:
    """1000 transmitted symbol bits: preamble, PRN, reserved flags, code word."""
    flags = np.zeros(6, dtype=np.int8)
    flags[0] = 1 if unavailable else 0
    return np.concatenate([b3._head(prn), flags,
                           b1.ldpc_encode(encode_message(message))]).astype(np.int8)


def _crc_ok(bits: np.ndarray) -> bool:
    return b3._crc_ok(bits)


# ---------------------------------------------------------------------------
# decoder
# ---------------------------------------------------------------------------
@dataclass
class PppFrame:
    symbol: int                     # symbol index in the track
    period: int                     # code period of the first preamble chip
    sample: float
    fields: dict
    unavailable: bool               # highest reserved flag: PPP service unavailable


@dataclass
class PppChannel:
    prn: int
    symbols: int = 0
    frames: List[PppFrame] = field(default_factory=list)
    failed: int = 0
    note: str = ""

    def counts(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for f in self.frames:
            out[f.fields["mt"]] = out.get(f.fields["mt"], 0) + 1
        return out


def decode_track(track) -> PppChannel:
    """Frames of a tracked GEO satellite: as B-CNAV3 (frame start from the known
    head, LDPC, CRC), the message bits parsed as PPP-B2b."""
    soft = b3.soft_symbols(track)
    ch = PppChannel(prn=track.prn, symbols=int(np.isfinite(soft).sum()))
    if ch.symbols < b3.FRAME_SYMBOLS:
        ch.note = "too few symbols (a frame takes 1 s)"
        return ch
    k0 = getattr(track, "k0", 0)
    samples = np.asarray(track.data["sample"], dtype=np.float64)
    frames, ch.failed = b3.decode_frames(soft, track.prn)
    if ch.failed or not frames:
        more, ch.failed = b3.decode_frames(b3.soft_symbols(track, smooth=False), track.prn,
                                           {i for i, _ in frames},
                                           frames[0][0] % b3.FRAME_SYMBOLS if frames else None)
        frames = sorted(frames + more, key=lambda x: x[0])
    pat = 1.0 - 2.0 * b3._head(track.prn)
    for i, bits in frames:
        s = np.nan_to_num(soft[i:i + b3.FRAME_SYMBOLS])
        sign = -1.0 if float(s[:pat.size] @ pat) < 0 else 1.0
        flag = sign * s[pat.size] < 0                      # logic 1 → −1
        ch.frames.append(PppFrame(i, i + k0, float(samples[i]), parse_message(bits), bool(flag)))
    if not ch.frames:
        ch.note = "no frame with a valid CRC" + (f" ({ch.failed} failed)" if ch.failed else "")
    return ch


# ---------------------------------------------------------------------------
# corrections
# ---------------------------------------------------------------------------
def epoch_to_gps(epoch_sod: int, t_receive_gps: float) -> float:
    """GPS second of week (continuing past the week, as t_receive) of a BDT
    second of day, the day taken from the time of reception."""
    bdt = t_receive_gps - BDT_GPS_S
    day0 = math.floor(bdt / DAY_S) * DAY_S
    t = day0 + epoch_sod
    if t - bdt > DAY_S / 2:
        t -= DAY_S
    elif bdt - t > DAY_S / 2:
        t += DAY_S
    return t + BDT_GPS_S


def rac_to_ecef(x: np.ndarray, v: np.ndarray, rac: Sequence[float]) -> np.ndarray:
    """δX of the ICD (7-6 to 7-9): radial r/|r|, cross r×ṙ, along cross × radial."""
    er = x / np.linalg.norm(x)
    w = np.cross(x, v)
    ec = w / np.linalg.norm(w)
    ea = np.cross(ec, er)
    return er * rac[0] + ea * rac[1] + ec * rac[2]


@dataclass
class PppCorrections:
    """The corrections received, per (system, PRN) with their reference time (GPS
    seconds of week) and issue numbers, plus a history by time of reception (a
    measurement at time t uses what had been received by t, as in has.HasCorrections).

    orbit: (iodn, iod_corr, radial, along, cross, urai, t_ref, iod_ssr)
    clock: (c0 or None, iod_corr, t_ref, iod_ssr)
    dcb:   ({mode: value}, t_ref, iod_ssr)"""
    masks: Dict[int, Tuple[list, int]] = field(default_factory=dict)  # iodp -> (slots, iod_ssr)
    orbit: Dict[tuple, tuple] = field(default_factory=dict)
    clock: Dict[tuple, tuple] = field(default_factory=dict)
    dcb: Dict[tuple, tuple] = field(default_factory=dict)
    ura: Dict[tuple, tuple] = field(default_factory=dict)            # (urai, t_ref)
    history: Dict[tuple, list] = field(default_factory=dict)
    datum: Dict[str, float] = field(default_factory=dict)
    messages: int = 0
    skipped: Dict[str, int] = field(default_factory=dict)            # messages not usable
    used: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)
    unavailable: int = 0

    _counting = True

    def _keep(self, kind: str, key: tuple, t_rx: float, value) -> None:
        getattr(self, kind)[key] = value
        self.history.setdefault((kind, key), []).append((t_rx, value))

    def _at(self, kind: str, key: tuple, t: float):
        hist = self.history.get((kind, key))
        if not hist:
            return getattr(self, kind).get(key)
        best = None
        for t_rx, value in hist:
            if (t - t_rx + WEEK_S / 2) % WEEK_S - WEEK_S / 2 >= 0.0:
                best = value
        return best

    def _skip(self, why: str) -> None:
        self.skipped[why] = self.skipped.get(why, 0) + 1

    def _reject(self, why: str) -> None:
        if self._counting:
            self.rejected[why] = self.rejected.get(why, 0) + 1

    def _mask_sats(self, iodp: int, iod_ssr: int) -> Optional[list]:
        m = self.masks.get(iodp)
        if m is None:
            self._skip("no mask of this IODP")
            return None
        if m[1] != iod_ssr:
            self._skip("mask of another IOD SSR")
            return None
        return m[0]

    def _orbits(self, orbits: list, t: float, t_rx: float, iod_ssr: int) -> None:
        for o in orbits:
            sat = slot_sat(o["slot"])
            if sat is None:
                continue
            self._keep("orbit", sat, t_rx, (o["iodn"], o["iod_corr"], o["radial"], o["along"],
                                            o["cross"], o["urai"], t, iod_ssr))
            self._keep("ura", sat, t_rx, (o["urai"], t))

    def _clocks(self, sats: Sequence[Optional[tuple]], clocks: list, t: float, t_rx: float,
                iod_ssr: int) -> None:
        for sat, c in zip(sats, clocks):
            if sat is not None:
                self._keep("clock", sat, t_rx, (c["c0"], c["iod_corr"], t, iod_ssr))

    def add(self, m: dict, t_receive: float, unavailable: bool = False) -> None:
        """Takes one message received at t_receive (GPS seconds of week)."""
        self.messages += 1
        if unavailable:
            self.unavailable += 1
            self._skip("PPP service unavailable (reserved flag)")
            return
        mt = m["mt"]
        if mt == 1:
            self.masks[m["iodp"]] = ([slot_sat(s) for s in m["slots"]], m["iod_ssr"])
        elif mt == 2:
            self._orbits(m["orbits"], epoch_to_gps(m["epoch"], t_receive), t_receive,
                         m["iod_ssr"])
        elif mt == 3:
            t = epoch_to_gps(m["epoch"], t_receive)
            for d in m["dcb"]:
                sat = slot_sat(d["slot"])
                if sat is not None:
                    self._keep("dcb", sat, t_receive, (dict(d["biases"]), t, m["iod_ssr"]))
        elif mt == 4:
            sats = self._mask_sats(m["iodp"], m["iod_ssr"])
            if sats is not None:
                first = 23 * m["subtype"]
                self._clocks(sats[first:first + 23], m["clocks"],
                             epoch_to_gps(m["epoch"], t_receive), t_receive, m["iod_ssr"])
        elif mt == 5:
            sats = self._mask_sats(m["iodp"], m["iod_ssr"])
            if sats is not None:
                first = 70 * m["subtype"]
                t = epoch_to_gps(m["epoch"], t_receive)
                for sat, u in zip(sats[first:first + 70], m["urai"]):
                    if sat is not None:
                        self._keep("ura", sat, t_receive, (u, t))
        elif mt in (6, 7):
            if m.get("clocks"):
                t = epoch_to_gps(m["epoch"], t_receive)
                if mt == 6:
                    sats = self._mask_sats(m["iodp"], m["iod_ssr"])
                    if sats is not None:
                        first = m["slot_s"] - 1
                        self._clocks(sats[first:first + len(m["clocks"])], m["clocks"], t,
                                     t_receive, m["iod_ssr"])
                else:
                    self._clocks([slot_sat(c["slot"]) for c in m["clocks"]], m["clocks"], t,
                                 t_receive, m["iod_ssr"])
            if m.get("orbits"):
                self._orbits(m["orbits"], epoch_to_gps(m["epoch_orbit"], t_receive),
                             t_receive, m["iod_ssr_orbit"])

    @staticmethod
    def _iodn(system: str, eph: dict) -> Optional[int]:
        """Issue of the broadcast ephemeris that IODN refers to (6.2.3.2)."""
        if system in ("gps", "beidou"):
            v = eph.get("iodc")
        else:
            v = eph.get("iodnav")
        return None if v is None else int(v) % 1024

    def for_sat(self, system: str, prn: int, eph: dict, t: float,
                count: bool = True) -> Optional[dict]:
        """Corrections of one satellite at GPS time t (seconds of week), or None:
        orbit and clock with the same IOD Corr and IOD SSR, IODN equal to the
        ephemeris in use, both within the nominal validity (a small allowance for
        the travel time), C0 valid and the URA known. The code bias of the tracked
        signal if there is one (else the broadcast group delay stays)."""
        self._counting = count
        if system not in SYSTEM:
            return None
        gnss, modes = SYSTEM[system]
        key = (gnss, prn)
        o, c = self._at("orbit", key, t), self._at("clock", key, t)
        if o is None or c is None:
            self._reject("no orbit or clock")
            return None
        if o[0] != self._iodn(system, eph):
            self._reject("other ephemeris (IODN)")
            return None
        if o[1] != c[1] or o[7] != c[3]:
            self._reject("clock of another IOD Corr or IOD SSR")
            return None
        for t_ref, valid in ((o[6], VALIDITY_S["orbit"]), (c[2], VALIDITY_S["clock"])):
            age = (t - t_ref + WEEK_S / 2) % WEEK_S - WEEK_S / 2
            if not -5.0 <= age <= valid + 5.0:
                self._reject("expired")
                return None
        if c[0] is None or None in (o[2], o[3], o[4]):
            self._reject("value outside the range (invalid)")
            return None
        u = self._at("ura", key, t)
        if (u[0] if u is not None else o[5]) == 0:
            self._reject("URA unknown (not reliable)")
            return None
        dcb = None
        d = self._at("dcb", key, t)
        if d is not None and d[2] == c[3]:
            dcb = next((d[0][k] for k in modes if d[0].get(k) is not None), None)
        self.used += count
        return {"rac": (o[2], o[3], o[4]), "c0_m": c[0], "dcb_m": dcb,
                "ura_mm": ura_mm(u[0] if u is not None else o[5])}

    def set_datum(self, sats) -> None:
        """Common part of the PPP-B2b change of the modelled pseudoranges per system
        and epoch (as has.HasCorrections.set_datum): C0 and – where a code bias
        replaces the broadcast group delay – their difference. sats: (system,
        number, ephemeris, time)."""
        from . import navigation as nav
        from .constants import C
        parts: Dict[str, list] = {}
        for system, num, eph, t in sats:
            p = self.for_sat(system, num, eph, t, count=False)
            if p is None:
                continue
            d = p["c0_m"]
            if p["dcb_m"] is not None:
                d += p["dcb_m"] - C * (nav.clock_correction(eph, t, with_tgd=False)
                                       - nav.clock_correction(eph, t))
            parts.setdefault(system, []).append(d)
        self.datum = {k: float(np.mean(v)) for k, v in parts.items()}

    def summary(self) -> str:
        sats = sorted(set(self.orbit) & set(self.clock))
        by: Dict[str, int] = {}
        for g, _ in sats:
            by[g] = by.get(g, 0) + 1
        return (f"{self.messages} messages, orbit and clock for "
                + (", ".join(f"{n} {g.upper() if g != 'galileo' else 'Galileo'}"
                             for g, n in sorted(by.items())) or "no satellite"))

    @classmethod
    def from_json(cls, path: str) -> "PppCorrections":
        """From the result of 'gnsslab pppb2b --json' (needs the start time of the
        recording, NAME.rec.json): every message again, in order."""
        import json
        with open(path, encoding="utf-8") as fh:
            j = json.load(fh)
        if j.get("t0_gps_tow") is None:
            raise ValueError(f"{path}: no start time of the recording (NAME.rec.json)")
        out = cls()
        for m in j.get("messages", []):
            bits = np.array([int(c) for c in m["bits"]], dtype=np.int8)
            if bits.size != MSG_BITS or not _crc_ok(bits):
                continue
            out.add(parse_message(bits), j["t0_gps_tow"] + m["t_s"], m.get("unavailable", False))
        return out


def message_bits_text(m: dict) -> str:
    return "".join(str(int(b)) for b in encode_message(m))


# ---------------------------------------------------------------------------
# example data for synthetic signals and tests
# ---------------------------------------------------------------------------
def example_corrections(sats: Sequence[Tuple[str, int, int]], seed: int = 0) -> dict:
    """Corrections of satellites (system, PRN, IODN) as the encoder takes them:
    {slot: {orbit, clock, dcb}}, random within a few dm (radial) and 1 m (clock)."""
    r = np.random.default_rng(seed)
    out = {}
    for system, prn, iodn in sats:
        slot = sat_slot(system, prn)
        out[slot] = {"orbit": {"slot": slot, "iodn": iodn, "iod_corr": 1,
                               "radial": float(r.uniform(-0.3, 0.3)),
                               "along": float(r.uniform(-1.0, 1.0)),
                               "cross": float(r.uniform(-0.8, 0.8)), "urai": 0o12},
                     "clock": {"iod_corr": 1, "c0": float(r.uniform(-1.0, 1.0))},
                     "dcb": {0 if system == "gps" else 2: float(r.uniform(-2.0, 2.0))}}
    return out


def schedule(corr: dict, epoch_sod: int, iodp: int = 3, iod_ssr: int = 1) -> List[dict]:
    """The messages of one cycle (one message per second): mask, code biases,
    orbits (type 2, 6 satellites each), clocks (type 4 for the first 23 of the
    mask, type 6 for the rest), URA (type 5), a type 7 and a null message."""
    slots = sorted(corr)
    msgs: List[dict] = [{"mt": 1, "epoch": epoch_sod, "iod_ssr": iod_ssr, "iodp": iodp,
                         "slots": slots}]
    dcb = [{"slot": s, "biases": corr[s]["dcb"]} for s in slots]
    for i in range(0, len(dcb), 14):
        msgs.append({"mt": 3, "epoch": epoch_sod, "iod_ssr": iod_ssr, "dcb": dcb[i:i + 14]})
    orbits = [corr[s]["orbit"] for s in slots]
    for i in range(0, len(orbits), 6):
        msgs.append({"mt": 2, "epoch": epoch_sod, "iod_ssr": iod_ssr, "orbits": orbits[i:i + 6]})
    clocks = [corr[s]["clock"] for s in slots]
    msgs.append({"mt": 4, "epoch": epoch_sod, "iod_ssr": iod_ssr, "iodp": iodp, "subtype": 0,
                 "clocks": clocks[:23]})
    if len(clocks) > 23:
        msgs.append({"mt": 6, "epoch": epoch_sod, "iod_ssr": iod_ssr, "iodp": iodp,
                     "slot_s": 24, "clocks": clocks[23:45], "orbits": []})
    msgs.append({"mt": 5, "epoch": epoch_sod, "iod_ssr": iod_ssr, "iodp": iodp, "subtype": 0,
                 "urai": [corr[s]["orbit"]["urai"] for s in slots]})
    msgs.append({"mt": 7, "epoch": epoch_sod, "iod_ssr": iod_ssr,
                 "clocks": [dict(slot=slots[0], **corr[slots[0]]["clock"])],
                 "epoch_orbit": epoch_sod, "iod_ssr_orbit": iod_ssr,
                 "orbits": [corr[slots[0]]["orbit"]]})
    msgs.append({"mt": 63})
    return msgs


def encode_symbols(prn: int, tow_gps: float, n_symbols: int, corr: dict,
                   unavailable: bool = False) -> Tuple[np.ndarray, int]:
    """±1 symbols (logic 0 → +1) from the frame in progress at GPS time tow_gps,
    and the lead [ms] from that frame's start to tow_gps. The corrections get a
    new epoch every cycle (the clock every 6 s would be the real rate)."""
    bdt = tow_gps - BDT_GPS_S
    k = int(math.floor(bdt + 1e-9))
    lead = int(round((bdt - k) * 1000))
    out: List[np.ndarray] = []
    cycle: List[dict] = []
    while len(out) * b3.FRAME_SYMBOLS < n_symbols + lead:
        if not cycle:
            cycle = schedule(corr, int(k % DAY_S))
        out.append(frame_symbols(prn, cycle.pop(0), unavailable))
        k += 1
    return (1.0 - 2.0 * np.concatenate(out)).astype(np.float32), lead
