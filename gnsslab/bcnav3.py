"""Stage 14: the B-CNAV3 navigation message of BeiDou B2b.

Source: BDS-SIS-ICD-B2b-1.0, sections 6 and 7.

Frames. 1000 symbols/s; a frame lasts 1 s = 1000 symbols:

    preamble 0xEB90 (16) | PRN (6) | reserved (6) | 972 symbols: 64-ary LDPC(162,81)

The first 28 symbols are not coded. The 486 message bits before coding:

    message type (6) | SOW (20) | 436 bits of the type | CRC-24Q

The LDPC code is that of B-CNAV1/2 with its own 81 × 162 parity-check matrix
(6.2.2; the encoding example of the ICD's annex is reproduced by the tests).
SOW is the BDT at the first chip of the frame's preamble (7.3) – the time
mark. Table 7-2 prints a scale factor of 3 for it; with 20 bits, a range up to
604799 s and one frame per second it can only count single seconds. Confirmed
with real signals (19 December 2026): one count per frame, same time as E5b.

Message types (figures 6-3 to 6-5): 10 the complete ephemeris, 30 week, clock,
group delay, BDGIM ionosphere, BDT–UTC, EOP and health, 40 BDT–GNSS offset
(BGTO), a midi and five reduced almanacs. The data blocks have the fields and
scale factors of B-CNAV1/2. There is no issue number: ephemeris and clock
belong together when t_oe and t_oc are equal.

Clock of the single-frequency B2b user (equation 7-4): Δt_SV,B2bI = Δt_SV −
T_GD,B2bI. The reference of af0 is B3I.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import bcnav1 as b1
from .bcnav1 import (BDT_GPS_S, BDT_WEEK_OFFSET, BGTO_FIELDS, EOP_FIELDS, IONO_FIELDS,
                     MIDI_FIELDS, MU_BDS, REDUCED_FIELDS, SISAI_OC, SISAI_OE, UTC_FIELDS,
                     WNA_TOA, _bits, _encode, _parse, _Reader)
from .bcnav2 import CLOCK, EPH1, EPH2, HS, Frame, example_bgto
from .inav import crc24q

PREAMBLE = np.array([int(c) for c in f"{0xEB90:016b}"], dtype=np.uint8)
FRAME_SYMBOLS = 1000
HEAD_SYMBOLS = 28
FRAME_S = 1.0
MSG_BITS = 486
WEEK_S = 604800.0

HEAD = (("mt", 6, False, 1), ("sow", 20, False, 1))
FLAGS = (("dif_b2b", 1, False, 1), ("sif_b2b", 1, False, 1), ("aif_b2b", 1, False, 1),
         ("sismai", 4, False, 1))


def _rev(n: int):
    return (None, (("rev", n, False, 1),))


# blocks per message type after the head: (key or None = top level, fields)
TYPES = {
    10: (_rev(4), (None, EPH1), (None, EPH2), (None, FLAGS)),
    30: ((None, (("wn", 13, False, 1),)), _rev(4), (None, CLOCK),
         (None, (("tgd_b2bi", 12, True, 2.0 ** -34),)), ("iono", IONO_FIELDS),
         ("utc", UTC_FIELDS), ("eop", EOP_FIELDS), (None, SISAI_OC), (None, SISAI_OE),
         (None, HS)),
    40: (("bgto", BGTO_FIELDS), ("midi", MIDI_FIELDS), (None, WNA_TOA))
        + (("reduced", REDUCED_FIELDS),) * 5 + (_rev(1),),
}
for _t, _blocks in TYPES.items():
    assert 26 + sum(n for _, spec in _blocks for _, n, _, _ in spec) == MSG_BITS - 24, _t

NAMES = {10: "ephemeris", 30: "clock, TGD, BDGIM, BDT–UTC, EOP", 40: "BGTO, almanacs"}


def parse_message(bits: np.ndarray) -> dict:
    """486 message bits (with CRC) → head and blocks in SI units (π → rad)."""
    r = _Reader(np.asarray(bits))
    f = _parse(r, HEAD)
    for key, spec in TYPES.get(f["mt"], ()):
        v = _parse(r, spec)
        if key is None:
            f.update(v)
        elif key == "reduced":
            f.setdefault("reduced", []).append(v)
        else:
            f[key] = v
    return f


def encode_message(values: dict) -> np.ndarray:
    """486 message bits with CRC, inverse of parse_message."""
    b = _encode(values, HEAD)
    red = list(values.get("reduced") or [])
    for key, spec in TYPES[values["mt"]]:
        if key is None:
            v = values
        elif key == "reduced":
            v = red.pop(0) if red else {}
        else:
            v = values.get(key) or {}
        b += _encode({k: v[k] for k, *_ in spec if k in v}, spec)
    b += [(crc24q(b) >> (23 - i)) & 1 for i in range(24)]
    return np.array(b, dtype=np.int8)


def _head(prn: int) -> np.ndarray:
    """The 22 known symbols at the frame start: preamble and PRN."""
    return np.concatenate([PREAMBLE, [(prn >> (5 - i)) & 1 for i in range(6)]]).astype(np.int8)


def frame_symbols(prn: int, values: dict) -> np.ndarray:
    """1000 transmitted symbol bits: head (preamble, PRN, reserved) + code word."""
    return np.concatenate([_head(prn), np.zeros(6, dtype=np.int8),
                           b1.ldpc_encode(encode_message(values))]).astype(np.int8)


def _crc_ok(bits: np.ndarray) -> bool:
    return crc24q(bits[:MSG_BITS - 24]) == _bits(bits, MSG_BITS - 24, 24)


# ---------------------------------------------------------------------------
# decoder
# ---------------------------------------------------------------------------
@dataclass
class Bcnav3Channel:
    prn: int
    symbols: int = 0
    frames: List[Frame] = field(default_factory=list)
    failed: int = 0                 # frames without a valid code word / CRC
    ephemeris: Optional[dict] = None
    iono: Optional[dict] = None     # BDGIM α1–α9 (type 30)
    bgto: Dict[int, dict] = field(default_factory=dict)
    utc: Optional[dict] = None
    week: Optional[int] = None      # BDT week
    note: str = ""
    system: str = "b2b"
    almanac: Dict[int, dict] = field(default_factory=dict)

    def counts(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for f in self.frames:
            out[f.fields["mt"]] = out.get(f.fields["mt"], 0) + 1
        return out

    def time_mark(self) -> Optional[dict]:
        """Code period ↔ transmit time as GPS second of week (a frame start)."""
        if not self.frames:
            return None
        f = self.frames[0]
        return {"period": f.period, "tow_s": (f.sow + BDT_GPS_S) % WEEK_S, "sample": f.sample}

    def as_dict(self) -> dict:
        return {"prn": self.prn, "system": "b2b", "symbols": self.symbols,
                "frames": [{"period": f.period, "type": f.fields["mt"], "sow": f.sow}
                           for f in self.frames],
                "failed": self.failed, "counts": self.counts(), "week": self.week,
                "time_mark": self.time_mark(), "ephemeris": self.ephemeris, "iono": self.iono,
                "bgto": self.bgto, "utc": self.utc, "note": self.note}


PHASE_WINDOW_MS = 21            # smoothing of the carrier phase before the decoding


def soft_symbols(track, smooth: bool = True) -> np.ndarray:
    """Soft symbols of every code period; NaN outside the PLL mode.

    The PLL works on single code periods (a symbol is no longer), so with weak
    signals its phase error is 35 to 45 degrees RMS and part of every symbol is
    lost in Q. The squared prompt value has no data; its phase, averaged over
    PHASE_WINDOW_MS around each symbol, gives a much quieter carrier phase
    (looking ahead as well, which a loop cannot), and the symbol is turned by it.
    The sign stays open by half a cycle as with the PLL. smooth=False: the
    prompt I as the PLL left it (better if the phase error changes within a
    few ms)."""
    from .tracking import MODE_PLL
    z = np.array(track.data["ip"], dtype=np.float64) + 1j * np.asarray(track.data["qp"], np.float64)
    off = np.asarray(track.data["mode"]) != MODE_PLL
    z[off] = 0.0
    if smooth and z.size >= PHASE_WINDOW_MS:
        sq = np.convolve(z * z, np.ones(PHASE_WINDOW_MS), mode="same")
        z = z * np.exp(-0.5j * np.unwrap(np.angle(sq)))
    out = z.real
    out[off] = np.nan
    return out


def frame_start(soft: np.ndarray, prn: int) -> Optional[int]:
    """Position (0–999) of the frame start. The 22 known symbols of the head
    (preamble, PRN) are correlated at every position; |correlation| is added
    up over the frames, so the sign (Costas loop) may be either one and may
    change between frames. With strong signals a single frame is enough."""
    pat = 1.0 - 2.0 * _head(prn)
    y = np.nan_to_num(soft)
    scale = float(np.mean(np.abs(y[y != 0]))) if np.any(y) else 0.0
    if y.size < pat.size or scale == 0.0:
        return None
    y = np.clip(y / scale, -2.0, 2.0)
    c = np.abs(np.correlate(y, pat, mode="valid"))
    n = -(-c.size // FRAME_SYMBOLS)
    c = np.concatenate([c, np.full(n * FRAME_SYMBOLS - c.size, np.nan)]).reshape(n, -1)
    seen = np.isfinite(c).sum(axis=0)
    score = np.nansum(c, axis=0) / np.maximum(seen, 1)
    return int(np.argmax(score))


def decode_frames(soft: np.ndarray, prn: int, skip: Collection[int] = (),
                  start: Optional[int] = None) -> Tuple[List[Tuple[int, np.ndarray]], int]:
    """[(symbol index, message bits)] of the frames whose LDPC parity and CRC are
    right, and the number of frames that failed. skip: frame starts already
    decoded (live). start: frame start (0–999) if known."""
    if start is None:
        start = frame_start(soft, prn)
    out: List[Tuple[int, np.ndarray]] = []
    failed = 0
    if start is None:
        return out, failed
    pat = 1.0 - 2.0 * _head(prn)
    for i in range(start, len(soft) - FRAME_SYMBOLS + 1, FRAME_SYMBOLS):
        s = soft[i:i + FRAME_SYMBOLS]
        if i in skip or not np.isfinite(s).all():
            continue
        sign = -1.0 if float(s[:pat.size] @ pat) < 0 else 1.0
        bits = b1._repair(sign * s[HEAD_SYMBOLS:], 162, max_flips=0)
        if bits is not None and _crc_ok(bits[:MSG_BITS]):
            out.append((i, bits[:MSG_BITS]))
        else:
            failed += 1
    return out, failed


def decode_track(track, known: Collection[int] = ()) -> Bcnav3Channel:
    """known: code periods (with k0) of frames decoded before – left out."""
    soft = soft_symbols(track)
    ch = Bcnav3Channel(prn=track.prn, symbols=int(np.isfinite(soft).sum()))
    if ch.symbols < FRAME_SYMBOLS:
        ch.note = "too few symbols (a frame takes 1 s)"
        return ch
    k0 = getattr(track, "k0", 0)
    samples = np.asarray(track.data["sample"], dtype=np.float64)
    skip = {p - k0 for p in known}
    frames, ch.failed = decode_frames(soft, track.prn, skip)
    if ch.failed or not frames:
        # second try with the phase of the PLL
        more, ch.failed = decode_frames(soft_symbols(track, smooth=False), track.prn,
                                        skip | {i for i, _ in frames},
                                        frames[0][0] % FRAME_SYMBOLS if frames else None)
        frames = sorted(frames + more, key=lambda x: x[0])
    for i, bits in frames:
        f = parse_message(bits)
        ch.frames.append(Frame(i, i + k0, float(samples[i]), f, f["sow"]))
    assemble(ch)
    return ch


def assemble(ch: Bcnav3Channel) -> None:
    """Ephemeris of type 10 with the clock of a type 30 of the same reference time."""
    eph, clocks = None, []
    for f in ch.frames:
        v = f.fields
        mt = v["mt"]
        if mt == 10:
            eph = v
        elif mt == 30:
            clocks.append(v)
            ch.week = v["wn"]
            ch.iono = dict(v["iono"], sow=f.sow)
            ch.utc = v["utc"]
        elif mt == 40:
            if v["bgto"]["gnss"]:
                ch.bgto[v["bgto"]["gnss"]] = v["bgto"]
            if v["midi"]["prn"]:
                ch.almanac[v["midi"]["prn"]] = b1.almanac_from_midi(v["midi"])
    if not ch.frames:
        ch.note = "no frame with a valid CRC" + (f" ({ch.failed} failed)" if ch.failed else "")
        return
    if eph is None:
        ch.note = "no ephemeris (type 10) received"
        return
    clk = next((c for c in reversed(clocks) if c["toc"] == eph["toe"]), None)
    if clk is None:
        ch.note = "no clock (type 30) with the reference time of the ephemeris"
        return
    e = {k: v for k, v in eph.items() if k not in ("mt", "sow", "rev")}
    e.update({k: clk[k] for k in ("toc", "af0", "af1", "af2", "tgd_b2bi", "wn")})
    e["tgd"] = e["tgd_b2bi"]
    e["week"] = e["wn"] + BDT_WEEK_OFFSET
    e["health"] = int(clk["hs"])
    e["mu"] = MU_BDS
    e["system"] = "b2b"
    e["prn"] = ch.prn
    e["sqrt_a"] = float(np.sqrt(b1.A_REF.get(e["sat_type"], b1.A_REF[3]) + e["delta_a"]))
    ch.ephemeris = e
    ch.note = "ephemeris complete"


def decode(tracks: Sequence) -> List[Bcnav3Channel]:
    return [decode_track(tr) for tr in tracks]


# ---------------------------------------------------------------------------
# orbit and clock
# ---------------------------------------------------------------------------
def clock_correction(eph: dict, t_bdt: float, with_tgd: bool = True) -> float:
    """Δt_SV [s] of the B2b_I pseudorange (equation 7-4), relativistic term incl."""
    d = b1.clock_correction(dict(eph, tgd_b1cp=0.0), t_bdt)
    return d - (eph["tgd_b2bi"] if with_tgd else 0.0)


# ---------------------------------------------------------------------------
# encoder for synthetic signals
# ---------------------------------------------------------------------------
SCHEDULE = (10, 30, 40)         # message types in turn (real satellites vary)
EXAMPLE_TGD = -2.5e-9


def message_values(mt: int, sow: float, eph: dict, week_bdt: int) -> dict:
    return dict(eph, mt=mt, sow=sow, wn=week_bdt, hs=0, iono=b1.EXAMPLE_BDGIM,
                utc=b1.EXAMPLE_UTC, bgto=example_bgto(week_bdt, sow))


def _raw_example(prn: int, toe: float, week_bdt: int) -> dict:
    return dict(b1.example_ephemeris(prn, toe, week_bdt), tgd_b2bi=EXAMPLE_TGD)


def example_ephemeris(prn: int, toe: float, week_bdt: int) -> dict:
    """The example orbit as the decoder delivers it (quantised by the fields)."""
    raw = _raw_example(prn, toe, week_bdt)
    ch = Bcnav3Channel(prn=prn)
    for j, mt in enumerate((10, 30)):
        f = parse_message(encode_message(message_values(mt, toe + j, raw, week_bdt)))
        ch.frames.append(Frame(0, 0, 0.0, f, toe + j))
    assemble(ch)
    return ch.ephemeris


def encode_symbols(prn: int, week: int, tow_gps: float, n_symbols: int):
    """±1 symbols (logic 0 → +1) from the frame in progress at GPS time tow_gps,
    and the lead [ms] from that frame's start to tow_gps."""
    from .navigation import toe_for
    sow = (tow_gps - BDT_GPS_S) % WEEK_S
    k = int(math.floor(sow + 1e-9))
    lead = int(round((sow - k) * 1000))
    eph = _raw_example(prn, toe_for(sow), week - BDT_WEEK_OFFSET)
    out: List[np.ndarray] = []
    while len(out) * FRAME_SYMBOLS < n_symbols + lead:
        mt = SCHEDULE[k % len(SCHEDULE)]
        out.append(frame_symbols(prn, message_values(mt, float(k % int(WEEK_S)), eph,
                                                     week - BDT_WEEK_OFFSET)))
        k += 1
    return (1.0 - 2.0 * np.concatenate(out)).astype(np.float32), lead
