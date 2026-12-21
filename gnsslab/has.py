"""Stage 17: Galileo C/NAV on E6-B and the pages of the High Accuracy Service.

Source: Galileo HAS SIS ICD, issue 1.0 (European Union, 2022), sections 2, 3
and 6 (https://www.gsc-europa.eu/). GNSS-Lab is not developed, used, approved
or endorsed by the European Union.

C/NAV page (one per second, starting at an integer second of GST): 16 sync
symbols "1011011101110000", then 984 symbols – 492 bits (14 reserved, 448
HAS page, 24 CRC, 6 tail) convolutionally encoded as I/NAV and F/NAV
(rate ½, K = 7, G2 inverted) and interleaved in 123 columns × 8 rows. The
CRC-24Q covers the 462 bits of the reserved field and the HAS page.

HAS page = 24-bit header (HASS 2, reserved 2, MT 2, MID 5, MS 5, PID 8) and
424 bits (53 octets) of an encoded page. A HAS message of MS + 1 = k pages is
encoded column-wise with a systematic Reed-Solomon code RS(255, 32) over
GF(256) (p(α) = α⁸ + α⁴ + α³ + α² + 1); any k different encoded pages give the
message back (erasure decoding, a k × k system). Dummy pages carry the header
AF3BC3 and are discarded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .inav import conv_encode, crc24q, viterbi

SYNC = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
ROWS, COLS = 8, 123
PAGE_SYMBOLS = 1000                   # 1 s at 1000 sps
PAGE_BITS = 492                       # reserved 14 + HAS page 448 + CRC 24 + tail 6
RESERVED_BITS = 14
HAS_PAGE_BITS = 448
DUMMY_HEADER = 0xAF3BC3
OCTETS = 53                           # per HAS encoded page
N_RS, K_RS = 255, 32
HASS = {0: "test", 1: "operational", 2: "reserved", 3: "do not use"}


# ---------------------------------------------------------------------------
# C/NAV page: encoding (synthetic signals) and decoding
# ---------------------------------------------------------------------------
def _to_bits(value: int, n: int) -> List[int]:
    return [(value >> (n - 1 - i)) & 1 for i in range(n)]


def interleave(symbols: np.ndarray) -> np.ndarray:
    """Transmit order: written column by column into 8 × 123, read row by row."""
    return symbols.reshape(COLS, ROWS).T.reshape(-1)


def deinterleave(symbols: np.ndarray) -> np.ndarray:
    return symbols.reshape(ROWS, COLS).T.reshape(-1)


def page_bits(has_page: Sequence[int], reserved: int = 0) -> np.ndarray:
    """The 492 bits of a C/NAV page from the 448 bits of a HAS page."""
    data = _to_bits(reserved, RESERVED_BITS) + [int(b) & 1 for b in has_page]
    if len(data) != RESERVED_BITS + HAS_PAGE_BITS:
        raise ValueError("a HAS page has 448 bits")
    return np.array(data + _to_bits(crc24q(data), 24) + [0] * 6, dtype=np.uint8)


def page_symbols(has_page: Sequence[int], reserved: int = 0) -> np.ndarray:
    """The 1000 symbols (as ±1, logic 0 → +1) of one C/NAV page."""
    sym = np.concatenate([SYNC, interleave(conv_encode(page_bits(has_page, reserved)))])
    return (1 - 2 * sym.astype(np.float32))


def read_page(soft984: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """Bits of the HAS page (448) from the 984 soft symbols after the sync
    (positive = bit 0), None if the CRC fails; and the Viterbi quality."""
    bits, quality = viterbi(deinterleave(np.asarray(soft984, dtype=np.float64)), PAGE_BITS)
    data = bits[:RESERVED_BITS + HAS_PAGE_BITS]
    crc = int("".join(str(int(b)) for b in bits[462:486]), 2)
    if crc24q(data) != crc:
        return None, quality
    return bits[RESERVED_BITS:RESERVED_BITS + HAS_PAGE_BITS].copy(), quality


def page_from_hex(text: str) -> Tuple[Optional[np.ndarray], bool]:
    """HAS page bits from a C/NAV page in hex (the 492 bits, padded), and
    whether its CRC holds – the form of the ICD's examples."""
    h = "".join(text.split())
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:PAGE_BITS]
    data = bits[:462]
    ok = crc24q(data) == int("".join(str(int(b)) for b in bits[462:486]), 2)
    return bits[RESERVED_BITS:462].copy(), ok


# ---------------------------------------------------------------------------
# HAS page header
# ---------------------------------------------------------------------------
@dataclass
class HasPage:
    hass: int
    mt: int
    mid: int
    ms: int                          # message size: number of pages k (MS field + 1)
    pid: int                         # page index 1–255
    octets: bytes                    # 53 octets of the encoded page
    prn: int = 0
    t: float = 0.0                   # time of the page start in the recording [s]

    @property
    def status(self) -> str:
        return HASS.get(self.hass, "?")


def _uint(bits: Sequence[int], first: int, n: int) -> int:
    v = 0
    for b in bits[first:first + n]:
        v = (v << 1) | int(b)
    return v


def parse_page(bits448: Sequence[int], prn: int = 0, t: float = 0.0) -> Optional[HasPage]:
    """Header and encoded page of a HAS page; None for a dummy page."""
    if _uint(bits448, 0, 24) == DUMMY_HEADER:
        return None
    octets = np.packbits(np.asarray(bits448[24:448], dtype=np.uint8)).tobytes()
    return HasPage(hass=_uint(bits448, 0, 2), mt=_uint(bits448, 4, 2),
                   mid=_uint(bits448, 6, 5), ms=_uint(bits448, 11, 5) + 1,
                   pid=_uint(bits448, 16, 8), octets=octets, prn=prn, t=t)


def header_bits(hass: int, mt: int, mid: int, k: int, pid: int) -> List[int]:
    return (_to_bits(hass, 2) + [0, 0] + _to_bits(mt, 2) + _to_bits(mid, 5)
            + _to_bits(k - 1, 5) + _to_bits(pid, 8))


# ---------------------------------------------------------------------------
# GF(256) and the Reed-Solomon code RS(255, 32)
# ---------------------------------------------------------------------------
_EXP = np.zeros(512, dtype=np.int64)
_LOG = np.zeros(256, dtype=np.int64)
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D                     # α⁸ + α⁴ + α³ + α² + 1
_EXP[255:510] = _EXP[:255]


def gf_mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else int(_EXP[_LOG[a] + _LOG[b]])


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(256)")
    return int(_EXP[255 - _LOG[a]])


def generator_poly() -> List[int]:
    """Coefficients g_0 … g_223 of g(x) = Π_{i=1..223} (x − αⁱ)."""
    g = [1]
    for i in range(1, N_RS - K_RS + 1):
        root = int(_EXP[i])
        out = [0] * (len(g) + 1)
        for j, c in enumerate(g):               # (x + root) · g, lowest degree first
            out[j] ^= gf_mul(c, root)
            out[j + 1] ^= c
        g = out
    return g


_GEN: Optional[np.ndarray] = None


def generator_matrix() -> np.ndarray:
    """Systematic generator matrix G [255, 32] (eq. 14/15): row r is encoded
    page r + 1; column j the j-th page of the message. Computed from g(x)."""
    global _GEN
    if _GEN is not None:
        return _GEN
    g = generator_poly()
    n_par = N_RS - K_RS
    G = np.zeros((N_RS, K_RS), dtype=np.int64)
    for j in range(K_RS):
        # page j + 1 is information symbol c_{31−j}, the coefficient of x^{254−j}
        rem = [0] * n_par                       # remainder of x^{254−j} / g(x)
        msg = [0] * K_RS
        msg[K_RS - 1 - j] = 1                   # c_0 … c_31
        for c in reversed(msg):                 # long division, highest degree first
            fb = c ^ rem[-1]
            rem = [0] + rem[:-1]
            if fb:
                for t in range(n_par):
                    rem[t] ^= gf_mul(fb, g[t])
        G[j, j] = 1
        for r in range(K_RS, N_RS):             # Γ_{254−r} = γ_{254−r}
            G[r, j] = rem[N_RS - 1 - r]
    G.setflags(write=False)
    _GEN = G
    return G


def rs_encode(message: bytes, k: int) -> List[bytes]:
    """The 255 encoded pages (53 octets each) of a message of k pages."""
    if len(message) != k * OCTETS or not 1 <= k <= K_RS:
        raise ValueError(f"message of {k} pages must have {k * OCTETS} octets")
    G = generator_matrix()
    m = np.frombuffer(message, dtype=np.uint8).reshape(k, OCTETS).astype(np.int64)
    out = []
    for r in range(N_RS):
        row = np.zeros(OCTETS, dtype=np.int64)
        for j in range(k):
            c = int(G[r, j])
            if c:
                row ^= np.array([gf_mul(c, int(v)) for v in m[j]], dtype=np.int64)
        out.append(row.astype(np.uint8).tobytes())
    return out


def rs_decode(pages: Dict[int, bytes], k: int) -> Optional[bytes]:
    """The message (k pages of 53 octets) from at least k encoded pages
    {PID: octets}; None if too few. Gauss–Jordan over GF(256)."""
    pids = sorted(pages)[:k]
    if len(pids) < k:
        return None
    G = generator_matrix()
    A = [[int(G[p - 1, j]) for j in range(k)] + list(pages[p]) for p in pids]
    for col in range(k):
        piv = next((r for r in range(col, k) if A[r][col]), None)
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        inv = gf_inv(A[col][col])
        A[col] = [gf_mul(inv, v) for v in A[col]]
        for r in range(k):
            f = A[r][col]
            if r != col and f:
                A[r] = [a ^ gf_mul(f, b) for a, b in zip(A[r], A[col])]
    return bytes(v for r in range(k) for v in A[r][k:])


# ---------------------------------------------------------------------------
# Collecting the pages of all satellites into messages
# ---------------------------------------------------------------------------
@dataclass
class HasMessage:
    mid: int
    mt: int
    k: int
    hass: int
    data: bytes
    t: float                          # time of the last page needed [s]
    prns: Tuple[int, ...] = ()        # satellites whose pages were used


@dataclass
class HasCollector:
    """Pages of every satellite, grouped by message ID until k are there.
    Pages of a message ID that changes its size or type start a new message.
    The satellites keep sending pages of a message after it is complete: a
    message equal to the last one of its ID is counted as a repeat, not again."""
    pages: Dict[int, Dict[int, HasPage]] = field(default_factory=dict)
    messages: List[HasMessage] = field(default_factory=list)
    dummies: int = 0
    received: int = 0
    repeats: int = 0
    last: Dict[int, bytes] = field(default_factory=dict)

    def add(self, page: Optional[HasPage]) -> Optional[HasMessage]:
        if page is None:
            self.dummies += 1
            return None
        self.received += 1
        if not 1 <= page.pid <= N_RS:
            return None
        got = self.pages.setdefault(page.mid, {})
        if got and any(p.ms != page.ms or p.mt != page.mt for p in got.values()):
            got.clear()
        got[page.pid] = page
        if len(got) < page.ms:
            return None
        data = rs_decode({p: q.octets for p, q in got.items()}, page.ms)
        if data is None:
            return None
        used = sorted(got.values(), key=lambda q: q.t)
        got.clear()
        if self.last.get(page.mid) == data:
            self.repeats += 1
            return None
        self.last[page.mid] = data
        msg = HasMessage(mid=page.mid, mt=page.mt, k=page.ms, hass=page.hass, data=data,
                         t=max(q.t for q in used), prns=tuple(sorted({q.prn for q in used})))
        self.messages.append(msg)
        return msg


# ---------------------------------------------------------------------------
# Pages from a tracked channel
# ---------------------------------------------------------------------------
@dataclass
class CnavChannel:
    prn: int
    pages: List[Tuple[float, Optional[HasPage]]] = field(default_factory=list)  # (t, page)
    crc_ok: int = 0
    crc_bad: int = 0
    page_start_sample: Optional[float] = None   # a sample at a page start (integer GST second)
    inverted: bool = False


def soft_symbols(track) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prompt I of every code period in PLL mode, normalised; the index of the
    code period and its sample."""
    from .tracking import MODE_PLL
    d = track.data
    ip = np.asarray(d["ip"], dtype=np.float64)
    ok = (np.asarray(d["mode"]) == MODE_PLL) & np.isfinite(ip)
    k = np.nonzero(ok)[0]
    if k.size == 0:
        return np.zeros(0), k, np.zeros(0)
    amp = float(np.median(np.abs(ip[k]))) or 1.0
    return ip[k] / amp, k, np.asarray(d["sample"])[k]


def sync_candidates(soft: np.ndarray, k: np.ndarray, n: int = 4) -> List[Tuple[int, bool]]:
    """The n most likely positions (mod 1000 code periods) and polarities of the
    page sync, best first. With a few seconds the random data correlate almost
    as well as the 16-symbol sync: decode_track decides by the CRC."""
    if k.size < PAGE_SYMBOLS + SYNC.size:
        return []
    full = np.zeros(int(k[-1]) + 1)
    full[k] = soft
    pattern = 1.0 - 2.0 * SYNC.astype(np.float64)
    corr = np.correlate(full, pattern, mode="valid")          # corr[i] = Σ full[i+j]·p[j]
    m = (corr.size + PAGE_SYMBOLS - 1) // PAGE_SYMBOLS * PAGE_SYMBOLS
    score = np.concatenate([corr, np.zeros(m - corr.size)]).reshape(-1, PAGE_SYMBOLS).sum(axis=0)
    order = np.argsort(-np.abs(score))[:n]
    return [(int(i), bool(score[i] < 0)) for i in order]


def find_sync(soft: np.ndarray, k: np.ndarray) -> Optional[Tuple[int, bool]]:
    """Position and polarity of the page sync if it stands out clearly."""
    c = sync_candidates(soft, k, PAGE_SYMBOLS)
    if not c:
        return None
    full = np.zeros(int(k[-1]) + 1)
    full[k] = soft
    pattern = 1.0 - 2.0 * SYNC.astype(np.float64)
    corr = np.correlate(full, pattern, mode="valid")
    m = (corr.size + PAGE_SYMBOLS - 1) // PAGE_SYMBOLS * PAGE_SYMBOLS
    score = np.abs(np.concatenate([corr, np.zeros(m - corr.size)])
                   .reshape(-1, PAGE_SYMBOLS).sum(axis=0))
    best = c[0][0]
    if score[best] < 1.5 * np.delete(score, best).max() + 1e-12:
        return None
    return c[0]


def decode_track(track) -> CnavChannel:
    """C/NAV pages of one E6 channel: sync, Viterbi, CRC, HAS page header."""
    ch = CnavChannel(prn=track.prn)
    soft, k, samples = soft_symbols(track)
    if k.size == 0:
        return ch
    full0 = np.full(int(k[-1]) + 1, np.nan)
    full0[k] = soft
    smp = np.full(full0.size, np.nan)
    smp[k] = samples
    found = None
    for off, inv in sync_candidates(soft, k):          # the first one whose page passes the CRC
        f = -full0 if inv else full0
        for start in range(off, f.size - PAGE_SYMBOLS + 1, PAGE_SYMBOLS):
            seg = f[start:start + PAGE_SYMBOLS]
            if not np.isnan(seg).any():
                if read_page(seg[SYNC.size:])[0] is not None:
                    found = (off, inv)
                break
        if found:
            break
    if found is None:
        return ch
    off, inv = found
    ch.inverted = inv
    full = -full0 if inv else full0
    for start in range(off, full.size - PAGE_SYMBOLS + 1, PAGE_SYMBOLS):
        seg = full[start:start + PAGE_SYMBOLS]
        if np.isnan(seg).any():
            continue
        if ch.page_start_sample is None:
            ch.page_start_sample = float(smp[start])
        bits, _ = read_page(seg[SYNC.size:])
        t = float(smp[start]) / track.fs
        if bits is None:
            ch.crc_bad += 1
            continue
        ch.crc_ok += 1
        ch.pages.append((t, parse_page(bits, track.prn, t)))
    return ch


def decode(tracks: Sequence) -> Tuple[List[CnavChannel], HasCollector]:
    """Pages of all E6 channels and the HAS messages they complete (in time order)."""
    chans = [decode_track(tr) for tr in tracks if getattr(tr, "system", "") == "e6"]
    col = HasCollector()
    for t, page in sorted(((t, p) for ch in chans for t, p in ch.pages),
                          key=lambda x: x[0]):
        col.add(page)
    return chans, col


# ---------------------------------------------------------------------------
# Synthetic symbols (signal generator)
# ---------------------------------------------------------------------------
def example_message(k: int = 3, mid: int = 5, seed: int = 0) -> bytes:
    """Random content of a message of k pages (synthetic signals only)."""
    r = np.random.default_rng(seed)
    return r.integers(0, 256, k * OCTETS, dtype=np.uint8).tobytes()


def encode_symbols(prn: int, tow_s: float, n_symbols: int, message: Optional[bytes] = None,
                   k: int = 1, mid: int = 5, hass: int = 1, dummy_every: int = 0
                   ) -> Tuple[np.ndarray, int]:
    """C/NAV symbols for a synthetic E6-B signal from GST second tow_s on.
    Every satellite sends other encoded pages of the same message (PID from the
    PRN and the second), so that pages of several satellites complete it.
    Without a message: example_mt1() (masks, orbit, clock, code biases).
    Returns (symbols ±1, lead) – lead: ms since the page start at sample 0."""
    if message is None:
        message, k = encode_mt1(example_mt1())
    enc = rs_encode(message, k)
    sec0 = int(np.floor(tow_s))
    lead = int(round((tow_s - sec0) * 1000))
    n_pages = int(np.ceil((n_symbols + lead) / PAGE_SYMBOLS)) + 1
    out = []
    for i in range(n_pages):
        sec = sec0 + i
        if dummy_every and sec % dummy_every == 0:
            hp = _to_bits(DUMMY_HEADER, 24) + [0] * 424
        else:
            pid = 1 + (prn * 7 + sec) % N_RS
            body = np.unpackbits(np.frombuffer(enc[pid - 1], dtype=np.uint8)).tolist()
            hp = header_bits(hass, 1, mid, k, pid) + body
        out.append(page_symbols(hp))
    sym = np.concatenate(out)
    return sym[:lead + n_symbols], lead


# ---------------------------------------------------------------------------
# Message type 1: mask, orbit, clock and bias corrections (ICD section 5)
# ---------------------------------------------------------------------------
VALIDITY_S = (5, 10, 15, 20, 30, 60, 90, 120, 180, 240, 300, 600, 900, 1800, 3600, None)
GNSS = {0: "gps", 2: "galileo"}
SIGNALS = {
    "galileo": ("E1-B", "E1-C", "E1-B+C", "E5a-I", "E5a-Q", "E5a-I+Q", "E5b-I", "E5b-Q",
                "E5b-I+Q", "E5-I", "E5-Q", "E5-I+Q", "E6-B", "E6-C", "E6-B+C", None),
    "gps": ("L1 C/A", None, None, "L1C(D)", "L1C(P)", "L1C(D+P)", "L2 CM", "L2 CL",
            "L2 CM+CL", "L2 P", None, "L5 I", "L5 Q", "L5 I+Q", None, None),
}
NA_13, NA_12, NA_11 = -4096, -2048, -1024           # "data not available"
DONT_USE_13 = 4095                                   # DCC: the satellite shall not be used


class _Bits:
    def __init__(self, data: bytes):
        self.b = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        self.i = 0

    def u(self, n: int) -> int:
        if self.i + n > self.b.size:
            raise ValueError("HAS message shorter than its content")
        v = _uint(self.b, self.i, n)
        self.i += n
        return v

    def s(self, n: int) -> int:
        v = self.u(n)
        return v - (1 << n) if v >> (n - 1) else v


@dataclass
class GnssMask:
    gnss: str
    prns: List[int]
    signals: List[int]                   # signal indices (table 20)
    cells: Optional[List[List[bool]]]    # [satellite][signal] or None (all)
    nav: int = 0                         # navigation message index (0: I/NAV, LNAV)

    def cells_of(self, n: int) -> List[int]:
        if self.cells is None:
            return list(self.signals)
        return [s for s, on in zip(self.signals, self.cells[n]) if on]


@dataclass
class Mt1:
    toh: int
    flags: Tuple[bool, bool, bool, bool, bool, bool]   # mask, orbit, clock full, subset, code, phase
    mask_id: int
    iod_set: int
    mask: Optional[List[GnssMask]] = None
    orbit: Optional[dict] = None         # {(gnss, prn): (iodref, radial, in-track, cross-track [m])}
    orbit_vi: Optional[int] = None
    clock: Optional[dict] = None         # {(gnss, prn): δC [m] or None (do not use)}
    clock_vi: Optional[int] = None
    code_bias: Optional[dict] = None     # {(gnss, prn): {signal: [m]}}
    phase_bias: Optional[dict] = None    # {(gnss, prn): {signal: (cycles, PDI)}}
    note: str = ""


def _sats(mask: List[GnssMask]):
    for m in mask:
        for n, prn in enumerate(m.prns):
            yield m, n, prn


def parse_mt1(data: bytes, masks: Optional[Dict[int, List[GnssMask]]] = None) -> Mt1:
    """Content of a message of type 1. A message without its own mask uses the
    one of the same mask ID in `masks` (from earlier messages); blocks that
    need a mask that is not known yet are left out (note)."""
    r = _Bits(data)
    toh = r.u(12)
    flags = tuple(bool(r.u(1)) for _ in range(6))
    r.u(4)
    msg = Mt1(toh=toh, flags=flags, mask_id=r.u(5), iod_set=r.u(5))
    if flags[0]:
        msg.mask = []
        for _ in range(r.u(4)):
            gid = r.u(4)
            satm = r.u(40)
            sigm = r.u(16)
            prns = [i + 1 for i in range(40) if satm >> (39 - i) & 1]
            sigs = [i for i in range(16) if sigm >> (15 - i) & 1]
            cells = None
            if r.u(1):
                cells = [[bool(r.u(1)) for _ in sigs] for _ in prns]
            msg.mask.append(GnssMask(GNSS.get(gid, f"gnss{gid}"), prns, sigs, cells, r.u(3)))
        r.u(6)
        if masks is not None:
            masks[msg.mask_id] = msg.mask
    mask = msg.mask or (masks or {}).get(msg.mask_id)
    if mask is None:
        if any(flags[1:]):
            msg.note = f"mask {msg.mask_id} not received yet"
        return msg
    if flags[1]:
        msg.orbit_vi = r.u(4)
        msg.orbit = {}
        for m, _, prn in _sats(mask):
            iod = r.u(10 if m.gnss == "galileo" else 8)
            dr, dit, dct = r.s(13), r.s(12), r.s(12)
            if NA_13 in (dr,) or NA_12 in (dit, dct):
                continue
            msg.orbit[(m.gnss, prn)] = (iod, dr * 0.0025, dit * 0.008, dct * 0.008)
    if flags[2]:
        msg.clock_vi = r.u(4)
        mult = [r.u(2) + 1 for _ in mask]
        msg.clock = {}
        for i, m in enumerate(mask):
            for prn in m.prns:
                v = r.s(13)
                if v == NA_13:
                    continue
                msg.clock[(m.gnss, prn)] = None if v == DONT_USE_13 else v * 0.0025 * mult[i]
    if flags[3]:
        vi = r.u(4)
        msg.clock_vi = vi if msg.clock_vi is None else msg.clock_vi
        msg.clock = msg.clock or {}
        for _ in range(r.u(4)):
            gid = r.u(4)
            mult = r.u(2) + 1
            m = next((q for q in mask if q.gnss == GNSS.get(gid)), None)
            if m is None:
                msg.note = f"clock subset for GNSS {gid} outside the mask"
                return msg
            sub = [prn for prn in m.prns if r.u(1)]
            for prn in sub:
                v = r.s(13)
                if v != NA_13:
                    msg.clock[(m.gnss, prn)] = None if v == DONT_USE_13 else v * 0.0025 * mult
    if flags[4]:
        r.u(4)
        msg.code_bias = {}
        for m, n, prn in _sats(mask):
            row = {}
            for sig in m.cells_of(n):
                v = r.s(11)
                if v != NA_11:
                    row[SIGNALS.get(m.gnss, ())[sig] if sig < 16 else sig] = v * 0.02
            msg.code_bias[(m.gnss, prn)] = row
    if flags[5]:
        r.u(4)
        msg.phase_bias = {}
        for m, n, prn in _sats(mask):
            row = {}
            for sig in m.cells_of(n):
                v, pdi = r.s(11), r.u(2)
                if v != NA_11:
                    row[SIGNALS.get(m.gnss, ())[sig] if sig < 16 else sig] = (v * 0.01, pdi)
            msg.phase_bias[(m.gnss, prn)] = row
    return msg


def message_time(toh: int, t_receive_gst: float) -> float:
    """Reference time of a message (GST seconds of the week) from its time of
    hour: the current hour at reception, or the one before if TOH lies ahead
    (section 7.7)."""
    hour = np.floor(t_receive_gst / 3600.0) * 3600.0
    t = hour + toh
    return t - 3600.0 if t > t_receive_gst + 1e-6 else t


def encode_mt1(msg: Mt1) -> Tuple[bytes, int]:
    """A message of type 1 as octets, padded with "0101…" to whole pages, and its
    number of pages (synthetic signals and tests). Uses msg.mask for the order."""
    out: List[int] = []

    def put(v: int, n: int) -> None:
        out.extend(_to_bits(v & ((1 << n) - 1), n))

    put(msg.toh, 12)
    for f in msg.flags:
        put(int(f), 1)
    put(0, 4)
    put(msg.mask_id, 5)
    put(msg.iod_set, 5)
    mask = msg.mask
    gid = {v: k for k, v in GNSS.items()}
    if msg.flags[0]:
        put(len(mask), 4)
        for m in mask:
            put(gid[m.gnss], 4)
            put(sum(1 << (39 - (p - 1)) for p in m.prns), 40)
            put(sum(1 << (15 - s) for s in m.signals), 16)
            put(int(m.cells is not None), 1)
            if m.cells is not None:
                for row in m.cells:
                    for c in row:
                        put(int(c), 1)
            put(m.nav, 3)
        put(0, 6)
    if msg.flags[1]:
        put(msg.orbit_vi or 0, 4)
        for m, _, prn in _sats(mask):
            iod, dr, dit, dct = msg.orbit.get((m.gnss, prn), (0, None, None, None))
            put(iod, 10 if m.gnss == "galileo" else 8)
            put(NA_13 if dr is None else int(round(dr / 0.0025)), 13)
            put(NA_12 if dit is None else int(round(dit / 0.008)), 12)
            put(NA_12 if dct is None else int(round(dct / 0.008)), 12)
    if msg.flags[2]:
        put(msg.clock_vi or 0, 4)
        for _ in mask:
            put(0, 2)                                  # multiplier 1
        for m, _, prn in _sats(mask):
            v = msg.clock.get((m.gnss, prn), "na")
            put(NA_13 if v == "na" else DONT_USE_13 if v is None else int(round(v / 0.0025)), 13)
    if msg.flags[4]:
        put(0, 4)
        names = SIGNALS
        for m, n, prn in _sats(mask):
            row = msg.code_bias.get((m.gnss, prn), {})
            for sig in m.cells_of(n):
                v = row.get(names[m.gnss][sig])
                put(NA_11 if v is None else int(round(v / 0.02)), 11)
    if msg.flags[5]:
        put(0, 4)
        for m, n, prn in _sats(mask):
            row = msg.phase_bias.get((m.gnss, prn), {})
            for sig in m.cells_of(n):
                v = row.get(SIGNALS[m.gnss][sig])
                put(NA_11 if v is None else int(round(v[0] / 0.01)), 11)
                put(0 if v is None else v[1], 2)
    k = max(1, -(-len(out) // 424))
    out.extend([i & 1 for i in range(k * 424 - len(out))])    # "0101…"
    return np.packbits(np.array(out, dtype=np.uint8)).tobytes(), k


def example_mt1(prns: Sequence[int] = (3, 11, 24), toh: int = 1200, seed: int = 0) -> Mt1:
    """A plausible type-1 message for synthetic signals: Galileo mask, orbit,
    clock and code biases on E1-C, E5a-Q, E5b-Q and E6-C."""
    r = np.random.default_rng(seed)
    mask = [GnssMask("galileo", sorted(prns), [1, 4, 7, 13], None, 0)]
    orbit = {("galileo", p): (int(r.integers(0, 1024)), round(float(r.normal(0, 0.05)), 4),
                              round(float(r.normal(0, 0.2)), 3), round(float(r.normal(0, 0.1)), 3))
             for p in prns}
    clock = {("galileo", p): round(float(r.normal(0, 0.3)), 4) for p in prns}
    cb = {("galileo", p): {s: round(float(r.normal(0, 1)), 2) for s in ("E1-C", "E5a-Q", "E5b-Q", "E6-C")}
          for p in prns}
    return Mt1(toh=toh, flags=(True, True, True, False, True, False), mask_id=3, iod_set=7,
               mask=mask, orbit=orbit, orbit_vi=10, clock=clock, clock_vi=4, code_bias=cb)


# ---------------------------------------------------------------------------
# Applying the corrections (ICD section 7)
# ---------------------------------------------------------------------------
GPS_UTC_S = 18                          # GPS (and GST) − UTC since 2017 [s]
# signals of GNSS-Lab and the HAS code bias that belongs to them (table 20)
BIAS_SIGNAL = {"gps": ("L1 C/A",), "galileo": ("E1-C", "E1-B", "E1-B+C"),
               "e5b": ("E5b-Q", "E5b-I", "E5b-I+Q")}


def _valid(vi: Optional[int]) -> float:
    if vi is None or not 0 <= vi < len(VALIDITY_S) or VALIDITY_S[vi] is None:
        return 0.0
    return float(VALIDITY_S[vi])


@dataclass
class HasCorrections:
    """The corrections of every satellite with their reference time (GPS = GST
    seconds of week) and validity: orbits per (gnss, prn) with IODref and IOD
    set, clocks per (gnss, prn) with IOD set, code biases. A clock belongs to
    the orbit of the same IOD set (section 7.6). orbit/clock/code_bias hold the
    latest; the history holds each with its time of reception, so that a
    measurement at time t uses what had been received by then (after the fact,
    as from a file, the latest would lie in the future of earlier epochs)."""
    orbit: Dict[tuple, tuple] = field(default_factory=dict)  # (iod, dr, dit, dct, t, valid, set)
    clock: Dict[tuple, tuple] = field(default_factory=dict)  # (dC or None, t, valid, set)
    code_bias: Dict[tuple, dict] = field(default_factory=dict)
    history: Dict[tuple, list] = field(default_factory=dict)  # (kind, key) -> [(t_rx, value)]
    datum: Dict[str, float] = field(default_factory=dict)     # system -> common part [m]
    masks: Dict[int, list] = field(default_factory=dict)
    used: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)

    def add(self, msg: Mt1, t_receive: float) -> None:
        """Takes a type-1 message received at t_receive (GST seconds of week)."""
        t = message_time(msg.toh, t_receive % 604800.0) + \
            (t_receive - t_receive % 604800.0)
        for key, (iod, dr, dit, dct) in (msg.orbit or {}).items():
            self._keep("orbit", key, t_receive,
                       (iod, dr, dit, dct, t, _valid(msg.orbit_vi), msg.iod_set))
        for key, dc in (msg.clock or {}).items():
            self._keep("clock", key, t_receive, (dc, t, _valid(msg.clock_vi), msg.iod_set))
        for key, row in (msg.code_bias or {}).items():
            self._keep("code_bias", key, t_receive, dict(row))

    def _keep(self, kind: str, key: tuple, t_rx: float, value) -> None:
        getattr(self, kind)[key] = value
        self.history.setdefault((kind, key), []).append((t_rx, value))

    def _at(self, kind: str, key: tuple, t: float):
        """The newest value received by time t; without a history the latest."""
        hist = self.history.get((kind, key))
        if not hist:
            return getattr(self, kind).get(key)
        best = None
        for t_rx, value in hist:
            if (t - t_rx + 302400.0) % 604800.0 - 302400.0 >= 0.0:
                best = value
        return best

    def _reject(self, why: str) -> None:
        if self._counting:
            self.rejected[why] = self.rejected.get(why, 0) + 1

    _counting = True

    def set_datum(self, sats) -> None:
        """Common part of the HAS change of the modelled pseudorange per system, from
        the satellites (system, number, ephemeris, time) of one epoch. The ICD warns
        of a common offset of the HAS GPS clocks (section 7.3); the code biases differ
        from T_GD/BGD by a common part as well. Taken out, the receiver clock and the
        inter-system bias keep the meaning they have with the broadcast clocks – this
        matters when the bias cannot be estimated (few satellites) and is held
        fixed. Only the differences between the satellites of a system remain."""
        from .constants import C
        parts: Dict[str, list] = {}
        for system, num, eph, t in sats:
            if system not in BIAS_SIGNAL:
                continue
            hs = self.for_sat(system, num, eph.get("iode") if system == "gps"
                              else eph.get("iodnav"), t, count=False)
            if hs is not None:
                parts.setdefault(system, []).append(
                    -C * eph.get("tgd", 0.0) - hs["dclock_m"] - hs["code_bias_m"])
        self.datum = {k: float(np.mean(v)) for k, v in parts.items()}

    def for_sat(self, system: str, prn: int, iod: Optional[int], t: float,
                count: bool = True) -> Optional[dict]:
        """Corrections of one satellite at GPS/GST time t (seconds of week), or None:
        orbit and clock of the same IOD set, IODref equal to the ephemeris in use,
        both still valid (a small allowance for the travel time), and a code bias
        for the tracked signal."""
        self._counting = count
        gnss = "galileo" if system in ("galileo", "e5b") else "gps" if system == "gps" else None
        if gnss is None or iod is None:
            return None
        key = (gnss, prn)
        o, c = self._at("orbit", key, t), self._at("clock", key, t)
        if o is None or c is None:
            self._reject("no orbit or clock")
            return None
        if o[0] != int(iod) % (1024 if gnss == "galileo" else 256):
            self._reject("other ephemeris (IOD)")
            return None
        if o[6] != c[3]:
            self._reject("clock of another IOD set")
            return None
        for t_ref, valid in ((o[4], o[5]), (c[1], c[2])):
            age = (t - t_ref + 302400.0) % 604800.0 - 302400.0
            if not -5.0 <= age <= valid + 5.0:
                self._reject("expired")
                return None
        if c[0] is None:
            self._reject("do not use")
            return None
        row = self._at("code_bias", key, t) or {}
        cb = next((row[s] for s in BIAS_SIGNAL[system] if s in row), None)
        if cb is None:
            self._reject("no code bias")
            return None
        self.used += count
        return {"ntw": (o[1], o[2], o[3]), "dclock_m": c[0], "code_bias_m": cb}

    @classmethod
    def from_json(cls, path: str) -> "HasCorrections":
        """From the result of 'gnsslab has --json' (needs the start time of the
        recording, NAME.rec.json): every message again, in order."""
        import json
        with open(path, encoding="utf-8") as fh:
            j = json.load(fh)
        if j.get("t0_gps_tow") is None:
            raise ValueError(f"{path}: no start time of the E6 recording (NAME.rec.json)")
        out = cls()
        for m in j.get("messages", []):
            if not m.get("hex"):
                continue
            try:
                msg = parse_mt1(bytes.fromhex(m["hex"]), out.masks)
            except ValueError:
                continue
            out.add(msg, j["t0_gps_tow"] + m["t_s"])
        return out


def ntw_to_ecef(x: np.ndarray, v: np.ndarray, ntw: Sequence[float]) -> np.ndarray:
    """Orbit correction from radial, in-track, cross-track to ECEF (eq. 18–21)."""
    et = v / np.linalg.norm(v)
    w = np.cross(x, v)
    ew = w / np.linalg.norm(w)
    en = np.cross(et, ew)
    return en * ntw[0] + et * ntw[1] + ew * ntw[2]


def gps_tow_from_utc(text: str) -> Tuple[int, float]:
    """GPS week and second of week from 'YYYY-MM-DD HH:MM:SS.sss' UTC."""
    import datetime as dt
    t = dt.datetime.strptime(text, "%Y-%m-%d %H:%M:%S.%f" if "." in text
                             else "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
    s = (t - dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)).total_seconds() + GPS_UTC_S
    return int(s // 604800), s % 604800
