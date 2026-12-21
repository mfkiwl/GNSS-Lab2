# Stage 18 – BeiDou PPP-B2b (precise corrections from the GEOs)

The BeiDou-3 GEO satellites send **PPP-B2b** on 1207.14 MHz, in the E5b band
that stage 14 already receives: free corrections of the orbits, clocks and
code biases of BeiDou, GPS, Galileo and GLONASS satellites – the Chinese
counterpart of Galileo's HAS (stage 17).

**Checked with synthetic signals only.** The service area is China and its
surroundings. Of the four GEOs only one rises above the horizon in Central
Europe, and only just (see below); a search in a real E5b recording found
nothing. Everything below works on synthetic files; a real check would need a
recording from East Asia.

| Step | Content | Status |
|---|---|---|
| 1 | GEO codes (table 5-1 of the ICD), search and tracking with the B2b tracker | done (synthetic) |
| 2 | Frames: the B-CNAV3 frame (preamble, PRN, LDPC(162,81), CRC-24Q), the service flag | done (synthetic) |
| 3 | Message types 1–7 and 63: read and write | done (round trip of every type) |
| 4 | Corrections: mask, orbit, clock, code biases, URA; IOD SSR / IODP / IODN / IOD Corr rules, validity, history | done |
| 5 | Applying them in a position (`gnsslab pos --pppb2b`) | done (synthetic measurements: 1.9 m → 4 mm) |
| 6 | Real signals | not possible here (GEOs not in view) |
| 7 | Live operation, user interface | not built: nothing to receive here |

Synthetic test signals are only ever written to files, never transmitted.

```bash
gnsslab pppb2b e5b.bin                          # GEO search, frames, corrections
gnsslab pppb2b e5b.bin --json ppp.json          # the messages with the start time
gnsslab pos l1.bin --pppb2b ppp.json            # apply them (an L1 recording of the same time)
```

## Source

**BDS-SIS-ICD-PPP-B2b-1.0**, BeiDou Navigation Satellite System Signal In
Space Interface Control Document, Precise Point Positioning Service Signal
PPP-B2b (Version 1.0), China Satellite Navigation Office, July 2020,
[en.beidou.gov.cn](http://en.beidou.gov.cn/SYSTEMS/ICD/). The PDF is not part
of the repository. The signs of the user algorithms (section 7) are formula
images in the PDF; they were read from the rendered pages.

## Signal and frame

PPP-B2b_I is BPSK(10) with a 10230-chip code at 1000 symbols/s, made by the
generator of B2b_I (stage 14) with its own register-2 start values: PRN 1–5 and
59–63 (`b2b.GEO_DATA`; the first and last 24 chips of all ten agree with
table 5-1). The first three BeiDou-3 GEOs send only this I component.

The frame is that of B-CNAV3, and the LDPC parity-check matrix is the same
(compared element by element):

    preamble 0xEB90 (16) | PRN (6) | reserved flags (6) | 972 symbols: 64-ary LDPC(162,81)

so `bcnav3.decode_frames` finds and decodes the frames unchanged. The highest
reserved flag set means "PPP service of this satellite unavailable"; such
frames are counted and left out. The 486 message bits are the type (6), 456
bits of the type and CRC-24Q. Unlike B-CNAV3 there is no time of week: each
message carries the epoch of its corrections as BDT second of the day.

## Message types

| Type | Content |
|---|---|
| 1 | satellite mask: 255 slots – BDS 1–63, GPS 64–100, Galileo 101–137, GLONASS 138–174; IODP |
| 2 | orbit corrections of 6 satellites: slot, IODN, IOD Corr, radial (0.16 cm), along and cross (0.64 cm), URAI |
| 3 | differential code biases: per satellite a list of (signal and tracking mode, value in 1.7 cm) |
| 4 | clock corrections C0 (0.16 cm) of 23 satellites of the mask (SubType1 = which 23) |
| 5 | URAI of 70 satellites of the mask (SubType2) |
| 6 | clock (from slot Slot_S of the mask, up to 22) and orbit corrections combined |
| 7 | clock (each with its slot, up to 15) and orbit corrections combined |
| 63 | null message |

The most negative value of a field lies outside its effective range and marks
it as invalid ("invalid if the value exceeds the effective range"). URAI 0
means "unknown, not reliable"; 111111 means "URA > 5466.5 mm".

## Using the corrections

Rules (6.2.1.2, 6.3):

- data are used together only with the same **IOD SSR**;
- types 4, 5 and 6 need the mask of their **IODP** (a type 4 before its mask is
  counted as "no mask of this IODP" and dropped);
- **IODN** must equal the issue of the broadcast ephemeris in use – GPS: IODC
  of LNAV, BeiDou: IODC of B-CNAV1, Galileo: IOD nav of I/NAV;
- orbit and clock belong together when their **IOD Corr** is equal;
- nominal validity: orbit 96 s, clock 12 s, code biases 1 day (a 5-s
  allowance for the travel time is added, as for HAS);
- a measurement at time t uses what had been received by t.

User algorithms (7.3–7.5):

    X = X_broadcast − δX,   δX = e_radial·δO_r + e_along·δO_a + e_cross·δO_c
        e_radial = r/|r|,  e_cross = r×ṙ/|r×ṙ|,  e_along = e_cross × e_radial
    t_satellite = t_broadcast − C0/c
    l̃_sig = l_sig − DCB_sig

The code bias of the tracked signal replaces the broadcast group delay (T_GD,
BGD, T_GD,B1Cp). Without one the group delay stays. Like HAS, the common part
of the change per system and epoch is taken out (`set_datum`), so the receiver
clock and the inter-system biases keep their meaning when a bias cannot be
estimated.

Signals corrected (7.1: BDS B1C, GPS LNAV, Galileo I/NAV, GLONASS L1OCd):

| GNSS-Lab | code bias used |
|---|---|
| GPS L1 C/A | mode 0 (L1 C/A) |
| BeiDou B1C | mode 2 (B1C pilot), else 1 (B1C data) |
| Galileo E1 | mode 2 (E1-C), else 1 (E1-B) |
| Galileo E5b | mode 8 (E5b-Q), else 7 (E5b-I) |

Not corrected: GLONASS (GNSS-Lab tracks L1OF, not L1OCd), BeiDou B2a/B2b/B1I
(no IODC to match), GPS L5/L2C (CNAV).

## Visibility from Central Europe

The GEOs stand over the equator at fixed longitudes. Seen from the receiver
site:

| GEO | Longitude | Elevation | Azimuth |
|---|---|---|---|
| C60 | 80° E | +1.7° | 103° |
| C61 | 110.5° E | −16.9° | – |
| C62 | 130° E | −27.8° | – |
| C59 | 140° E | −32.7° | – |

Only C60 is above the horizon, by less than two degrees – usually behind
buildings and terrain even outdoors. A search in the real E5b recording of
19 December 2026 (SPK6618H at the window, 20 MS/s) with GNSS-Lab's acquisition
over 200 ms and 1 s found no GEO, while C29 (32 dB-Hz) stood at 58 σ in the
same 1-s search. At that sensitivity (about 25 dB-Hz) C60 is not there.

Even with a GEO in view, the corrections are made by a network in China:
satellites seen from Europe but not from there would get none.

## Checks (synthetic)

- `tests/test_pppb2b.py`:
  - GEO codes against table 5-1;
  - round trip of every message type; invalid values and URA marks;
  - frames with noise and inverted polarity, the service flag;
  - rules: other IODN, other IOD Corr, expired clock, invalid C0, URA
    unknown, type 4 before its mask, flagged frames; epoch of the day across
    midnight; history;
  - the measurement model: DCB = c·T_GD gives the broadcast model; radial
    +1 m moves the satellite 1 m towards the Earth's centre; C0 = 3 m changes
    the clock by 3 m; along goes with the velocity;
  - common part per system;
  - **signal**: a GEO (C60, PPP-B2b) and an MEO (C30, B-CNAV3) in one E5b
    file, 18 s at 8 MS/s – found, tracked, every frame decoded, frame starts
    on whole BDT seconds, corrections complete;
  - **position**: pseudoranges of satellites whose true orbits and clocks are
    the broadcast ones corrected by PPP-B2b (orbit ±2 m, clock ±3 m, code
    biases ±2 m): without the corrections the position is 1.9 m off, with them
    4 mm;
  - command line `gnsslab pppb2b` with JSON and reading it back.
