# Stage 19 – BeiDou B3I

The open BeiDou signal on 1268.52 MHz, sent by BeiDou-2 and BeiDou-3 on all
orbits (MEO, IGSO, GEO). Source: **BDS-SIS-ICD-B3I-1.0** (China Satellite
Navigation Office, February 2018).

**So far checked with synthetic signals only** – a real recording and a live
run are still to come.

| Step | Content | Status |
|---|---|---|
| 1 | Codes (table 4-1), test signal generator | done |
| 2 | Acquisition, tracking (D1 with NH code, D2 of the GEOs) | done (synthetic) |
| 3 | D1 and D2 messages, clock without T_GD, position, command line | done (synthetic) |
| 4 | Live operation, gap search, user interface | done (synthetic) |
| 5 | Real recording, live run with the HackRF | open |

Synthetic test signals are only ever written to files, never transmitted.

```bash
gnsslab record b3.bin --band b3 --duration 120       # multi-band antenna needed
gnsslab pos b3.bin --system b3i
gnsslab live --system b3i
gnsslab synth test.bin --b3i --locator JN58 --duration 40 --count 6 --fs 10M
```

In the user interface: system *B3 band: BeiDou B3I* in tabs 2 to 6, also for
the second HackRF. Satellites are shown as C30 B3I.

## Signal (`b3i.py`)

BPSK with 10.23 Mchip/s and 10230 chips, so one code period is 1 ms. The main
lobe is 20.46 MHz wide: `record --band b3` takes 20 MS/s, live runs at 10 MS/s
with a 9 MHz filter like the L5 and E5b bands.

The code is the sum of two 13-stage registers:

- **G1** = 1 + X + X³ + X⁴ + X¹³, all ones at the start, reset after 8190 chips.
- **G2** = 1 + X + X⁵ + X⁶ + X⁷ + X⁹ + X¹⁰ + X¹² + X¹³, with a start state of its
  own per satellite.

Table 4-1 gives every G2 start twice, as a state and as a number of shifts from
all ones. Both agree for all 63 satellites with the register used here, and for
only one of them with the reciprocal polynomial. What this does not prove is that the
output is taken from stage 13; a real satellite has to confirm it.

## Tracking (`b3itracking.py`)

The B1I channel with another code and carrier. MEO and IGSO satellites carry
D1 at 50 bit/s on the 20-bit Neumann-Hoffman code, the GEOs (C01–C05, C59–C63)
D2 at 500 bit/s without one.

## Message and clock

D1 and D2 are those of B1I (`d1nav.py`, `d2nav.py`; D2 is beta). One thing
differs: the broadcast clock a0 refers to B3I, so a B3I pseudorange needs **no
T_GD**. The ionospheric delay is scaled to the carrier: 1.54 times that on L1.

B3I has a bias of its own against GPS (`isb_b3i_m`); alone in its band it is
the reference and none is estimated. The D2 clock corrections Δt of the GEOs are
applied to B1I only.

## Live and data gaps

The band has the HackRF reading process of its own from the start. A gap shows as a
common shift of the codes. A gap of whole code periods would escape this: the
receiver therefore compares the time marks of the subframes, as on E5b. The gap
search (`gnsslab gaps`, band `b3i`) finds a gap, but not its whole
milliseconds, because data bits run on top of the NH code.

## Checks (`tests/test_b3i.py`)

| Check | Result |
|---|---|
| search over all 63 satellites, 20 ms | the five sent ones, no other |
| position from a 38-s file, 4 D1 satellites and a GEO with D2 | 0.3 m (median), 1.0 m at most |
| live receiver on the same kind of file | all five ephemerides, position within 5 m |
| gap of 0.34 ms in a file | found, length right to 4 samples |
| gap of 5.5 ms, live | noticed, all four satellites back |

The position check uses the same orbit and clock model for making and reading
the signal: it proves the processing, not the reading of the ICD.
