# Stage 19 – BeiDou B3I

The open BeiDou signal on 1268.52 MHz, sent by BeiDou-2 and BeiDou-3 on all
orbits (MEO, IGSO, GEO). Source: **BDS-SIS-ICD-B3I-1.0** (China Satellite
Navigation Office, February 2018).

**Checked with a real recording (22 December 2026): four satellites and a
position – and with a live run of 10 minutes the same day.** D2 of the GEOs is
checked with synthetic signals only; the user interface has not yet run with a
real HackRF on this band.

| Step | Content | Status |
|---|---|---|
| 1 | Codes (table 4-1), test signal generator | done |
| 2 | Acquisition, tracking (D1 with NH code, D2 of the GEOs) | done (D2: synthetic) |
| 3 | D1 and D2 messages, clock without T_GD, position, command line | done (D2: synthetic) |
| 4 | Live operation, gap search, user interface | done (synthetic) |
| 5 | Real recording | done (22 December 2026) |
| 6 | Live run with the HackRF (command line) | done (22 December 2026) |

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
only one of them with the reciprocal polynomial. That the output is taken from
stage 13 was confirmed by the real satellites.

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

## Real recording (22 December 2026)

120 s at a window with the SPK6618H (HackRF, 20 MS/s, LNA 24 dB, VGA 30 dB).

| Satellite | Elevation | C/N0 | Ephemeris |
|---|---|---|---|
| C39 | 52° | 44.9 dB-Hz | complete |
| C22 | 50° | 43.2 dB-Hz | complete |
| C21 | 52° | 38.4 dB-Hz | complete |
| C14 | 31° | 37.3 dB-Hz | complete |

- **Search:** these four in 40 ms; 200 ms found no further one. No GEO.
- **Gap:** 224 samples (11 µs) were missing at 15.4 s, which hackrf_transfer did
  not report. All four channels lost the signal there. The remaining 104 s,
  found by `gnsslab gaps`, were evaluated.
- **Position:** in all 104 epochs, spread 0.7 m east, 0.6 m north, 1.2 m up.
  Against the mean of four one-hour live runs at the same window it is about
  11 m off horizontally and 5 m in height, with four satellites on one side of
  the sky (PDOP 9.4).
- **Clock without T_GD:** with four satellites the residuals of the solution say
  nothing. At the position of the live runs, with only the clock free, the
  ranges fit to 1.4 m without T_GD and to 3.3 m with T_GD1 subtracted. This
  supports the ICD's rule; it is one recording.

## Live run (22 December 2026, 10 minutes)

`gnsslab live --system b3i`, 10 MS/s, same antenna and window, right after the
recording.

- **Reception:** nothing dropped, no gap, compute load 30–43 % of one core. C14,
  C21, C22 and C39 were held to the end at 35–45 dB-Hz.
- **Start:** three satellites after 2.4 s, the fourth after 19 s (200-ms
  search), first position after 56 s.
- **Position:** every second from then on (544). The error against the one-hour
  live runs was 24 m horizontally (median), 95 % below 46 m, and grew from about
  10 m to 50 m. The geometry of the four satellites got worse all the time: PDOP
  14 at the start, 52 at the end.
- **C26** was found after 507 s with 34 dB-Hz and gave an ephemeris, but stood
  only 3° above the horizon, below the mask of 5°: not used, as intended.
- **New ephemerides** at the full hour (09:00 UTC) were taken over without a break.
- **Guard:** normal throughout, no false alarm.

B3I alone depends on where the few BeiDou satellites stand; its use is together
with another band.
