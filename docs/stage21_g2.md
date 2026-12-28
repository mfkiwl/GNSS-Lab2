# Stage 21 – GLONASS L2OF (G2)

The second open FDMA signal of GLONASS, around 1246 MHz. Source: **GLONASS ICD,
Navigational radiosignal in bands L1, L2, Edition 5.1** (Moscow 2008), sections
3.2–3.3 and 4.4.

**Checked with a real recording (26 December 2026): four satellites and a
position. Live position with four satellites on 28 December 2026.**

| Step | Content | Status |
|---|---|---|
| 1 | Carriers, test signal generator | done |
| 2 | Acquisition, tracking | done (synthetic) |
| 3 | Strings, clock with Δτn, position, command line | done (synthetic) |
| 4 | Live operation, gap search, user interface, guard pair G1–G2 | done (synthetic) |
| 5 | Real recording | done (26 December 2026) |
| 6 | Live run with the HackRF | done (26 and 28 December 2026), live position with four satellites |

Synthetic test signals are only ever written to files, never transmitted.

```bash
gnsslab record g2.bin --band g2 --duration 120       # multi-band antenna needed
gnsslab pos g2.bin --system g2
gnsslab live --system g2
gnsslab synth test.bin --g2 --locator JN58 --duration 40 --count 6 --fs 10M
```

In the user interface: system *G2 band: GLONASS L2OF* in tabs 2 to 6, also for
the second HackRF. Satellites are shown by frequency channel, e.g. R+03 G2.

## Signal (`g2.py`)

Ranging code (511 chips at 0.511 Mchip/s), meander, time mark and strings are those
of L1OF ([stage 9](stage9_glonass.md)). Only the carriers differ:

    f_k = 1246 MHz + k · 437.5 kHz,   k = −7 … +6

which is 7/9 of the L1 carrier in every channel. The channels span 1242.94 to
1248.63 MHz. The recording is centred on 1245.78125 MHz, halfway between channels
−1 and 0, so the DC line of the HackRF falls between two channels. It takes
10 MS/s with a 9 MHz filter, as on G1.

## Clock

The L2 signal leaves the satellite later than the L1 signal by Δτn = t_f2 − t_f1
(string 4, a few nanoseconds). The satellite clock τn refers to L1, so on G2

    Δt_SV = −τn − Δτn + γn · (t − tb)

The synthetic signals are made with the same formula; its sign follows from the
definition in the ICD. The real values (−4 to +5 ns, about 1 m) are too small to
confirm it with the recording below.

The ionospheric delay is 1.65 times that on L1; it is scaled per channel.

## Position, live, guard

G2 has a bias of its own against GPS (`isb_g2_m`); alone in its band it is the
reference and none is estimated. Live, the band has its own HackRF reading process
from the start. The gap search uses each channel at its offset, as on G1.

With two HackRFs on G1 and G2 the guard compares the same satellite on both bands
([stage 16](stage16_two_hackrfs.md)). The pair is found by the frequency channel:
two satellites share one, but they stand on opposite sides of the Earth.

## Real recording (26 December 2026)

120 s at a window with the SPK6618H, 10 MS/s, no overruns, no gaps found.

| Satellite | C/N0 | Elevation | Strings |
|---|---|---|---|
| R-01 G2 | 39 dB-Hz | 22° | 58, no error |
| R-02 G2 | 36 dB-Hz | 28° | 58, no error |
| R+03 G2 | 36 dB-Hz | 22° | 58, no error |
| R-07 G2 | 31 dB-Hz | 9° | about 45 |
| R+01 G2 | 29 dB-Hz | – | seen, not tracked |

Position in all 120 epochs: 21 m horizontally from the reference (median, 95 % within
54 m) and 53 m too low, at PDOP 12: all four satellites stand in the west and north.
With the place known, the ranges of the three strong ones agree within 5 m. Orbit and
carrier agree to 0.4 Hz. It is the first GLONASS position of GNSS-Lab from real signals.

The recording led to three corrections, which apply to G1 as well:

- **Bit start of weak signals.** The middle of the bits had to show four times as many
  sign changes as any other position. At 30 dB-Hz it reaches only three times, so R-07
  was given up after 3 s. Now a statistically clear lead is enough (simulation: found in
  96 % at 30 dB-Hz, never wrong, never in noise).
- **False strings.** The relative code turns one wrong symbol into two wrong bits. The
  Hamming code then "corrects" a third one or notices nothing; R-07 got an orbit of
  36 782 km radius and there was no position. Corrections are now taken only at the first
  data bit, and strings with two doubtful bits are dropped (false strings in noise: from
  up to 9.5 % to below 0.1 %).
- **Orbit check.** Radius and speed of an ephemeris must fit a GLONASS orbit.

## Live run (26 December 2026, 10 min)

Nothing dropped, no data gap, compute load 59 % of one core on average, no finding of the
guard. R-02 and R+03 were found after 3 s and had their ephemerides after 23 s; R+06 came
after 137 s. All three were held to the end (31 to 43 dB-Hz). There was no fourth
satellite, hence no position: by the almanac five more stood above the horizon
(R-03 at 70°, R+05 at 60°, R-04 at 34–38°, R+04 at 25°, R-07 at 20°). Four of them were on the
side away from the window, R-07 at its edge. `gnsslab sky --system g2 --azimuth …` now tells
beforehand when four satellites stand in front of the window.

The run also brought a wrong almanac: slot 15 with a period 76 min too long and an
inclination of 51°. Almanacs whose period or inclination do not fit GLONASS are now dropped.

R+06 (32 dB-Hz) was found five times before and dropped each time by the check in the
current signal, which took only 40 ms; that cost about 110 s. G1 and G2 are now checked over
200 ms. In the recording this confirms R-07 (31 dB-Hz) in 78 of 78 tries instead of 4, and
none of 312 tries on empty channels. Seen live on 28 December (below).

## Live position (28 December 2026, 35 min)

Time chosen with `gnsslab sky --system g2 --view`: four satellites in view of the window from 18:59
to 19:24. **First position after 358 s, 1340 positions, always from exactly four satellites** (R-02
41–44, R-01 31–36, R+02 33–38, R+03 30–38 and later R-07 25–33 dB-Hz, 5 to 95 % of the values).

| Part | Positions | Horizontal error, median / 95 % | Height, median |
|---|---|---|---|
| PDOP 13 to 7 (R-01, R-02, R+02, R+03) | 703 | 18 / 52 m | −30 m |
| PDOP about 4 (R-07 instead of R+03) | 637 | 11 / 25 m | −21 m |
| all | 1340 | 14 / 40 m | −27 m |

* Errors against the reference position of the other bands and the measured height of the antenna.
  With four satellites nothing checks a wrong range; the ionosphere came from stored GPS
  coefficients. G2 alone is much less accurate than GPS and Galileo at this window.
* **Weak satellites** set the limit. At 28 to 30 dB-Hz R+02 (up to 332 s) and R-07 (from 1751 s)
  were found again and again and given up after 3.3 s without a bit boundary; each time that
  left three satellites and no position. Improved the same day: weak satellites are now held down to
  28 dB-Hz ([stage 9](stage9_glonass.md)), not yet seen live.
* **The check over 200 ms** let R+02 and R-07 through at 28 to 30 dB-Hz; three tries were refused.
* **Overload.** The compute load was 50 to 80 % at first, but 85 to 122 % between 5 and 19 min, with four
  satellites; 9.4 s of signal were dropped, all between 1031 and 1125 s. A real-time replay
  of the recording of 26 December with four satellites, right after the run, took 54 % and dropped
  nothing. So the receiver itself has room; most likely other programs slowed it down
  (not recorded which).
* **Gaps.** The dropped pieces gave seven signal jumps. All satellites came back within 0.6 s, but R+03 was
  lost again 3 s after the second one; the position was carried on twice. The guard reported them as notes, not as alarms.
* **Guard:** suspicious, then alarm for the level (+3.5 to +6 dB) with C/N0 down by 4.4 dB, from 129 to 147 s:
  a short disturbance of unknown origin. Twice "the fixed antenna seems to move" (19 and
  27 m from the anchor): false, the position with four weak satellites wanders that much.
  With four satellites the guard now judges only the distance, no longer the speed ([stage 13](stage13_motion_bands.md)).

## Tests

`tests/test_g2.py`: carriers, clock, search over all 14 channels, position from a
file, live, gap search, live gap. `tests/test_gui.py`: tabs 2–4 and 6.
