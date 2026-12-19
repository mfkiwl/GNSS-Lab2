# Stage 14 – E5b band: Galileo E5b and BeiDou B2b

The band on 1207.14 MHz, from the band recording to a position, live
operation and the user interface: Galileo E5b (source **Galileo OS SIS ICD,
issue 2.3**, December 2026) and BeiDou B2b (source **BDS-SIS-ICD-B2b-1.0**,
July 2020) – alone or together from the same file.

| Step | Content | Status |
|---|---|---|
| 1 | Codes of both signals, test signal generator | done |
| 2 | Acquisition, tracking (E5b-I with CS4, B2b_I) | done |
| 3 | Messages: I/NAV on E5b, B-CNAV3 with LDPC(162,81) | done |
| 4 | Position of each system alone or jointly, command line | done |
| 5 | Live operation, gap search, user interface | done |
| 6 | Real signals | **open** |

So far tested with synthetic signals only (files, never transmitted).

```bash
gnsslab record e5b.bin --band e5b --duration 120     # multi-band antenna needed
gnsslab pos e5b.bin --system e5b+b2b
gnsslab live --system e5b+b2b --lna 24
gnsslab synth test.bin --e5b --b2b --locator JN58 --fs 10M --duration 40 --count 4
```

In the user interface: system *E5b band: Galileo E5b + BeiDou B2b* (or one of
them alone) in tabs 2 to 6.

## Galileo E5b (`e5b.py`, `e5btracking.py`, `inav.py`)

E5b is the upper half of the AltBOC E5 signal; around its own centre it looks
like E5a: E5b-I with data, E5b-Q as a pilot, both 10230 chips at 10.23 Mchip/s.

- **Codes:** two 14-stage registers, feedback taps 64021 and 51445 (E5b-I) or
  43143 (E5b-Q), octal. The generator reproduces the first 24 chips of all 100
  codes in tables 19 and 20.
- **Secondary codes:** E5b-I carries CS4 = 1110 on every 4-ms symbol, E5b-Q a
  100-chip code per satellite (CS100 number 50 + SVID).
- **Tracking** of E5b-I, coherent over up to 4 ms. The pilot is used in the
  search and the gap search, not yet in the tracking.
- **Message:** the I/NAV of E1-B with the same pages, coding and words. Three
  things differ: a symbol lasts 4 code periods instead of one, even page parts
  start at even seconds of GST (on E1-B at odd ones), and there is no OSNMA
  (the field is reserved).
- **Clock:** the group delay of a single-frequency E5b user is
  (f_E1/f_E5b)² · BGD(E1,E5b). Health comes from the E5b fields of word 5.

## BeiDou B2b (`b2b.py`, `b2btracking.py`, `bcnav3.py`)

B2b_I of the BeiDou-3 MEO and IGSO satellites: 10230 chips at 10.23 Mchip/s,
1000 symbols/s.

- **Codes:** Gold codes from two 13-stage registers, register 1 reset after
  8190 chips. All 53 codes (PRN 6–58) match the first and last 24 chips of
  table 5-1.
- **One symbol per code period** and no secondary code. The PLL therefore
  integrates over 1 ms only, less than for any other signal of this band or
  the L5 band: weak satellites are lost earlier.
- **Frames** of 1 s: 16 symbols preamble (0xEB90), 6 symbols PRN, 6 reserved,
  972 symbols of a 64-ary LDPC(162,81) code; 486 message bits with CRC-24Q.
  The encoding example of the ICD is reproduced bit for bit.
- **Message types:** 10 ephemeris, 30 clock, group delay, BDGIM ionosphere,
  BDT–UTC, EOP and health, 40 BDT–GNSS offset and almanacs. There is no issue
  number: ephemeris and clock belong together when t_oe equals t_oc.
- **Clock:** Δt_SV − T_GD,B2bI; the reference of the clock is B3I.

Table 7-2 of the ICD prints a scale factor of 3 for the seconds of week (SOW).
With 20 bits, a range up to 604799 s and one frame per second the field can
only count single seconds, so GNSS-Lab reads it that way. A real recording has
to confirm this.

**Not included: PPP-B2b.** The GEO satellites send precise orbit and clock
corrections on this carrier, specified in a document of its own. They are
aimed at receivers with carrier-phase positioning in and around China.

## Position

Satellite ids `E5B_ID + PRN` and `B2B_ID + PRN` (labels "E11 E5b",
"C25 B2b"). There is no GPS signal in this band: the system with more
satellites is the clock reference, the other one gets a receiver bias. The
broadcast offsets to GPS time (GGTO, BGTO) are applied first. Ionosphere:
NeQuick G for E5b and BDGIM for B2b, scaled to 1207.14 MHz.

## Live

Built from the start like the L5 band: 10 MS/s with a 9 MHz filter, the
HackRF is read by a process of its own, gaps are detected from the common code
shift of the satellites, and each satellite gets up to four attempts after a
gap. Tracking takes about 8.5 % of a core per channel, the same as E5a and B2a.

**Gaps of whole code periods** need a check of their own here. Such a gap does
not move the code phase. On B2b nothing marks the millisecond, and CS4 of E5b
repeats every 4 ms – the tracking simply continues, with time marks that are
off by the length of the gap. The receiver therefore compares the newest time
mark of a satellite with the oldest one kept; if they moved against each
other, all channels start anew. To see it soon, only the newest seconds are
decoded once the first messages are there. The test leaves out 8 ms 11 s after
the start of a synthetic recording.

`gnsslab gaps` knows the band as well (`--band e5b`, or from the centre
frequency). The whole milliseconds come from the E5b pilot only.

## Open

- A recording of real signals: code and message checks above all, the SOW
  scale of B2b, the page timing of E5b, C/N0 at 10 and 20 MS/s.
- Live run with the HackRF.
- Pilot tracking of E5b-Q.
- BeiDou B2I of the BeiDou-2 satellites on the same carrier (band plan only).
