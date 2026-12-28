# Stage 22 – BeiDou B2I

The older BeiDou signal on 1207.14 MHz, the carrier of Galileo E5b and BeiDou B2b.

**Synthetic signals only so far.** The receiver and the signal generator rest on the same
assumptions, so the tests cannot show whether these are right: B2I has the ranging code and the
message of B1I, and only the BeiDou-2 satellites (C01–C18) send it. The document of the signal,
BDS-SIS-ICD-2.1 (November 2016), has not been checked yet. A real recording decides.

| Step | Content | Status |
|---|---|---|
| 1 | Codes, test signal generator | done |
| 2 | Acquisition, tracking | done (synthetic) |
| 3 | D1 and D2 (beta), clock with T_GD2, position, command line | done (synthetic) |
| 4 | Live operation, user interface, guard pair with B1C or B1I | done (synthetic) |
| 5 | Check against the ICD | open |
| 6 | Real recording, live run with the HackRF | open |

Synthetic test signals are only ever written to files, never transmitted.

```bash
gnsslab record e5b.bin --band e5b --duration 120     # multi-band antenna needed
gnsslab acq e5b.bin --system b2i
gnsslab pos e5b.bin --system e5b+b2b+b2i
gnsslab live --system e5b+b2b+b2i
gnsslab synth test.bin --b2i --locator KN25 --duration 40 --count 4 --fs 4M
```

In the user interface: *E5b band: Galileo E5b + BeiDou B2b + BeiDou B2I* or *E5b band: BeiDou
B2I* in tabs 2 to 6, also for the second HackRF. Satellites are shown as C11 B2I.

## Signal (`b2i.py`, `b2itracking.py`)

2046 chips at 2.046 Mchip/s, 1 ms. D1 (50 bit/s with the Neumann-Hoffman code) from the
MEO and IGSO satellites, D2 (500 bit/s) from the GEOs. Tracking and decoding are those of B1I
([stage 7](stage7_beidou.md)) on another carrier.

The satellites are few: from Central Europe the MEO and IGSO satellites of BeiDou-2 are seen at
times, the GEOs hardly. B2I therefore adds satellites to E5b and B2b rather than giving a
position of its own.

## Clock and biases

The clock a0 refers to B3I. B2I takes off T_GD2 from the same message (B1I: T_GD1).

In the position B2I has a bias of its own (`isb_b2i_m`), with two or more satellites. The
filter keeps it against Galileo E5b, whichever of E5b and B2b is the clock reference of the moment.
B2I itself is the reference only if nothing else is received.

## Live

One HackRF receives the whole E5b band (10 MS/s) with the reading process of its own that the
band has already. The choice *E5b + B2b* is kept: the third system costs search time.

Gaps are found on E5b and B2b; live, the time marks of B2I are checked as well. A recording with
B2I alone cannot be searched for gaps.
