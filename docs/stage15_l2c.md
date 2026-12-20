# Stage 15 – GPS L2C

The civil GPS signal on L2 (1227.60 MHz), from the band recording to a position,
live operation and the user interface. Source: **IS-GPS-200** (signal structure,
codes, CNAV).

| Step | Content | Status |
|---|---|---|
| 1 | CM and CL codes, test signal generator | done |
| 2 | Acquisition, tracking on the CL pilot | done |
| 3 | CNAV message at 25 bit/s | done |
| 4 | Position, command line | done |
| 5 | Live operation, gap search, user interface | done |
| 6 | Real signals | **open** – everything below was tested with synthetic signals only |

Synthetic test signals are only ever written to files, never transmitted.

```bash
gnsslab record l2.bin --band l2 --duration 120       # multi-band antenna needed
gnsslab pos l2.bin --system l2c
gnsslab live --system l2c
gnsslab synth test.bin --l2c --locator JN58 --duration 60 --count 6
```

In the user interface: system *L2 band: GPS L2C* in tabs 2 to 6. Satellites are
shown as G07 L2C. Only satellites of Block IIR-M and later send this signal, so
fewer are found than on L1.

## Signal (`l2c.py`)

Two codes of 511.5 kchip/s take turns chip by chip on the same carrier phase,
together 1.023 Mchip/s. 4 MS/s are enough, as on L1.

- **CM:** 10230 chips, 20 ms, carries one CNAV symbol per period.
- **CL:** 767250 chips, 1.5 s, no data – the pilot. It starts at every multiple
  of 1.5 s of GPS time.

Both come from one 27-stage register, short-cycled with an initial state per
satellite. The test compares the states at the end of both codes with the
table for PRN 1 and 2. That the CM chip comes first is taken from the
specification and is also built into the test generator; only a real signal can
confirm it independently.

## Search

CM is 20 ms long, so one coherent block has 20 ms and the Doppler step is
25 Hz. A symbol change inside a block can cancel it; at least five blocks
(100 ms) are added. The signal is brought to 2.048 MS/s first.

The detection threshold depends on the number of blocks: the power of five
blocks scatters far more than that of 100. It is set for about one false
detection in a thousand full searches.

A search of all 32 PRNs in the live receiver takes about 13 s (100 ms of
signal) or 26 s (200 ms). Once a position has given the receiver's frequency
offset, the Doppler range shrinks and 200 ms take about 15 s.

## Tracking (`l2ctracking.py`)

The GPS tracking in steps of 1 ms, with another piece of the code in every
step. The search already gives the start of the 20-ms period and with it the
symbol start.

CL can be at 75 positions. All of them are correlated in the first 200 ms and
the right one is taken; after that code and carrier follow CL, 20 ms coherently.
Synthetic, 33 dB-Hz for CM and CL together: CL found at once, all symbols
right, steady lock. Without the pilot the same satellite slips by half cycles
and no message is decoded.

## Message (`cnav.py`)

The CNAV of GPS L5 (types 10, 11 and 30 and the same orbit), but at half the
speed: a message lasts 12 s instead of 6. The ephemeris needs three messages
(36 to 60 s). Clock: −T_GD + ISC_L2C. The L2 health bit decides about the use.

## Live

4 MS/s, with the HackRF read by a process of its own from the start. A data gap
is noticed by the common shift of the codes, modulo 20 ms.

**Time after a gap.** Waiting for the next message would take 12 to 24 s.
The CL code gives the time at once, but for multiples of 1.5 s; those follow
from the last position. At least two satellites must show the same shift to
0.1 ms, otherwise the message is awaited. A decoded message always replaces the
calculated time.

Replay of a synthetic recording in real time, 6 satellites, 5.5 ms cut out at
70 s: first position after 63 s, gap noticed within half a second, all
satellites back 0.2 s later, position again 1 s after the gap, compute load
below 40 % of one core.

`gnsslab gaps FILE --band l2c` finds the same gap with its length (5.500 ms). Its
moment is known to 20 ms only, its length modulo 20 ms.

## Limits

- No real signal has been processed yet: the order of CM and CL, the CNAV of real
  satellites and the live run with the HackRF are unverified.
- No joint position of L1 and L2C (one HackRF receives one band at a time), and
  therefore no ionosphere-free combination.
- L2P(Y) and the M code on the same carrier are not civil signals and not used.
