# Stage 17 – Galileo E6 and the High Accuracy Service (HAS)

Galileo's third frequency (1278.75 MHz) carries the open components E6-B and
E6-C. E6-B transmits the **High Accuracy Service**: free corrections for the
orbits, clocks and signal biases of Galileo and GPS satellites, the basis of
Precise Point Positioning (PPP).

| Step | Content | Status |
|---|---|---|
| 1 | E6-B/C codes, test signal generator | done |
| 2 | Acquisition, tracking on the E6-C pilot | done (synthetic) |
| 3 | C/NAV pages: sync, Viterbi, CRC, HAS page header | done (checked against the ICD example) |
| 4 | HAS messages: Reed-Solomon RS(255,32) from the pages of several satellites; message type 1 (mask, orbit, clock, biases) | done (checked against the ICD example) |
| 5 | Command line `gnsslab has` | done |
| 6 | Real signals: recording with the SPK6618H | done (21 December 2026): 6 satellites, every page valid, HAS messages decoded |
| 7 | Live operation with its own reading process (HAS for the first HackRF's position), user interface | done: live run 21 December 2026, 10 min, nothing dropped; GUI checked by replay |
| 8 | Applying the corrections in a position (orbit, clock, code biases) | done; real check 21 December 2026 with two HackRFs (E6 + L1/E1 at the same time), see below |

Synthetic test signals are only ever written to files, never transmitted.

```bash
gnsslab record e6.bin --band e6 --duration 120      # multi-band antenna (SPK6618H: 1150–1300 MHz)
gnsslab record e6.bin --band e6 --serial 2e517453   # with two HackRFs: which one (end of its serial)
gnsslab has e6.bin                                  # sample rate and centre from e6.bin.rec.json
gnsslab has e6.bin --json has.json                  # pages and messages, with the corrections
```

## Sources and licence

- **Galileo E6-B/C Codes Technical Note**, issue 1, January 2019, European
  Union (European GNSS Service Centre). Primary codes of E6-B and E6-C (memory
  codes, annex A.3/A.4), secondary codes of E6-C (table 2), assignment to the
  satellites (section 2.5).
- **Galileo HAS SIS ICD**, issue 1.0, May 2022, European Union. C/NAV page,
  HAS page header, message type 1, Reed-Solomon coding, example in annex C.

The codes are in `gnsslab/e6codes.py`, reproduced unchanged as hexadecimal
strings with the source named. The European Union permits their use in
software that makes use of HAS on E6-B/C (Authorisation in annex B of the
Technical Note; worldwide, royalty-free, under its terms and conditions;
storage with the source acknowledged). GNSS-Lab is not developed, used,
approved or endorsed by the European Union. The ICDs themselves are not part
of the repository: they are available from the
[GSC](https://www.gsc-europa.eu/). The Reed-Solomon generator matrix is
computed from the generator polynomial, not copied.

All 100 primary codes were compared character by character with those of
GNSS-SDR (CTTC), which also takes them from the Technical Note: identical.

## Signal (`e6.py`, `e6codes.py`)

| | E6-B | E6-C |
|---|---|---|
| Content | C/NAV, 1000 symbols/s | pilot, no data |
| Primary code | 5115 chips, 1 ms, memory code | 5115 chips, 1 ms, memory code |
| Secondary code | none | CS100n, 100 chips, 100 ms |
| Chip rate | 5.115 Mchip/s, BPSK(5) | 5.115 Mchip/s, BPSK(5) |

Satellite n uses code n of both components and secondary code CS100n. B and C
lie on the same carrier phase with opposite sign: s = (e_B − e_C)/√2 (as E1;
the encrypted E6-A of the PRS is not used). The Technical Note warns that E6-C
may be encrypted in future; the channel then follows E6-B alone.

The band recording: 12 MS/s at 1278.75 MHz, filter 10 MHz – the main lobe of
±5.115 MHz fits (`gnsslab bands`).

The checks: every code is balanced (2557 or 2558 ones), the 100 codes are
different, the side peaks of the autocorrelation stay below 5 % and the
cross-correlation below 6.2 % of the main peak.

## Search and tracking (`e6tracking.py`)

The search sums E6-B and E6-C over 20 blocks of 1 ms. A C/NAV symbol lasts
exactly one code period and E6-B has no secondary code – as BeiDou B2b, there
is no bit boundary to find. From the start the 100-chip secondary code of the
pilot is looked for; once found (synthetic: after 0.2 s) the loops follow the
pilot with 20 ms of coherent integration.

## C/NAV page (`has.py`)

One page per second; it begins at a whole second of Galileo System Time (GST):

| Sync | Reserved | HAS page | CRC | Tail |
|---|---|---|---|---|
| 16 symbols | 14 bits | 448 bits | 24 bits | 6 bits |

The 492 bits are encoded as I/NAV (rate ½, K = 7, G2 inverted) and interleaved
in 123 columns × 8 rows. The sync "1011011101110000" is found from the sum of
its correlation over all seconds; with only a few seconds the random data can
match almost as well, so the four best positions are checked by the CRC of a
whole page. The CRC-24Q covers reserved field and HAS page (462 bits).

**Time.** C/NAV carries no time of week. But every page starts at a whole GST
second: with the computer clock (or the start time of a recording) good to
half a second, this gives the transmit time of every code period. That is
what a later E6 position will use – the ephemerides come from I/NAV (E1 or E5b)
or the ephemeris cache.

## HAS messages

HAS page = header (HAS status 2 bits, message type 2, message ID 5, size 5,
page ID 8) + 53 octets. Dummy pages (header AF3BC3) are dropped.

A message of k ≤ 32 pages is encoded column by column with a systematic
Reed-Solomon code RS(255, 32) over GF(256) (p(α) = α⁸ + α⁴ + α³ + α² + 1). The
satellites send different encoded pages of the same message, so **any k
different pages – from any satellites – give the message back**: a k × k
linear system over GF(256) (Gauss–Jordan). With three satellites a message of
two pages arrives within a second.

**Message type 1** (`parse_mt1`): time of hour, six flags, mask ID, IOD set ID,
then the blocks the flags announce:

| Block | Content | Resolution |
|---|---|---|
| Mask | per GNSS (GPS, Galileo): satellites (40 bits), signals (16 bits), optional cell mask, navigation message (I/NAV, LNAV) | – |
| Orbit | per satellite: IODref (Galileo 10 bits, GPS 8), radial, in-track, cross-track | 2.5 mm, 8 mm, 8 mm |
| Clock full set | multiplier per GNSS, correction per satellite (or "do not use") | 2.5 mm |
| Clock subset | the same for some satellites | 2.5 mm |
| Code biases | per satellite and signal | 2 cm |
| Phase biases | per satellite and signal, discontinuity counter | 0.01 cycles |

Messages without their own mask (e.g. clocks every 10 s) use the mask of the
same mask ID from an earlier message; until it has arrived they are reported
as "mask n not received yet". The reference time of a message is the time of
hour in the current GST hour, or in the hour before if it lies ahead
(section 7.7).

## Checks against the ICD

Annex C of the HAS ICD gives a C/NAV page in hex and the 15 encoded pages of a
message with its decoded content:

- CRC of the page valid; header HASS 0 (test), MT 1, MID 15, MS 15, PID 55.
- Reed-Solomon: the 15 pages give the 795 octets of the published message;
  encoding it again gives the same 15 pages; any other 15 of the 255 pages give
  it too; 14 are not enough.
- Message type 1 of that message: masks for 31 GPS and 22 Galileo satellites;
  Galileo signals E1-C, E5a-Q, E5b-Q, E6-C; orbit corrections of 46 satellites
  (decimetres, in-track up to 3 m); code biases of a few metres; no phase
  biases. The reading ends exactly where the padding "0101…" begins.

Synthetic signals (`tests/test_e6.py`): three satellites, 12 MS/s, 46 dB-Hz –
all found, pilot after 0.2 s, every C/NAV page with a valid CRC, the page
starts on the whole second, a type-1 message (mask, orbit, clock, code
biases) completed from the pages of all three every second.

## First real signals (21 December 2026)

Recording with the SparkFun SPK6618H at the window (indoors, 2 m H155 cable),
HackRF One, 120 s at 12 MS/s, LNA 24 dB, VGA 30 dB, antenna power on; level
−24 dBFS, no overrun. `gnsslab has` on the whole recording:

| | |
|---|---|
| Found | E02, E14, E15, E27, E30, E34 (search 34–45 dB-Hz) |
| Tracked | all six for 120 s without loss, 32–43 dB-Hz; pilot found after 0.2 s, except E14 (followed on E6-B alone) |
| C/NAV pages | 714, **no CRC error** |
| HAS pages | from E02, E15 and E30 (321); E14, E27 and E34 send dummy pages only (392 in all) |
| Messages | 15 different, 40 received again; status "operational" |
| Clock corrections | every 10 s, 2 pages, 49 satellites, RMS 0.54 m |
| Mask, orbit, code biases | every 50 s, 11 pages, from the pages of three satellites |
| Mask | 25 GPS and 24 Galileo satellites |
| Orbit corrections | 49 satellites, RMS radial 0.20 m, in-track 0.84 m, cross-track 0.46 m |
| Code biases | 167 values; no phase biases |

The times fit: the recording started at 19:05:00 UTC; GST is 18 s ahead of
UTC, and the clock message of TOH 327 s (minute 5, second 27 of the hour)
arrived 9 s after the start. So the codes, the sign of the pilot, the C/NAV
coding and the Reed-Solomon decoding are confirmed with real satellites.

**E14 sends no E6-C pilot.** Correlated separately with E6-B and E6-C (200 ms
at 0, 60 and 150 s of the second recording, power above the noise of a
shifted code): E15, E27 and E30 have both components equally strong (within
0.3 dB, as the ICD's equal split says), E14 only E6-B (+1.5 to +2.9 dB) and
nothing on E6-C (below −11 dB, i.e. noise). The tracker therefore follows E14
on E6-B alone, as it does. E14 (in the eccentric orbit of the 2014 launch) is
flagged out of service in its I/NAV and sent dummy pages only on E6 in the
recordings of 19:05 and 19:44 UTC; in the GUI live test at 21:50 UTC it sent
HAS pages as well (messages "from E13 E14 E27 E30").

## Applying the corrections (`has.HasCorrections`, `gnsslab pos --has`)

```bash
gnsslab has e6.bin --json e6has.json          # E6 recording (HackRF A)
gnsslab pos l1.bin --has e6has.json           # recording made at the same time (HackRF B)
```

`HasCorrections` keeps the latest orbit, clock and code bias of every
satellite with its reference time: TOH in the hour of reception, the hour
before if TOH lies ahead (section 5.2.1). The start time of the E6 recording
comes from NAME.rec.json (UTC + 18 s = GPS/GST). A satellite is corrected
only when (section 7):

- an orbit and a clock of the **same IOD set** are there,
- the orbit's **IODref** equals the ephemeris in use (Galileo IODnav, GPS IODE),
- both are still **valid** (validity interval of the message, ±5 s allowance),
- the clock is not "do not use" (4095), and
- a **code bias** exists for the tracked signal (GPS L1 C/A, Galileo E1-C or E5b-Q).

Otherwise the satellite keeps its broadcast model; `pos` reports how often
each rule refused it. A measurement at time t uses the corrections received
by then, not the latest of the file. For a corrected satellite (equations 18–24):

- **orbit**: broadcast position + radial/in-track/cross-track correction,
  turned into ECEF with the satellite velocity;
- **clock**: broadcast polynomial without T_GD/BGD and without the Kepler
  relativity term, + the relativity term −2·x·v/c², + δC/c;
- **code bias** added to the measured pseudorange in place of T_GD/BGD.

Checked with synthetic data: without orbit and clock correction and with a
code bias of −c·T_GD the model equals the broadcast one (< 2 cm); 1 m radial
moves the satellite 1 m away from the Earth's centre; 3 m clock correction
adds 3 m; each refusal rule fires. The corrections of the real recording load
(49 orbits, 49 clocks, code biases for L1 C/A, L2, E1-C, E5a-Q, E5b-Q, E6-C)
with reference times that fit the time of reception.

**Common part per system.** The ICD warns of a common offset of the HAS GPS
clocks (section 7.3), and the code biases differ from T_GD/BGD by a common
part too. When the GPS–Galileo bias cannot be estimated (too few satellites;
it is then held at its value for the broadcast clocks), such a common part
moves the position: in the real check below by 11 m. So for every epoch the
mean change of the modelled pseudorange per system is taken out
(`HasCorrections.set_datum`); the receiver clock and the inter-system bias
keep their meaning, and only the differences between the satellites of a
system act. Where the bias is estimated, this changes nothing.

### Real check (21 December 2026)

Two HackRFs at the same time, 180 s, indoors at the window: HackRF A with the
SPK6618H on E6, HackRF B on L1/E1. E6: E14, E15, E27, E30 tracked, 715 C/NAV
pages without a CRC error, 22 HAS messages. L1/E1: only five satellites (G02,
G08, G16, E15, E30; PDOP 6.8), so the GPS–Galileo bias is not estimated.

Change of the modelled pseudorange by HAS (mean over 60 s):

| | G02 | G08 | G16 | E15 | E30 |
|---|---|---|---|---|---|
| orbit along the line of sight [m] | −0.07 | +0.01 | −0.11 | −0.09 | −0.23 |
| clock correction δC [m] | −1.26 | −0.75 | −1.45 | +0.09 | −0.04 |
| whole change [m] | +2.07 | +2.14 | +2.34 | +0.23 | +0.57 |

GPS changes by about 2.2 m in common, Galileo by about 0.4 m; between the
satellites of a system only by 0.3 m. Positions without and with HAS (170
epochs from the first clock correction on):

| | without HAS | with HAS, common part not taken out | with HAS |
|---|---|---|---|
| single epochs: shift of the mean E/N/U [m] | – | +5.1 / +5.4 / −9.1 | +0.65 / +0.16 / −0.40 |
| single epochs: scatter E/N/U [m] | 4.9 / 3.4 / 6.5 | 5.0 / 3.6 / 6.3 | 4.9 / 3.5 / 6.4 |
| Kalman filter: shift of the mean E/N/U [m] | – | +6.2 / +6.2 / −9.9 | +0.87 / +0.31 / −0.47 |
| Kalman filter: scatter E/N/U [m] | 4.6 / 3.6 / 7.6 | 4.1 / 3.0 / 6.9 | 4.5 / 3.5 / 7.6 |

The corrections move the position by less than a metre, as decimetre
corrections should with this geometry. The scatter does not change: indoors
with five satellites the noise and multipath of the code measurements
(several metres) dominate, not the orbit and clock errors. Whether HAS makes
the position more *accurate* cannot be told without a surveyed reference
point. That needs a free sky, more satellites and a known point.

**Which measurements HAS can correct.** HAS corrects one broadcast message
per system (ICD table 21, "Navigation Message index"): Galileo **I/NAV** and
GPS **LNAV** – nothing else is defined. So GNSS-Lab corrects GPS L1 C/A,
Galileo E1 and Galileo E5b (I/NAV on E5b-I). Not corrected:

- **GPS L5 and L2C** use the CNAV orbit and clock, which HAS does not refer to.
  The code biases for L2C (L2 CL) are in the messages, but they belong to the
  LNAV clock: a corrected L2C measurement needs the LNAV ephemeris of the same
  satellite (from L1, with IODE = IODref) in place of CNAV.
- **Galileo E5a** uses F/NAV, whose clock refers to E1/E5a, not to E1/E5b like
  I/NAV. The same IODnav does not make the clocks equal; a corrected E5a
  measurement needs the I/NAV clock with the E5a-Q code bias.

Both would mean taking the ephemeris of another signal (from the L1/E1 band
or the cache) into a band of its own – possible, but only worth it when that
band is used for positions together with HAS; not built.

## Live: HAS from the second HackRF (`gnsslab live --second-system e6`)

```bash
gnsslab live --system both --serial 2f566163 \
             --second-system e6 --second-serial 2e517453     # B with the SPK6618H on E6
```

The second HackRF receives E6 with its own reading process (as every band),
tracks the satellites, collects the C/NAV pages of the newest 5 s every 2 s
and completes the HAS messages; the first HackRF's position uses them from
the first clock correction on ("HAS corrections in use"). B makes no
position of its own. Receive time of a message: the computer clock of the
stream start – seconds are enough to resolve the hour of TOH and to order
the corrections.

**Sample rate.** At 12 MS/s B's load next to the L1 receiver exceeded one
process (replay: behind real time after 50 s). The HAS pages need no precise
ranging: at 6 MS/s with a 5-MHz filter the real recording (60 s, made 6 MS/s
from the 12 MS/s file) decoded every page, C/N0 within 1 dB. Live E6 thus
runs at 6 MS/s (`--second-fs 12e6` for the full band). The conversion of the
raw bytes was made cheaper as well (one float32 conversion whose pairs are the
complex numbers): 3.6 s instead of 37 s per 90 s of signal of both HackRFs.

**Replay of the two recordings of 21 December 2026** (L1 on A, E6 on B,
6 MS/s copy, real time, 175 s): B finds E14, E15, E27, E30, the first HAS
message after 10 s, then a clock message every 10 s (18 in all); A's first
position at 43 s uses HAS at once. The replay reads both files in threads
of the same process; it fell behind real time from 114 s on (A and B
together about 120 % of one process). Live, the HackRFs are read in
processes of their own – whether the load holds there shows the live run.

**Live run (21 December 2026, 21:28 local time, 10 min).** HackRF …2f566163 on
L1/E1 (position), HackRF …2e517453 with the SPK6618H on E6, indoors at the
window, receive only:

| | |
|---|---|
| Real time | 600 s, **0.0 s dropped**, load 27–38 % of one core (32 % on average) |
| E6 | E14, E15, E27, E30 found after 1.4 s, all held for 10 min at 41–44 dB-Hz |
| HAS | 72 messages; first position after 50 s with HAS at once (53 clocks, 55 orbits) |
| Position | 550 solutions, GPS L1 + Galileo E1 (G01, G02, G08, E13, E15, E27, E30; PDOP 5.5–17), spread of the last 30 solutions E/N/U 1.5 / 1.1 / 1.5 m |
| OSNMA | 111 tags ok, E13, E15, E27, E30 authenticated |

The guard reported "suspicious" for a line in the L1 spectrum at −800 to
−845 kHz (10–13 dB). It shows in the L1 recording of the same evening as well
(HackRF …2f566163, the other HackRF on E6) and is a finding of its own, not
of HAS. The end of the run now reports the E6 receiver ("Second HackRF:
Galileo E6, HAS – … messages, applied to … measurements") instead of "not
tied", which belongs to two HackRFs that both measure.

**User interface.** Tab *Live*, row of the second HackRF: the systems list
ends with "E6 band: Galileo HAS corrections" (only there; the step tabs keep
their list). The E6 channels show as "E15 E6 (B)"; a satellite whose position
uses HAS shows "HAS" in the OSNMA/EGNOS column ("OSNMA + HAS" for Galileo, tip
with the explanation); the text below the table has a line "HAS (E6): …
messages, … clocks, … orbits · corrected: …". Checked by replaying the two
recordings of 21 December in the GUI: after the first position all seven
satellites of the position were marked, E14 (out of service) not.

**Live in the GUI** (21 December 2026, 21:50 UTC, 150 s, both HackRFs, tab
*Live* in front): B found six E6 satellites after 1.9 s, the first HAS
messages came after 8 s, the first position after 15 s used HAS at once;
at the end 18 messages, seven satellites of the position marked "HAS"
("authenticated + HAS" for Galileo), E14 "out of service"; load 31 %,
nothing dropped; stopped in 0.1 s. The status line now says "second
HackRF: E6, … HAS messages, … satellites corrected" instead of waiting for
a tie, which E6 does not need. (The table and the text are drawn only while
tab *Live* is in front – to save computing time; a first test with another
tab in front therefore showed an empty table.)

## Not yet

- **The gain of HAS.** It needs a free sky, more satellites and a surveyed
  reference point; indoors at the window the code noise hides it.
- **The L1 spectrum line at −800 to −845 kHz** (10–13 dB, guard "suspicious" in
  the live run). Not caused by the second HackRF: two L1 recordings of 30 s
  with HackRF …2f566163 right after the run (21 December, 22:21), one alone
  and one while …2e517453 received E6, have the same spectrum within 0.3 dB;
  the line was not there in either (highest bin −783 kHz, 7.5 dB, as
  elsewhere in the band). It comes and goes; its source is open.
- **E6 position** from the page starts and the ephemeris cache.
