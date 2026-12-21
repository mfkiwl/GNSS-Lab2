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
| 6 | Real signals: recording with the SPK6618H | open |
| 7 | Live operation with its own reading process, user interface | open |
| 8 | Applying the corrections in a position (orbit, clock, code biases) | open |

Synthetic test signals are only ever written to files, never transmitted.

```bash
gnsslab record e6.bin --band e6 --duration 120      # multi-band antenna (SPK6618H: 1150–1300 MHz)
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

## Not yet

- **Real signals.** Nothing of E6 has been received yet: neither the codes nor
  the sign of the pilot nor the C/NAV page have met a real satellite. The
  next step is a recording with the SPK6618H at the window.
- **Live operation** with its own reading process, as every new band.
- **Applying HAS.** The corrections are decoded but not yet used: refined
  orbit (NTW → ECEF), clock (without the relativistic term of the broadcast
  clock, eq. 23/24), code biases in place of BGD/TGD, for Galileo E1/E5 and
  GPS L1/L2C/L5 measurements of the other bands.
- **E6 position** from the page starts and the ephemeris cache.
