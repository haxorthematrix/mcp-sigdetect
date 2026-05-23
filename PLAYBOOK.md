# SDR Signal Analysis Playbook

A practical, iterative methodology for analyzing unknown RF captures
(IQ recordings from HackRF, RTL-SDR, LimeSDR, etc.) to recover the
modulation, encoding, framing, and per-packet hex payload.

This document is both a human reference and the specification that the
`mcp-sigdetect` MCP server implements.

---

## 0. Operating Principles

1. **Coarse → fine.** Always characterize the whole capture before
   demodulating. Most wasted time happens when you try to demodulate
   before you know what you're looking at.
2. **Use multiple methods to confirm.** A magnitude-variance test and
   an instantaneous-frequency test should *agree* before you commit to
   an OOK-vs-FSK decision.
3. **Embrace ambiguity.** Report what you actually verified. If you
   can recover bit timing but the bytes look scrambled, say so —
   don't invent a protocol.
4. **Save intermediate artifacts.** Per-burst IQ slices, pulse trains,
   bit streams. You will re-run the next stage many times; cache the
   expensive parts.
5. **Trust the filename.** Most captures encode at least sample rate,
   format, and frequency in the filename. Always read it first.

---

## 1. Reconnaissance — Read Before You Run

### 1.1 Filename conventions

HackRF / GQRX / SDR# typically embed parameters:

| Token              | Means                                     |
|--------------------|-------------------------------------------|
| `433_92MHz`, `433M`| Center frequency 433.92 MHz               |
| `2MSps`, `2Msps`   | 2 000 000 samples/sec                     |
| `2MHz`             | Receiver bandwidth (less critical)        |
| `.cs16`, `.complex16s` | int16 I, int16 Q interleaved           |
| `.cu8`             | uint8 I, uint8 Q (RTL-SDR native)         |
| `.cf32`            | float32 I, float32 Q                      |
| `.am.s16`          | demodulated AM, real-valued int16         |

If the filename has only a numeric tag (e.g. `unknown315`,
`number2-90842`), **assume it's the frequency in compact form**:
`315` → 315 MHz, `90842` → 908.42 MHz, etc. Verify by spectrum.

### 1.2 File-size sanity

```
samples = bytes / bytes_per_sample
  cs16  : bytes / 4
  cu8   : bytes / 2
  cf32  : bytes / 8
duration_seconds = samples / sample_rate
```

If duration is wildly wrong (e.g. 50 seconds for a doorbell press),
the sample rate is wrong. Try common HackRF rates: 2, 4, 8, 10, 20 Msps.

### 1.3 ISM-band protocol cheat sheet

| Frequency      | Region | Common devices / protocols                                  |
|----------------|--------|-------------------------------------------------------------|
| 27, 49 MHz     | global | toys, baby monitors, legacy paging                          |
| 40 MHz         | global | car alarms (legacy)                                         |
| 125, 134 kHz   | global | LF RFID (not in normal SDR captures)                        |
| 13.56 MHz      | global | NFC / HF RFID                                               |
| 169 MHz        | EU     | wM-Bus (water/gas meters)                                   |
| 268, 304, 310, 315 MHz | NA | car RKE/TPMS, garage doors (OOK and FSK)             |
| 318 MHz        | NA     | older Liftmaster                                            |
| 390 MHz        | NA     | newer Liftmaster Security+ 2.0                              |
| 418, 433.42, 433.92 MHz | EU/world | Weather stations, RKE, gate remotes, doorbells     |
| 447, 467 MHz   | NA     | various                                                     |
| 868 MHz        | EU     | Z-Wave EU, KNX-RF, EnOcean, LoRa EU, Sigfox                 |
| 902–928 MHz    | NA     | FHSS ISM band                                               |
| 908.40, 908.42, 916 MHz | NA | **Z-Wave US** (Ch1=908.40 R2, Ch2=908.42 R3, Ch3=916 LR) |
| 915 MHz        | NA     | LoRa US, 802.15.4 SUN, Zigbee NA                            |
| 2.4 GHz        | global | BLE, ZigBee, Wi-Fi, proprietary                             |

These pair with predictable modulations — see §8.

---

## 2. Coarse Inspection

### 2.1 Load IQ

```python
import numpy as np
raw = np.fromfile(path, dtype=np.int16)
iq  = raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
mag = np.abs(iq)
```

### 2.2 Activity windowing

Smooth the magnitude with a long boxcar (~1 ms at the working FS) so
single bits don't trigger boundaries, then threshold:

```python
win   = int(0.001 * FS)
big   = np.convolve(mag, np.ones(win) / win, mode='same')
noise = np.median(big)
active = big > noise * 3.5      # 3-5x typical
```

Find rising/falling edges, then **merge windows that are too close**
(< 5-10 ms apart usually = same transmission with brief gaps):

```python
edges_up   = np.where(np.diff(active.astype(np.int8)) ==  1)[0]
edges_down = np.where(np.diff(active.astype(np.int8)) == -1)[0]
windows = pair_and_merge(edges_up, edges_down, min_gap_samples=10_000)
```

Filter out tiny blips (< 1 ms). What's left is your packet list.

**Lesson from the 315 MHz capture:** activity windows can be very
long (~400 ms) and contain many sub-bursts. Don't assume one window =
one packet.

---

## 3. Modulation Identification

This is the most consequential decision. Use **three independent
tests** and reconcile.

### 3.1 Test A — magnitude variance

```python
strong = mag[mag > np.percentile(mag, 80)]
ratio  = strong.std() / strong.mean()
```

| ratio        | implication                       |
|--------------|-----------------------------------|
| > 1.0        | strongly OOK (envelope swings)    |
| 0.3 – 1.0    | ambiguous; could be GFSK with mag dips, or noisy OOK |
| < 0.3        | constant envelope → FSK or PSK    |

### 3.2 Test B — burst FFT

```python
chunk = iq[burst_start : burst_start + 32768]
spec  = np.fft.fftshift(np.fft.fft(chunk * np.hanning(len(chunk))))
freqs = np.fft.fftshift(np.fft.fftfreq(len(chunk), 1/FS))
```

Look at the peaks:

| pattern                          | implication                              |
|----------------------------------|------------------------------------------|
| one sharp peak near DC           | OOK at the tuned carrier                 |
| one sharp peak offset by Δ kHz   | OOK, carrier off by Δ                    |
| two symmetric peaks ±X kHz       | DSB-SC AM, **or** 2-FSK at ±X deviation  |
| broad flat region ±BW/2          | LoRa chirp (BW = 125/250/500 kHz)        |
| comb of harmonics                | OOK pulse train (peaks at multiples of 1/PRI) |

### 3.3 Test C — instantaneous frequency histogram

```python
d = iq[1:] * np.conj(iq[:-1])
ifreq = np.angle(d) * FS / (2*np.pi)
strong_ifreq = ifreq[mag[:-1] > np.percentile(mag, 60)]
```

| histogram shape                       | implication                  |
|---------------------------------------|------------------------------|
| single sharp peak                     | OOK (or CW)                  |
| two distinct peaks                    | 2-FSK (peaks = mark, space)  |
| multiple peaks at regular spacing     | M-FSK or FHSS                |
| broad uniform spread ±BW/2            | LoRa chirp                   |
| symmetric ±X with valley at 0         | DSB-SC AM                    |

### 3.4 Test D — spectrogram (when the above conflict)

Short-FFT (128–512 samples) windows slid across one burst:

| visual                                | implication                  |
|---------------------------------------|------------------------------|
| horizontal bands on/off               | OOK                          |
| two horizontal bands alternating      | 2-FSK                        |
| diagonal lines (chirps)               | LoRa / chirped CW            |
| random hops between many tones        | FHSS                         |

### 3.5 Decision tree

```
ratio > 1.0 ─── yes ──► OOK (skip to §4.1)
   │
   no
   ▼
ifreq histogram has 2+ clear peaks ─── yes ──► FSK (§4.2)
   │
   no
   ▼
spectrogram shows diagonal chirps ──── yes ──► LoRa (§4.4)
   │
   no
   ▼
ratio < 0.3 and ifreq peak is single ─ yes ──► PSK/CW (§4.3)
   │
   no
   ▼
flag for manual inspection (URH / inspectrum)
```

---

## 4. Demodulation

### 4.1 OOK demod — pulse train

```python
env = smooth(mag, win=8)               # ~4 µs at 2 Msps
nf, pk = np.percentile(env, [50, 99.5])
th_lo, th_hi = nf + 0.20*(pk-nf), nf + 0.45*(pk-nf)
```

Apply **hysteresis** (Schmitt trigger), not a single threshold —
otherwise mid-level samples bounce.

```python
state, out = 0, np.empty(len(env), np.int8)
for i, v in enumerate(env):
    if   state == 0 and v > th_hi: state = 1
    elif state == 1 and v < th_lo: state = 0
    out[i] = state
```

Convert to pulse list, then **clean** in two passes:
1. Drop pulses shorter than ~3-5 µs (noise glitches).
2. Merge pulses separated by gaps shorter than ~3-5 µs (gaps inside a
   nominally-on pulse from short notches).

Output is a list of `(rise_sample, fall_sample)` pairs.

### 4.2 FSK demod — discriminator

Step 1 — frequency-shift to put the carrier near DC if it isn't
already. Apparent carrier = median of inst freq during signal-on.

Step 2 — low-pass to the signal bandwidth (≈ 2 × deviation + symbol
rate). A boxcar of width T_bit / 2 is a serviceable approximation:

```python
k = np.ones(NFILT) / NFILT
i_lp = np.convolve(iq.real, k, mode='same')
q_lp = np.convolve(iq.imag, k, mode='same')
filt = i_lp + 1j*q_lp
```

Step 3 — delay-1 discriminator:

```python
d = filt[1:] * np.conj(filt[:-1])
ifreq = np.angle(d) * FS / (2*np.pi)
```

Step 4 — find the two FSK tones by k-means on strong-magnitude
samples. Decision threshold = midpoint.

Step 5 — bit timing recovery: sample inst freq at the bit rate.
Try every phase offset within one bit period; pick the offset that
maximizes the mean of `|sample − threshold|`.

### 4.3 PSK demod (sketch)

For BPSK at known symbol rate: square the signal to collapse the
phase rotation, find the doubled-frequency tone, derive the symbol
clock, then differential-decode. In practice, hand off to GNU Radio
or a protocol-aware tool — pure-numpy PSK demod is brittle.

### 4.4 LoRa demod (sketch)

1. Determine BW (125/250/500 kHz) and SF (7–12) from
   capture metadata or by trial.
2. Build a reference up-chirp: `exp(j π t² · BW / T_sym)`.
3. De-chirp = multiply incoming by `conj(reference)`.
4. FFT per symbol; the bin with the peak = symbol value.
5. Strip preamble, sync, header, then apply LoRa's Hamming /
   interleaving / whitening — much easier with `gr-lora_sdr`.

---

## 5. Bit Timing Recovery

### 5.1 Estimate chip / bit period

After demodulation you have a binary sequence sampled at FS. The
chip period appears as the **median run length between transitions**:

```python
transitions = np.where(np.diff(states))[0]
chip_samples = np.median(np.diff(transitions))
chip_us = chip_samples * 1e6 / FS
```

Cross-check against the pulse-width histogram (for OOK) or the
inst-freq run-length histogram (for FSK). They should agree to
within ~10 %.

### 5.2 Confirm bit period

- For NRZ: bit period = chip period.
- For Manchester: bit period = 2 × chip period.
- For run-length-limited codes: derive bit period from preamble.

### 5.3 Bit phase recovery

For each candidate phase offset `off ∈ [0, T_bit)`:

```python
idxs = np.arange(first_strong + off, last_strong, T_bit)
bits = [decide(state_or_freq, ix, T_bit, threshold) for ix in idxs]
conf = mean(|signal - threshold|)
```

Pick the offset with highest mean confidence.

---

## 6. Encoding Decoding

This is where the chip stream becomes data bits.

### 6.1 Pulse Width Modulation (PWM)

Each bit is one pulse + one fixed-length gap. Pulse width selects the
bit:

```
0 = short pulse + gap
1 = long  pulse + gap
sync = very long pulse (rare)
```

Parameters: `short_us`, `long_us`, `gap_us`. Picked by clustering the
pulse widths.

**Examples:** PT2262, EV1527, HCS300 keyfobs.

### 6.2 Pulse Distance / Interval Modulation (PDM / PIWM)

Pulses are fixed width; the **gap** after each pulse encodes the bit:

```
0 = burst + short gap
1 = burst + long  gap
sync = burst + extra-long gap
```

**Example:** the 433.92 MHz keyfob from capture #1 of this project
(short gap ≈ 500 µs, long ≈ 800 µs, sync ≈ 1200 µs, 41-bit payload).

### 6.3 Manchester encoding

Two chips per bit, transition in the middle:

| convention   | bit 0       | bit 1       |
|--------------|-------------|-------------|
| IEEE 802.3   | low → high  | high → low  |
| G.E. Thomas  | high → low  | low → high  |

Pair raw chips: `01` → one value, `10` → the other, `00` / `11` =
violation (count violations; high count means wrong chip period or
not Manchester).

**Examples:** parts of TPMS, some 433 MHz weather sensors, classic
RFID.

### 6.4 NRZ FSK

One bit per symbol period; mark = "1", space = "0" (or vice versa).
Used in modern higher-rate protocols.

**Example:** Z-Wave R3 (100 kbps), Bluetooth (1 Mbps GFSK).

### 6.5 NRZI

Bit "1" toggles state; bit "0" holds. Useful for clock recovery on
data with long same-value runs. Less common in consumer RF.

### 6.6 Differential Manchester / Differential PSK

Adjacent symbols differ by a phase delta (180° for DPSK). Doesn't
require absolute phase reference.

---

## 7. Frame & Packet Structure

### 7.1 Preamble

Look at the first 20–80 bits of every burst. A clean repeating
pattern means clock-recovery preamble. Two canonical forms:

- `0x55 0x55 0x55 …`  → `01010101 01010101 …`
- `0xAA 0xAA 0xAA …`  → `10101010 10101010 …`

If the burst starts with anything else, demod is probably off-phase
(retry phase recovery) or off-rate (retry bit period).

### 7.2 Sync word

After preamble there is a unique pattern that delimits the start of
the actual payload. Known sync words:

| Sync (hex)  | Protocol                              |
|-------------|---------------------------------------|
| `F0`        | Z-Wave R2/R3                          |
| `7E`        | HDLC / LAP-D / many serial protocols  |
| `D391`      | Wireless M-Bus                        |
| `2DD4`      | nRF24L01 default                      |
| `8000`      | Some Honeywell wireless               |
| `AA CC DD`  | TPMS Mazda / Toyota                   |

Search for the sync word in the bit stream (try MSB-first **and**
LSB-first). Bit position should be near the expected preamble length.

### 7.3 Payload structure (after sync)

Typical layout (varies wildly):

```
[ Source ID ]  [ Sequence / counter ]  [ Cmd / type ]  [ Data ]  [ CRC ]
   2-4 B           1-2 B                   1 B           N B       1-2 B
```

For unknown protocols: look at multiple captures. Bytes that **stay
constant** across packets are device IDs. Bytes that **change by 1**
each press are counters. Bytes that change unpredictably are CRC or
rolling code.

### 7.4 Repetition detection

Most simple OOK / FSK remotes repeat the same payload 5–20 times in
one transmission. Procedure:

1. Build the full bit string for the burst.
2. Find sync candidates.
3. For each pair of sync positions, check if the bits between them
   are identical → that's your packet length.
4. The most common inter-sync bit count is your payload length.

---

## 8. Protocol Identification by Frequency

Given a successful demod, use the frequency to narrow down the
protocol:

### 315 MHz (NA)
- **Car RKE (Keeloq, HCS200/300)**: OOK PWM, 24-66 bit, rolling.
- **TPMS** (Schrader, Continental, etc.): FSK or OOK, Manchester
  encoded, 64-128 bit, ~ 9.6 / 19.2 kbps.
- **Garage doors (Stanley, Linear)**: OOK PWM, 8-12 bit DIP-switch
  ID + button code.

### 433.92 MHz (EU/world)
- **Weather stations (Acurite, La Crosse, etc.)**: OOK PWM /
  Manchester, 32-64 bit.
- **Gate remotes (Came, BFT, FAAC, Nice)**: OOK PWM or PDM, 12-72
  bit, often rolling.
- **Doorbells, smart-plug controllers**: OOK PWM, short payload.

### 868 MHz / 908.42 MHz
- **Z-Wave**: GFSK, preamble `0x55`, sync `0xF0`.
  - R1 868.42 / 908.40 MHz, 9.6 kbps Manchester
  - R2 868.42 / 908.40 MHz, 40 kbps NRZ
  - R3 869.85 / 908.42 MHz, 100 kbps NRZ
  - LR 912 / 920 MHz US, 100 kbps NRZ
- **EnOcean** 868 MHz, FSK, ~125 kbps, distinctive sync.
- **wM-Bus** 868 MHz, 2-FSK, mode S/T/C, frame format.

### 915 MHz
- **LoRa**: chirp modulation, BW 125/250/500 kHz, SF 7–12.
- **802.15.4 SUN**: O-QPSK or BPSK, 50/100/200 kbps.

### 2.4 GHz
- Beyond the scope of typical SDR captures. Use a dedicated sniffer.

---

## 9. Tooling Reference

### Command-line

| Tool                      | Use case                                                |
|---------------------------|---------------------------------------------------------|
| `rtl_433 -r <file> -A`    | First pass: auto-detect OOK, get pulse-width clusters   |
| `rtl_433 -X 'm=…,s=…'`    | Flex decoder once you know parameters                   |
| `rtl_433 -F json`         | Decode against all known protocols                      |
| `multimon-ng`             | AFSK / POCSAG / FLEX (audio)                            |
| `dsd-fme`                 | DMR / NXDN / etc.                                       |
| `gr-lora_sdr`             | LoRa packets                                            |
| `inspectrum`              | Visual spectrogram + cursor measurements                |
| `urh`                     | Universal Radio Hacker — interactive protocol analysis  |
| `gnuradio-companion`      | Build DSP flowgraphs                                    |

### Python building blocks

```
load_iq(path, fmt)                 → np.array complex64
activity_windows(iq, fs)           → [(s, e), …]
ook_pulses(iq, fs)                 → [(rise, fall), …]
fsk_bits(iq, fs, T_bit, threshold) → '0101110…'
decode_pwm(pulses, s_us, l_us)     → bit string
decode_pdm(pulses, s_gap, l_gap)   → bit string
decode_manchester(chips, convention) → bit string
hex_pack(bits, msb_first=True)     → hex string
```

These are exactly the tools `mcp-sigdetect` exposes (Phase 2).

---

## 10. Case Studies from This Project

### 10.1  `HackRF-…-433_92MHz-2MSps` — gate remote, OOK PDM

- Activity: 4 long bursts (~430 ms) at 1-second intervals.
- Modulation: OOK (mag std/mean ≈ 1.4); carrier offset −13 kHz.
- Encoding: PDM. Each bit = ~150 µs ON burst + variable OFF gap.
  - 500 µs → "0", 800 µs → "1", 1200 µs → SYNC.
- Frame: 41-bit data block repeated 13–15× per press.
- Two unique 5-byte codes recovered, both with shared 24-bit ID
  prefix `41 90 4D` and a counter-like relationship between bytes 3
  and 4.

### 10.2  `number2-90842` — Z-Wave US at 908.42 MHz

- Activity: 42 bursts in 4 transaction clusters (9/12/9/12 packets).
- Modulation: GFSK, 100 kbps, deviation ±29 kHz (per spec; my LPF
  measured ±17 kHz).
- Protocol: **Z-Wave R3.** Confirmed by:
  - Frequency = US Z-Wave Channel 1/3.
  - Preamble = 0x55 stream.
  - Sync byte `0xF0` found in nearly every burst.
- Hex payload recovered per packet; Home-ID alignment imperfect due
  to per-burst clock drift over 1000-bit frames. For verified
  decoding, feed slices into `gr-zwave` or URH's Z-Wave preset.

### 10.3  `unknown315` — 315 MHz OOK, preamble-dominant

- 4 long bursts (270-410 ms) + 4 short tail bursts.
- Modulation: OOK (mag std/mean ≈ 1.9).
- Pulse train is a clock-recovery preamble (alternating 22 / 25 µs
  pulses, 6-8 µs gaps), interrupted by 300 µs and 900 µs framing
  gaps.
- After pulse-width classification + gap segmentation, sub-frames
  decode to all-0, all-1, or alternating patterns — **no varied
  byte sequences extractable.**
- Most likely interpretation: a beacon / proximity device sending
  only its preamble, or a payload modulated by a sub-carrier the
  envelope detector can't see.

**Lesson:** when every analysis says "preamble," report it that way
and stop. Don't invent data.

---

## 11. Gotchas & Lessons Learned

| Symptom                                                  | Likely cause / fix                                                                 |
|----------------------------------------------------------|-------------------------------------------------------------------------------------|
| `Pulses look bimodal but decode to random bits`          | Pulse-width split level wrong, or it's really PDM not PWM                          |
| `Same payload but Home-ID differs per packet`            | Bit-clock drift over the packet length. Use shorter packet windows or PLL recovery |
| `Two FFT peaks but inst freq is single-mode`             | Receiver bandwidth too narrow — one tone clipped                                    |
| `OOK detector finds many short OOK packages inside one transmission` | Long sub-frame gaps look like inter-packet gaps; tune `r=` parameter or aggregate manually |
| `rtl_433 reports "No clue" on a clean signal`            | Frequency offset > 50 kHz; correct with `-Y level` or pre-shift                    |
| `Preamble looks fine, payload is garbage`                | Tried MSB-first but protocol is LSB-first (Z-Wave is LSB on the wire)              |
| `Spectrum shows symmetric peaks → "must be FSK"`         | Could be OOK with frequency offset producing carrier+image; verify with discriminator |
| `Chirp signal at 433 MHz`                                | Probably not LoRa (LoRa is 868/915). Could be DECT, weather radar artifact          |

---

## 12. Workflow Checklist

For any new unknown capture, run this in order:

- [ ] Parse filename for `fs`, `freq`, format
- [ ] Load & compute basic stats
- [ ] Activity windowing → list of bursts
- [ ] Run `rtl_433 -A` first (cheap, often gets close on OOK)
- [ ] Spectrum + ifreq + spectrogram → modulation type
- [ ] Demodulate (OOK / FSK / LoRa / PSK)
- [ ] Estimate bit period via run-length analysis
- [ ] Try standard encodings (PWM, PDM, Manchester, NRZ)
- [ ] Look for preamble / sync word
- [ ] Extract payload, MSB and LSB
- [ ] Compare bursts within a transmission group to find retransmissions
- [ ] Map to protocol via frequency + sync + bitrate
- [ ] Save per-burst IQ slices for downstream tools (URH, sigrok)
- [ ] Report what was verified; flag what wasn't

That's the playbook. The `mcp-sigdetect` server (next phase)
implements each step as a callable tool.
