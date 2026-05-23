"""Demodulators (Playbook §4).

OOK -> pulse train.
FSK -> bit string at the recovered bit clock.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ---------- OOK ----------

@dataclass
class OOKPulses:
    rises: list   # sample indices
    falls: list   # sample indices
    fs: float
    pulse_widths_us: list
    gap_widths_us: list


def ook_pulses(iq: np.ndarray, fs: float,
               smooth_us: float = 4.0,
               hi_pct: float = 0.45,
               lo_pct: float = 0.20,
               min_pulse_us: float = 3.0,
               merge_gap_us: float = 3.0) -> OOKPulses:
    """Hysteresis-thresholded pulse extraction from a magnitude envelope."""
    mag = np.abs(iq).astype(np.float32)
    win = max(2, int(smooth_us * 1e-6 * fs))
    env = np.convolve(mag, np.ones(win, dtype=np.float32) / win, mode='same')

    nf = float(np.percentile(env, 50))
    peak = float(np.percentile(env, 99.5))
    th_hi = nf + hi_pct * (peak - nf)
    th_lo = nf + lo_pct * (peak - nf)

    state = 0
    states = np.empty(len(env), dtype=np.int8)
    # vectorized hysteresis is awkward; loop is OK for ~10M samples
    for i, v in enumerate(env):
        if state == 0 and v > th_hi:
            state = 1
        elif state == 1 and v < th_lo:
            state = 0
        states[i] = state

    d = np.diff(states.astype(np.int8))
    rises = (np.where(d == 1)[0] + 1).tolist()
    falls = (np.where(d == -1)[0] + 1).tolist()
    if not rises or not falls:
        return OOKPulses([], [], fs, [], [])
    if falls[0] < rises[0]:
        falls = falls[1:]
    n = min(len(rises), len(falls))
    rises = rises[:n]
    falls = falls[:n]

    # Drop runt pulses
    min_pw = int(min_pulse_us * 1e-6 * fs)
    keep = [(r, f) for r, f in zip(rises, falls) if (f - r) >= min_pw]
    if not keep:
        return OOKPulses([], [], fs, [], [])
    rises = [r for r, _ in keep]
    falls = [f for _, f in keep]

    # Merge pulses with very short interior gaps
    merge_n = int(merge_gap_us * 1e-6 * fs)
    mr = [rises[0]]
    mf = [falls[0]]
    for i in range(1, len(rises)):
        if rises[i] - mf[-1] < merge_n:
            mf[-1] = falls[i]
        else:
            mr.append(rises[i])
            mf.append(falls[i])

    pulse_widths = [(f - r) * 1e6 / fs for r, f in zip(mr, mf)]
    gap_widths = [(mr[i + 1] - mf[i]) * 1e6 / fs for i in range(len(mr) - 1)]
    return OOKPulses(rises=mr, falls=mf, fs=fs,
                     pulse_widths_us=pulse_widths,
                     gap_widths_us=gap_widths)


# ---------- FSK ----------

@dataclass
class FSKResult:
    bits: str                       # MSB-first as-transmitted
    bit_period_samples: int
    bit_rate_bps: float
    mark_hz: float
    space_hz: float
    threshold_hz: float
    phase_offset: int
    confidence: float


def fsk_demod(iq: np.ndarray, fs: float,
              bit_period_samples: Optional[int] = None,
              lp_taps: int = 4) -> FSKResult:
    """Demodulate FSK to a bit string.

    bit_period_samples: if None, estimated from inst-freq transitions.
    """
    # Soft LP on I and Q
    k = np.ones(lp_taps, dtype=np.float32) / lp_taps
    iqf = (np.convolve(iq.real, k, mode='same')
           + 1j * np.convolve(iq.imag, k, mode='same'))
    mag = np.abs(iqf)

    d = iqf[1:] * np.conj(iqf[:-1])
    ifreq = np.angle(d) * fs / (2 * np.pi)

    # Estimate FSK tones from strong samples
    strong_mask = mag[:-1] > np.percentile(mag, 60)
    strong = ifreq[strong_mask]
    strong = strong[np.abs(strong) < fs / 4]
    if len(strong) < 100:
        return FSKResult("", 0, 0.0, 0, 0, 0, 0, 0.0)

    # 2-cluster k-means
    c0, c1 = float(np.percentile(strong, 25)), float(np.percentile(strong, 75))
    for _ in range(40):
        mid = (c0 + c1) / 2
        below = strong[strong < mid]
        above = strong[strong >= mid]
        if len(below) == 0 or len(above) == 0:
            break
        nc0, nc1 = float(below.mean()), float(above.mean())
        if abs(nc0 - c0) < 5 and abs(nc1 - c1) < 5:
            c0, c1 = nc0, nc1
            break
        c0, c1 = nc0, nc1
    threshold = (c0 + c1) / 2

    # Estimate bit period if needed.
    if bit_period_samples is None:
        # Use autocorrelation of the sign of (ifreq - threshold) during strong
        # samples. The first non-zero peak (after lag 0) is at the bit period.
        sign = np.where(ifreq > threshold, 1.0, -1.0)
        sign[~strong_mask[:len(sign)]] = 0.0
        # Down-sample by 2 to speed up the autocorrelation while preserving
        # the bit period (we want resolution of a few hundred kbps max anyway)
        x = sign[::1]
        # Compute autocorrelation up to max lag = fs / 1000 (i.e. 1 kbps floor)
        max_lag = min(int(fs / 1000), len(x) // 4, 4000)
        # FFT-based autocorr for speed
        n_fft = 1
        while n_fft < 2 * max_lag:
            n_fft *= 2
        # Window the signal so the autocorr peaks are clean
        X = np.fft.rfft(x[:n_fft] if len(x) >= n_fft else x, n=n_fft)
        ac = np.fft.irfft(X * np.conj(X), n=n_fft)[:max_lag]
        # Look for the first prominent peak after lag ~4 samples
        ac[:4] = 0
        # Smooth slightly so we don't pick a noise spike
        if max_lag > 8:
            ac = np.convolve(ac, np.ones(3) / 3, mode='same')
        peak_lag = int(np.argmax(ac))
        # Sanity: clamp to [4, fs/1000]
        bit_period_samples = max(4, min(peak_lag, int(fs / 1000)))

    bit_period_samples = max(4, int(bit_period_samples))

    # Find signal-on region
    strong_idx = np.where(mag > np.percentile(mag, 30))[0]
    if len(strong_idx) == 0:
        return FSKResult("", bit_period_samples,
                         fs / bit_period_samples, c1, c0, threshold, 0, 0.0)
    first, last = int(strong_idx[0]), int(strong_idx[-1])

    # Try each phase offset, pick the one with highest mean confidence
    best_bits, best_off, best_score = "", 0, -1.0
    for off in range(bit_period_samples):
        idxs = np.arange(first + off, last - bit_period_samples, bit_period_samples)
        if len(idxs) < 10:
            continue
        avgs = np.array([ifreq[ix:ix + bit_period_samples].mean() for ix in idxs])
        bits = "".join("1" if a > threshold else "0" for a in avgs)
        conf = float(np.mean(np.abs(avgs - threshold)))
        if conf > best_score:
            best_score = conf
            best_off = off
            best_bits = bits

    return FSKResult(
        bits=best_bits,
        bit_period_samples=bit_period_samples,
        bit_rate_bps=fs / bit_period_samples,
        mark_hz=float(c1),
        space_hz=float(c0),
        threshold_hz=float(threshold),
        phase_offset=best_off,
        confidence=float(best_score),
    )
