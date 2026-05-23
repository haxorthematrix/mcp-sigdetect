"""Modulation identification (Playbook §3)."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModulationResult:
    modulation: str          # "OOK", "FSK", "PSK", "LoRa", "Unknown"
    confidence: float        # 0..1
    notes: list              # text findings
    mag_std_over_mean: float
    inst_freq_peaks_khz: list  # top frequency peaks in burst
    fsk_separation_hz: Optional[float]
    fsk_mark_hz: Optional[float]
    fsk_space_hz: Optional[float]
    carrier_offset_hz: Optional[float]


def _kmeans_1d(x: np.ndarray, k: int = 2, iters: int = 40):
    """Simple 1-D k-means returning sorted centers."""
    if len(x) < k:
        return None
    c = np.percentile(x, [(100 / (k + 1)) * (i + 1) for i in range(k)]).astype(float)
    for _ in range(iters):
        # assign
        d = np.abs(x[:, None] - c[None, :])
        idx = np.argmin(d, axis=1)
        nc = c.copy()
        for j in range(k):
            mask = idx == j
            if mask.any():
                nc[j] = x[mask].mean()
        if np.allclose(c, nc, atol=1.0):
            c = nc
            break
        c = nc
    return np.sort(c)


def identify_modulation(iq: np.ndarray, fs: float,
                        burst_start: int = 0,
                        burst_end: Optional[int] = None) -> ModulationResult:
    """Apply the §3 decision tree to one burst."""
    if burst_end is None:
        burst_end = len(iq)
    chunk = iq[burst_start:burst_end]
    if len(chunk) < 1024:
        return ModulationResult("Unknown", 0.0, ["burst too short"],
                                0.0, [], None, None, None, None)
    mag = np.abs(chunk)

    # Test A1: magnitude variance over signal-on samples
    strong = mag[mag > np.percentile(mag, 80)]
    if strong.mean() > 0:
        mag_ratio = float(strong.std() / strong.mean())
    else:
        mag_ratio = 0.0

    # Test A2: OOK bimodality. For OOK we expect a deep magnitude bimodal
    # distribution: many samples near 0 and many near peak.
    p10 = float(np.percentile(mag, 10))
    p90 = float(np.percentile(mag, 90))
    p50 = float(np.percentile(mag, 50))
    peak = float(np.percentile(mag, 99.5))
    if peak > 0:
        deep_off_frac = float(np.mean(mag < 0.1 * peak))   # % of samples near zero
        strong_on_frac = float(np.mean(mag > 0.5 * peak))   # % of samples near peak
        bimodal_score = deep_off_frac + strong_on_frac
    else:
        deep_off_frac = strong_on_frac = bimodal_score = 0.0

    # Test B: spectrum
    N = min(32768, len(chunk))
    spec = np.fft.fftshift(np.fft.fft(chunk[:N] * np.hanning(N)))
    freqs = np.fft.fftshift(np.fft.fftfreq(N, 1 / fs))
    psd = 20 * np.log10(np.abs(spec) + 1e-9)

    top_idx = np.argsort(psd)[-20:][::-1]
    seen = []
    top_peaks = []
    for ix in top_idx:
        f = float(freqs[ix])
        if all(abs(f - s) > 5000 for s in seen):
            seen.append(f)
            top_peaks.append({"freq_khz": round(f / 1000, 2),
                              "power_db": round(float(psd[ix]), 1)})
            if len(top_peaks) >= 5:
                break

    # Test C: instantaneous frequency histogram
    d = chunk[1:] * np.conj(chunk[:-1])
    ifreq = np.angle(d) * fs / (2 * np.pi)
    mag_thr = np.percentile(mag, 60)
    strong_ifreq = ifreq[mag[:-1] > mag_thr]
    strong_ifreq = strong_ifreq[np.abs(strong_ifreq) < fs / 4]

    fsk_centers = None
    fsk_sep = None
    if len(strong_ifreq) > 200:
        # Try k-means 2-cluster
        centers = _kmeans_1d(strong_ifreq, k=2)
        if centers is not None:
            sep = abs(centers[1] - centers[0])
            # require separation > 4 kHz to call it FSK
            if sep > 4000:
                fsk_centers = (float(centers[0]), float(centers[1]))
                fsk_sep = float(sep)

    carrier_offset = float(np.median(strong_ifreq)) if len(strong_ifreq) else 0.0
    notes = []

    # Decision tree
    # An OOK signal sits at noise floor most of the time, interrupted by
    # brief peaks. The "near-zero" fraction is the key discriminator vs
    # GFSK (which only has shallow envelope dips during symbol transitions).
    # Two flavors of OOK:
    #   (a) Low-duty-cycle PDM-style: deep_off >> 0.50, strong_on can be tiny
    #   (b) Higher-duty-cycle PWM:    both fractions moderately large
    is_ook = (deep_off_frac > 0.50 and strong_on_frac > 0.02) \
             or (deep_off_frac > 0.30 and strong_on_frac > 0.10)

    if is_ook or mag_ratio > 1.0:
        modulation = "OOK"
        confidence = min(1.0, 0.5 + 0.5 * bimodal_score)
        notes.append(f"OOK envelope: {deep_off_frac*100:.0f}% near-zero, "
                     f"{strong_on_frac*100:.0f}% near-peak (mag std/mean={mag_ratio:.2f})")
        if fsk_centers and fsk_sep and fsk_sep > 30_000:
            notes.append(f"ifreq spread {fsk_sep/1000:.1f} kHz is from OOK "
                         f"transitions / harmonics, not FSK tones")
    elif fsk_centers and fsk_sep and fsk_sep > 4000 and mag_ratio < 0.6:
        modulation = "FSK"
        confidence = min(1.0, 0.5 + fsk_sep / 100_000)
        notes.append(f"two ifreq peaks at {fsk_centers[0]/1000:.1f} / {fsk_centers[1]/1000:.1f} kHz")
        notes.append(f"deviation ±{fsk_sep/2000:.1f} kHz; envelope flat (ratio {mag_ratio:.2f})")
    elif mag_ratio < 0.3 and not fsk_centers:
        modulation = "PSK"  # or CW; report as PSK candidate
        confidence = 0.4
        notes.append(f"mag flat ({mag_ratio:.2f}) and single ifreq peak — PSK or CW")
    else:
        modulation = "Unknown"
        confidence = 0.2
        notes.append(f"ambiguous: mag ratio {mag_ratio:.2f}, "
                     f"deep_off {deep_off_frac*100:.0f}%, "
                     f"strong_on {strong_on_frac*100:.0f}%, "
                     f"ifreq sep {fsk_sep/1000 if fsk_sep else 0:.1f} kHz")

    return ModulationResult(
        modulation=modulation,
        confidence=float(confidence),
        notes=notes,
        mag_std_over_mean=mag_ratio,
        inst_freq_peaks_khz=top_peaks,
        fsk_separation_hz=fsk_sep,
        fsk_mark_hz=fsk_centers[1] if fsk_centers else None,
        fsk_space_hz=fsk_centers[0] if fsk_centers else None,
        carrier_offset_hz=carrier_offset,
    )
