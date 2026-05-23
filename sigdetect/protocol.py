"""Protocol identification by frequency / modulation / sync (Playbook §8)."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ProtocolCandidate:
    name: str
    confidence: float
    notes: List[str] = field(default_factory=list)


# Reference catalog. Tuples: (freq range Hz, modulation, bitrate range bps,
# sync hex if known, candidate name, default confidence).
CATALOG = [
    # (freq_lo, freq_hi, mod, br_lo, br_hi, sync, name)
    (314_000_000, 317_000_000, "OOK", 0,     20_000, None, "315 MHz car RKE / TPMS / garage opener (OOK)"),
    (314_000_000, 317_000_000, "FSK", 9_000, 21_000, None, "315 MHz TPMS (FSK)"),
    (390_000_000, 391_000_000, "OOK", 0,    40_000, None, "Liftmaster Security+ 2.0 (390 MHz)"),
    (418_000_000, 434_500_000, "OOK", 0,    10_000, None, "433.92 MHz remote / weather (OOK PDM or PWM)"),
    (433_000_000, 434_500_000, "FSK", 0,    50_000, None, "433.92 MHz FSK (less common; some weather)"),
    (868_000_000, 870_000_000, "FSK", 9_000,  500_000, "F0",  "Z-Wave EU (868.42 / 869.85)"),
    (868_000_000, 870_000_000, "FSK", 100_000, 150_000, None, "EnOcean / wM-Bus (868 MHz)"),
    (902_000_000, 916_500_000, "FSK", 9_000, 500_000, "F0",  "Z-Wave US (Ch1 908.40 R2, Ch2 908.42 R3)"),
    (916_000_000, 920_000_000, "FSK", 50_000, 200_000, None, "Z-Wave Long Range US"),
    (902_000_000, 928_000_000, "LoRa", 0, 0, None, "LoRa US 902-928"),
    (902_000_000, 928_000_000, "FSK", 20_000, 250_000, None, "802.15.4 SUN / Zigbee NA"),
]


def identify_protocol(freq_hz: Optional[float],
                      modulation: str,
                      bit_rate_bps: Optional[float] = None,
                      sync_hex: Optional[str] = None,
                      preamble_pattern: Optional[str] = None) -> List[ProtocolCandidate]:
    """Return ranked protocol guesses."""
    out: List[ProtocolCandidate] = []
    if freq_hz is None:
        return [ProtocolCandidate("unknown (no frequency provided)", 0.1,
                                  ["Provide center_freq_hz for protocol matching"])]
    for (lo, hi, mod, br_lo, br_hi, sync, name) in CATALOG:
        if not (lo <= freq_hz <= hi):
            continue
        if mod != modulation and not (mod == "FSK" and modulation == "PSK"):
            continue
        conf = 0.5
        notes = [f"frequency {freq_hz/1e6:.3f} MHz in protocol band "
                 f"[{lo/1e6:.2f}, {hi/1e6:.2f}]"]
        if bit_rate_bps is not None and br_hi > 0:
            if br_lo <= bit_rate_bps <= br_hi:
                conf += 0.2
                notes.append(f"bit-rate {bit_rate_bps/1000:.1f} kbps in "
                             f"protocol range [{br_lo/1000:.0f}, {br_hi/1000:.0f}]")
            else:
                conf -= 0.1
                notes.append(f"bit-rate {bit_rate_bps/1000:.1f} kbps outside "
                             f"protocol range")
        if sync and sync_hex:
            if sync.lower() == sync_hex.lower():
                conf += 0.3
                notes.append(f"sync byte 0x{sync_hex} matches expected 0x{sync}")
            else:
                conf -= 0.1
                notes.append(f"sync byte 0x{sync_hex} differs from expected 0x{sync}")
        if preamble_pattern and preamble_pattern.startswith(("01010101", "10101010")):
            conf += 0.05
            notes.append("preamble is standard 0x55 / 0xAA alternating pattern")
        out.append(ProtocolCandidate(name, max(0.0, min(1.0, conf)), notes))

    out.sort(key=lambda c: -c.confidence)
    if not out:
        out = [ProtocolCandidate(
            f"no match in catalog for {freq_hz/1e6:.3f} MHz / {modulation}",
            0.0, ["Consider broadening modulation hypothesis or "
                  "checking band-plan databases"])]
    return out
