"""Line-code / encoding decoders (Playbook §6)."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
from collections import Counter


# ---------- Pulse-Width Modulation ----------

@dataclass
class PWMResult:
    bits: str
    short_us: float
    long_us: float
    threshold_us: float
    notes: list


def decode_pwm(pulse_widths_us: List[float],
               gap_widths_us: List[float],
               threshold_us: Optional[float] = None) -> PWMResult:
    """Decode PWM where pulse-width selects the bit.

    If `threshold_us` is None, picks the valley between the two width modes.
    """
    if not pulse_widths_us:
        return PWMResult("", 0, 0, 0, ["no pulses"])
    arr = np.asarray(pulse_widths_us, dtype=np.float32)
    if threshold_us is None:
        # Cluster widths into 2 modes
        c0 = float(np.percentile(arr, 25))
        c1 = float(np.percentile(arr, 75))
        for _ in range(40):
            mid = (c0 + c1) / 2
            below = arr[arr < mid]
            above = arr[arr >= mid]
            if len(below) == 0 or len(above) == 0:
                break
            nc0, nc1 = float(below.mean()), float(above.mean())
            if abs(nc0 - c0) < 0.1 and abs(nc1 - c1) < 0.1:
                c0, c1 = nc0, nc1
                break
            c0, c1 = nc0, nc1
        threshold_us = (c0 + c1) / 2
    else:
        c0, c1 = threshold_us - 1, threshold_us + 1
    bits = "".join("1" if w > threshold_us else "0" for w in pulse_widths_us)
    return PWMResult(bits=bits, short_us=float(c0), long_us=float(c1),
                     threshold_us=float(threshold_us),
                     notes=[f"split at {threshold_us:.1f} us "
                            f"(modes ~{c0:.1f}/{c1:.1f})"])


# ---------- Pulse Distance Modulation ----------

@dataclass
class PDMResult:
    bits: str
    short_gap_us: float
    long_gap_us: float
    sync_gap_us: float
    sync_positions: list   # 0-indexed
    notes: list


def decode_pdm(gap_widths_us: List[float],
               short_us: float = 500.0,
               long_us: float = 800.0,
               sync_us: float = 1200.0,
               tolerance_pct: float = 0.25) -> PDMResult:
    """Decode PDM where gap-after-pulse selects the bit.

    Defaults match the 433.92 MHz keyfob in the project capture #1.
    Bins:
      [short_us±tol] → '0'
      [long_us±tol]  → '1'
      [sync_us±tol]  → 'S' (recorded but not appended to bits)
    """
    bits = []
    sync_pos = []
    for i, g in enumerate(gap_widths_us):
        if g < short_us * (1 - tolerance_pct):
            continue  # too short, intra-burst gap
        if abs(g - short_us) < short_us * tolerance_pct:
            bits.append("0")
        elif abs(g - long_us) < long_us * tolerance_pct:
            bits.append("1")
        elif abs(g - sync_us) < sync_us * tolerance_pct:
            sync_pos.append(len(bits))
            bits.append("S")
        else:
            bits.append("?")
    return PDMResult(bits="".join(bits), short_gap_us=short_us,
                     long_gap_us=long_us, sync_gap_us=sync_us,
                     sync_positions=sync_pos,
                     notes=[f"S=sync marker, ?=unrecognized gap"])


def extract_repeated_blocks(symbol_stream: str) -> dict:
    """Split a stream by 'S' sync markers; return the dominant repeated block."""
    parts = [p for p in symbol_stream.split("S") if p]
    blocks = [p for p in parts if "?" not in p and "S" not in p
              and 8 <= len(p) <= 200]
    if not blocks:
        return {"top_block": "", "repeats": 0, "block_length": 0,
                "unique_blocks": 0, "all_blocks": []}
    cnt = Counter(blocks)
    top, n = cnt.most_common(1)[0]
    return {"top_block": top, "repeats": n, "block_length": len(top),
            "unique_blocks": len(cnt), "all_blocks": list(cnt.most_common(5))}


# ---------- Manchester ----------

@dataclass
class ManchesterResult:
    bits: str
    convention: str       # "ieee" or "ge_thomas"
    violations: int
    notes: list


def decode_manchester(chips: str, convention: str = "ieee") -> ManchesterResult:
    """Decode Manchester-encoded chip pairs.

    IEEE 802.3: '10' -> 1, '01' -> 0
    G.E. Thomas: '01' -> 1, '10' -> 0
    """
    bits = []
    violations = 0
    if convention == "ieee":
        m10, m01 = "1", "0"
    else:
        m10, m01 = "0", "1"
    for i in range(0, len(chips) - 1, 2):
        pair = chips[i:i + 2]
        if pair == "10":
            bits.append(m10)
        elif pair == "01":
            bits.append(m01)
        else:
            bits.append("?")
            violations += 1
    return ManchesterResult(bits="".join(bits), convention=convention,
                            violations=violations,
                            notes=[f"{violations} chip-pair violations out of "
                                   f"{len(chips)//2} bits"])


# ---------- NRZ packing ----------

def bits_to_hex(bits: str, msb_first: bool = True,
                drop_invalid: bool = True) -> str:
    """Pack a bit string into hex (space-separated bytes).

    Pads with '0' on the right if not a multiple of 8 bits.
    """
    if drop_invalid:
        bits = "".join(b for b in bits if b in "01")
    if not bits:
        return ""
    pad = (8 - len(bits) % 8) % 8
    bits = bits + "0" * pad
    out = []
    for i in range(0, len(bits), 8):
        byte_bits = bits[i:i + 8]
        if not msb_first:
            byte_bits = byte_bits[::-1]
        out.append(f"{int(byte_bits, 2):02X}")
    return " ".join(out)


def find_sync_byte(bits: str, sync_hex: str = "F0",
                   msb_first: bool = True) -> int:
    """Return the bit position where `sync_hex` first appears, or -1."""
    sync_byte = int(sync_hex, 16)
    sync_bits = f"{sync_byte:08b}"
    if not msb_first:
        sync_bits = sync_bits[::-1]
    return bits.find(sync_bits)
