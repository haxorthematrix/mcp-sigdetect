"""IQ file loading + filename parsing (Playbook §1, §2.1)."""

from __future__ import annotations
import os
import re
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

# Format → (numpy dtype, bytes per IQ sample, parser)
FORMATS = {
    "cs16":    ("int16", 4),  # complex16s, HackRF default
    "cu8":     ("uint8", 2),  # RTL-SDR native
    "cf32":    ("float32", 8),
    "cs8":     ("int8", 2),
}


@dataclass
class IQMeta:
    path: str
    fmt: str
    bytes_per_sample: int
    n_samples: int
    sample_rate: float
    center_freq: Optional[float]
    duration_s: float


def detect_format_from_extension(path: str) -> str:
    name = os.path.basename(path).lower()
    if name.endswith(".complex16s") or name.endswith(".cs16"):
        return "cs16"
    if name.endswith(".cu8"):
        return "cu8"
    if name.endswith(".cf32") or name.endswith(".complex"):
        return "cf32"
    if name.endswith(".cs8"):
        return "cs8"
    # default guess
    return "cs16"


def parse_filename_metadata(path: str) -> dict:
    """Extract sample rate, center freq, format hints from a filename.

    Looks for:
      ``<n>M`` / ``<n>MHz`` / ``<n>_<n>MHz`` → center frequency
      ``<n>MSps`` / ``<n>Msps`` / ``<n>Mhz`` (bandwidth) / ``<n>k``       → sample rate
      Trailing numeric token after a hyphen → potential compact frequency
        (e.g. ``unknown315`` → 315 MHz, ``number2-90842`` → 908.42 MHz).
    """
    name = os.path.basename(path)
    out: dict = {}

    # Standard "<num>_<num>MHz" or "<num>MHz"
    m = re.search(r"(\d+)[._](\d+)\s*MHz", name, re.IGNORECASE)
    if m:
        out["center_freq_hz"] = float(f"{m.group(1)}.{m.group(2)}") * 1e6
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*MHz", name, re.IGNORECASE)
        if m:
            out["center_freq_hz"] = float(m.group(1)) * 1e6

    # Sample rate "2MSps" / "2Msps" / "8Msps"
    m = re.search(r"(\d+(?:\.\d+)?)\s*MS(?:ps|/s)", name, re.IGNORECASE)
    if m:
        out["sample_rate"] = float(m.group(1)) * 1e6

    # Compact numeric tag (e.g. "315" → 315 MHz, "90842" → 908.42 MHz).
    # Match a digit run anywhere in the basename's stem, not just after - / _.
    if "center_freq_hz" not in out:
        stem = re.sub(r"\.[^.]+$", "", name)
        # Capture every standalone digit run in the stem
        tokens = re.findall(r"\d+", stem)
        for tok in tokens:
            # Skip obvious timestamps (8 digits like a YYYYMMDD)
            if len(tok) == 8 or len(tok) > 6:
                continue
            n = int(tok)
            # 3-digit short form → MHz (315 → 315 MHz)
            if len(tok) == 3 and 100 <= n <= 999:
                out.setdefault("center_freq_compact", n * 1e6)
                break
            # 5-digit "9XXXX" → frequency in 10-kHz (90842 → 908.42 MHz)
            elif len(tok) == 5 and tok.startswith("9"):
                out.setdefault("center_freq_compact", n * 10_000.0)
                break
            elif len(tok) == 4 and 1000 <= n <= 9999:
                out.setdefault("center_freq_compact", n * 1e5)  # 4339 → 433.9 MHz
                break

    return out


def load_iq(path: str, fmt: Optional[str] = None,
            sample_rate: Optional[float] = None) -> Tuple[np.ndarray, IQMeta]:
    """Read an IQ file and return (complex64 array, IQMeta).

    fmt: one of "cs16", "cu8", "cf32", "cs8". If None, inferred from
         the file extension.
    sample_rate: forced sample rate in Hz. If None, parsed from filename
                 (or defaults to 2 Msps if absent).
    """
    if fmt is None:
        fmt = detect_format_from_extension(path)
    if fmt not in FORMATS:
        raise ValueError(f"Unknown IQ format: {fmt}")
    dtype, bps = FORMATS[fmt]

    raw = np.fromfile(path, dtype=dtype)
    if fmt == "cu8":
        i = raw[0::2].astype(np.float32) - 127.5
        q = raw[1::2].astype(np.float32) - 127.5
    else:
        i = raw[0::2].astype(np.float32)
        q = raw[1::2].astype(np.float32)
    n = min(len(i), len(q))
    iq = (i[:n] + 1j * q[:n]).astype(np.complex64)

    meta_hint = parse_filename_metadata(path)
    fs = sample_rate or meta_hint.get("sample_rate") or 2_000_000.0
    cf = meta_hint.get("center_freq_hz") or meta_hint.get("center_freq_compact")
    # If we resolved a compact freq, promote it to "center_freq_hz" in hints
    if cf and "center_freq_hz" not in meta_hint:
        meta_hint["center_freq_hz"] = float(cf)

    meta = IQMeta(
        path=path,
        fmt=fmt,
        bytes_per_sample=bps,
        n_samples=len(iq),
        sample_rate=float(fs),
        center_freq=float(cf) if cf else None,
        duration_s=len(iq) / fs,
    )
    return iq, meta
