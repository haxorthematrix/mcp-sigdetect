"""MCP server: exposes the playbook as callable tools.

Run for stdio (e.g. from Claude Code):
    python -m sigdetect.server

Run for local development with the MCP inspector:
    mcp dev -m sigdetect.server
"""

from __future__ import annotations
from typing import Optional
from dataclasses import asdict
import json
import os

import numpy as np
from mcp.server.fastmcp import FastMCP

from .io import load_iq, parse_filename_metadata, FORMATS
from .activity import find_bursts as _find_bursts, cluster_bursts as _cluster_bursts
from .modulation import identify_modulation as _identify_modulation
from .demod import ook_pulses as _ook_pulses, fsk_demod as _fsk_demod
from .encoding import (
    decode_pwm as _decode_pwm,
    decode_pdm as _decode_pdm,
    decode_manchester as _decode_manchester,
    extract_repeated_blocks as _extract_repeats,
    bits_to_hex as _bits_to_hex,
    find_sync_byte as _find_sync,
)
from .protocol import identify_protocol as _identify_protocol


mcp = FastMCP(
    name="sigdetect",
    instructions=(
        "SDR signal analysis tools implementing the PLAYBOOK methodology. "
        "Workflow: inspect_iq → find_bursts → identify_modulation → "
        "(demod_ook | demod_fsk) → (decode_pwm | decode_pdm | "
        "decode_manchester) → bits_to_hex → identify_protocol. "
        "For a one-shot best-effort pass, call run_pipeline."
    ),
)


# ---------- Helpers ----------

def _resolve_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


# ---------- Tools ----------

@mcp.tool()
def inspect_iq(path: str,
               sample_rate: Optional[float] = None,
               fmt: Optional[str] = None) -> dict:
    """Read an IQ capture, infer parameters from the filename, return basic stats.

    Args:
      path: filesystem path to the IQ file
      sample_rate: force a sample rate in Hz (overrides filename parsing)
      fmt: one of 'cs16', 'cu8', 'cf32', 'cs8' (overrides extension detection)
    """
    path = _resolve_path(path)
    iq, meta = load_iq(path, fmt=fmt, sample_rate=sample_rate)
    mag = np.abs(iq)
    return {
        "path": meta.path,
        "format": meta.fmt,
        "sample_rate_hz": meta.sample_rate,
        "center_freq_hz": meta.center_freq,
        "n_samples": meta.n_samples,
        "duration_s": round(meta.duration_s, 4),
        "magnitude_stats": {
            "min": float(mag.min()),
            "median": float(np.median(mag)),
            "p90": float(np.percentile(mag, 90)),
            "p99": float(np.percentile(mag, 99)),
            "max": float(mag.max()),
        },
        "filename_hints": parse_filename_metadata(path),
    }


@mcp.tool()
def find_bursts(path: str,
                sample_rate: Optional[float] = None,
                min_duration_ms: float = 0.5,
                merge_gap_ms: float = 5.0,
                cluster_gap_ms: float = 500.0,
                fmt: Optional[str] = None) -> dict:
    """Detect transmission bursts and group them into clusters (retx sets).

    Returns per-burst (t_start_s, t_end_s, duration_ms) and clusters of
    nearby bursts (typical for retransmissions).
    """
    path = _resolve_path(path)
    iq, meta = load_iq(path, fmt=fmt, sample_rate=sample_rate)
    bursts = _find_bursts(iq, meta.sample_rate,
                          min_duration_ms=min_duration_ms,
                          merge_gap_ms=merge_gap_ms)
    clusters = _cluster_bursts(bursts, meta.sample_rate,
                               cluster_gap_ms=cluster_gap_ms)
    return {
        "sample_rate_hz": meta.sample_rate,
        "n_bursts": len(bursts),
        "bursts": [{
            "index": i,
            "start_s": round(s / meta.sample_rate, 4),
            "end_s":   round(e / meta.sample_rate, 4),
            "duration_ms": round((e - s) * 1000 / meta.sample_rate, 2),
            "start_sample": int(s),
            "end_sample": int(e),
        } for i, (s, e) in enumerate(bursts, 1)],
        "n_clusters": len(clusters),
        "clusters": [
            [bursts.index(b) + 1 for b in cl] for cl in clusters
        ],
    }


@mcp.tool()
def identify_modulation(path: str,
                        burst_start_s: float,
                        burst_end_s: float,
                        sample_rate: Optional[float] = None,
                        fmt: Optional[str] = None) -> dict:
    """Classify modulation of one burst (OOK / FSK / PSK / LoRa)."""
    path = _resolve_path(path)
    iq, meta = load_iq(path, fmt=fmt, sample_rate=sample_rate)
    s = int(burst_start_s * meta.sample_rate)
    e = int(burst_end_s * meta.sample_rate)
    res = _identify_modulation(iq, meta.sample_rate, s, e)
    d = asdict(res)
    d["sample_rate_hz"] = meta.sample_rate
    return d


@mcp.tool()
def demod_ook(path: str,
              burst_start_s: float,
              burst_end_s: float,
              sample_rate: Optional[float] = None,
              fmt: Optional[str] = None) -> dict:
    """Extract OOK pulse train from one burst.

    Returns pulse widths and gap widths (microseconds), suitable for
    feeding into decode_pwm or decode_pdm.
    """
    path = _resolve_path(path)
    iq, meta = load_iq(path, fmt=fmt, sample_rate=sample_rate)
    s = int(burst_start_s * meta.sample_rate)
    e = int(burst_end_s * meta.sample_rate)
    res = _ook_pulses(iq[s:e], meta.sample_rate)
    return {
        "n_pulses": len(res.rises),
        "pulse_widths_us": [round(w, 1) for w in res.pulse_widths_us],
        "gap_widths_us": [round(g, 1) for g in res.gap_widths_us],
        "sample_rate_hz": meta.sample_rate,
        "burst_start_s": burst_start_s,
        "burst_end_s": burst_end_s,
    }


@mcp.tool()
def demod_fsk(path: str,
              burst_start_s: float,
              burst_end_s: float,
              bit_rate_bps: Optional[float] = None,
              sample_rate: Optional[float] = None,
              fmt: Optional[str] = None) -> dict:
    """Demodulate FSK to a bit string.

    If `bit_rate_bps` is None, estimated from the inst-freq transitions.
    """
    path = _resolve_path(path)
    iq, meta = load_iq(path, fmt=fmt, sample_rate=sample_rate)
    s = int(burst_start_s * meta.sample_rate)
    e = int(burst_end_s * meta.sample_rate)
    bps = (int(meta.sample_rate / bit_rate_bps)
           if bit_rate_bps else None)
    res = _fsk_demod(iq[s:e], meta.sample_rate, bit_period_samples=bps)
    return {
        "bits": res.bits,
        "n_bits": len(res.bits),
        "bit_period_samples": res.bit_period_samples,
        "bit_rate_bps": round(res.bit_rate_bps, 1),
        "mark_hz": round(res.mark_hz, 1),
        "space_hz": round(res.space_hz, 1),
        "threshold_hz": round(res.threshold_hz, 1),
        "phase_offset": res.phase_offset,
        "confidence": round(res.confidence, 1),
    }


@mcp.tool()
def decode_pwm(pulse_widths_us: list,
               threshold_us: Optional[float] = None) -> dict:
    """Decode PWM (pulse width → bit value)."""
    res = _decode_pwm([float(x) for x in pulse_widths_us],
                      [],
                      threshold_us=threshold_us)
    return asdict(res)


@mcp.tool()
def decode_pdm(gap_widths_us: list,
               short_us: float = 500.0,
               long_us: float = 800.0,
               sync_us: float = 1200.0,
               tolerance_pct: float = 0.25) -> dict:
    """Decode PDM (gap-after-pulse → bit value)."""
    res = _decode_pdm([float(g) for g in gap_widths_us],
                      short_us=short_us, long_us=long_us,
                      sync_us=sync_us, tolerance_pct=tolerance_pct)
    out = asdict(res)
    # Also extract repeated blocks if there are sync markers
    out["repeats"] = _extract_repeats(res.bits)
    return out


@mcp.tool()
def decode_manchester(chips: str, convention: str = "ieee") -> dict:
    """Decode a Manchester chip stream to bits."""
    res = _decode_manchester(chips, convention=convention)
    return asdict(res)


@mcp.tool()
def bits_to_hex(bits: str, msb_first: bool = True) -> dict:
    """Pack a binary string into hex (space-separated bytes, padded right)."""
    hex_str = _bits_to_hex(bits, msb_first=msb_first)
    return {
        "hex_msb_first" if msb_first else "hex_lsb_first": hex_str,
        "n_bits": len(bits),
        "n_bytes": (len(bits) + 7) // 8,
    }


@mcp.tool()
def find_sync(bits: str, sync_hex: str = "F0",
              msb_first: bool = True) -> dict:
    """Search a bit string for a sync byte (default 0xF0 = Z-Wave)."""
    pos = _find_sync(bits, sync_hex=sync_hex, msb_first=msb_first)
    return {
        "sync_hex": sync_hex,
        "msb_first": msb_first,
        "bit_position": pos,
        "found": pos >= 0,
    }


@mcp.tool()
def identify_protocol(center_freq_hz: float,
                      modulation: str,
                      bit_rate_bps: Optional[float] = None,
                      sync_hex: Optional[str] = None,
                      preamble_pattern: Optional[str] = None) -> dict:
    """Suggest candidate protocols given frequency, modulation, and bit rate.

    `modulation` is one of OOK / FSK / PSK / LoRa.
    """
    candidates = _identify_protocol(center_freq_hz, modulation,
                                    bit_rate_bps=bit_rate_bps,
                                    sync_hex=sync_hex,
                                    preamble_pattern=preamble_pattern)
    return {"candidates": [asdict(c) for c in candidates]}


@mcp.tool()
def run_pipeline(path: str,
                 sample_rate: Optional[float] = None,
                 center_freq_hz: Optional[float] = None,
                 max_bursts_to_decode: int = 4,
                 fmt: Optional[str] = None) -> dict:
    """End-to-end best-effort pipeline.

    Reads the file, finds bursts, classifies modulation, demodulates each
    of the first `max_bursts_to_decode` bursts, attempts encoding decode,
    extracts hex, and produces protocol candidates.
    """
    path = _resolve_path(path)
    iq, meta = load_iq(path, fmt=fmt, sample_rate=sample_rate)
    if center_freq_hz is None:
        center_freq_hz = meta.center_freq

    out: dict = {
        "file": meta.path,
        "format": meta.fmt,
        "sample_rate_hz": meta.sample_rate,
        "center_freq_hz": center_freq_hz,
        "duration_s": meta.duration_s,
        "stages": [],
    }

    # Stage 1: bursts
    bursts = _find_bursts(iq, meta.sample_rate)
    clusters = _cluster_bursts(bursts, meta.sample_rate)
    out["stages"].append({
        "stage": "find_bursts",
        "n_bursts": len(bursts),
        "n_clusters": len(clusters),
        "bursts": [
            {"start_s": round(s / meta.sample_rate, 4),
             "end_s": round(e / meta.sample_rate, 4),
             "duration_ms": round((e - s) * 1000 / meta.sample_rate, 2)}
            for s, e in bursts[:20]
        ],
    })
    if not bursts:
        return out

    # Stage 2: modulation on the LONGEST burst (most representative)
    s0, e0 = max(bursts, key=lambda b: b[1] - b[0])
    mod = _identify_modulation(iq, meta.sample_rate, s0, e0)
    out["stages"].append({
        "stage": "identify_modulation",
        "burst": {"start_s": round(s0 / meta.sample_rate, 4),
                  "end_s": round(e0 / meta.sample_rate, 4)},
        "result": asdict(mod),
    })

    # Stage 3: demod + decode per burst
    decoded = []
    for i, (s, e) in enumerate(bursts[:max_bursts_to_decode], 1):
        burst_info = {
            "index": i,
            "start_s": round(s / meta.sample_rate, 4),
            "end_s": round(e / meta.sample_rate, 4),
            "modulation_used": mod.modulation,
        }
        if mod.modulation == "OOK":
            pulses = _ook_pulses(iq[s:e], meta.sample_rate)
            burst_info["n_pulses"] = len(pulses.rises)
            # Try PDM with default parameters
            pdm = _decode_pdm(pulses.gap_widths_us)
            reps = _extract_repeats(pdm.bits)
            burst_info["pdm_top_block"] = reps.get("top_block", "")
            burst_info["pdm_repeats"] = reps.get("repeats", 0)
            burst_info["pdm_block_length"] = reps.get("block_length", 0)
            burst_info["hex_msb"] = _bits_to_hex(reps.get("top_block", ""),
                                                 msb_first=True)
            burst_info["hex_lsb"] = _bits_to_hex(reps.get("top_block", ""),
                                                 msb_first=False)
        elif mod.modulation == "FSK":
            # Protocol-aware bit rate hint: if center freq matches a
            # known protocol band, retry demod at that protocol's
            # nominal bit rate.
            bit_rate_hint = None
            if center_freq_hz:
                if 868_000_000 <= center_freq_hz <= 870_000_000 or \
                   906_000_000 <= center_freq_hz <= 920_000_000:
                    bit_rate_hint = 100_000  # Z-Wave R3 / LR
            bps = (int(meta.sample_rate / bit_rate_hint)
                   if bit_rate_hint else None)
            fsk = _fsk_demod(iq[s:e], meta.sample_rate,
                             bit_period_samples=bps)
            burst_info["bit_rate_bps"] = round(fsk.bit_rate_bps, 1)
            burst_info["bit_period_samples"] = fsk.bit_period_samples
            burst_info["n_bits"] = len(fsk.bits)
            burst_info["bits_first_80"] = fsk.bits[:80]
            # Try MSB-first F0 sync, then LSB-first
            sof = _find_sync(fsk.bits, "F0", msb_first=True)
            sof_lsb = _find_sync(fsk.bits, "F0", msb_first=False)
            burst_info["sync_F0_msb_position"] = sof
            burst_info["sync_F0_lsb_position"] = sof_lsb
            if sof >= 0:
                payload = fsk.bits[sof + 8:]
                burst_info["hex_after_F0"] = _bits_to_hex(payload[:40 * 8],
                                                          msb_first=True)
            elif sof_lsb >= 0:
                payload = fsk.bits[sof_lsb + 8:]
                burst_info["hex_after_F0_lsb"] = _bits_to_hex(
                    payload[:40 * 8], msb_first=False)
        decoded.append(burst_info)
    out["stages"].append({"stage": "demod_decode", "bursts": decoded})

    # Stage 4: protocol
    sync_hex = None
    bps = None
    if decoded and "sync_F0_position" in decoded[0] and decoded[0]["sync_F0_position"] >= 0:
        sync_hex = "F0"
    if decoded and "bit_rate_bps" in decoded[0]:
        bps = decoded[0]["bit_rate_bps"]
    if center_freq_hz:
        candidates = _identify_protocol(center_freq_hz, mod.modulation,
                                        bit_rate_bps=bps, sync_hex=sync_hex)
        out["stages"].append({
            "stage": "identify_protocol",
            "candidates": [asdict(c) for c in candidates],
        })

    return out


# ---------- Entry point ----------

def main():
    """Run the server over stdio (the standard MCP transport)."""
    mcp.run()


if __name__ == "__main__":
    main()
