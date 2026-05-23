"""Burst / activity-window detection (Playbook §2.2)."""

from __future__ import annotations
import numpy as np
from typing import List, Tuple


def find_bursts(iq: np.ndarray, fs: float,
                smooth_ms: float = 1.0,
                threshold_mult: float = 3.5,
                min_duration_ms: float = 2.0,
                merge_gap_ms: float = 5.0) -> List[Tuple[int, int]]:
    """Return [(start_sample, end_sample), …] for transmission bursts.

    Strategy:
      1. Smooth |iq| with a boxcar of `smooth_ms` width.
      2. Set threshold = median(smoothed) * threshold_mult.
      3. Find contiguous above-threshold runs.
      4. Merge runs separated by < `merge_gap_ms`.
      5. Drop runs shorter than `min_duration_ms`.
    """
    mag = np.abs(iq).astype(np.float32)
    win = max(2, int(smooth_ms * 1e-3 * fs))
    kern = np.ones(win, dtype=np.float32) / win
    env = np.convolve(mag, kern, mode='same')

    noise = float(np.median(env))
    if noise <= 0:
        noise = float(np.percentile(env, 70))
    thr = noise * threshold_mult
    active = env > thr

    d = np.diff(active.astype(np.int8))
    starts = np.where(d == 1)[0] + 1
    ends = np.where(d == -1)[0] + 1
    if active.size and active[0]:
        starts = np.insert(starts, 0, 0)
    if active.size and active[-1]:
        ends = np.append(ends, len(active))

    pairs: List[Tuple[int, int]] = []
    merge_gap = int(merge_gap_ms * 1e-3 * fs)
    for s, e in zip(starts, ends):
        if pairs and s - pairs[-1][1] < merge_gap:
            pairs[-1] = (pairs[-1][0], int(e))
        else:
            pairs.append((int(s), int(e)))

    min_dur = int(min_duration_ms * 1e-3 * fs)
    return [(s, e) for s, e in pairs if (e - s) >= min_dur]


def cluster_bursts(bursts: List[Tuple[int, int]], fs: float,
                   cluster_gap_ms: float = 500.0) -> List[List[Tuple[int, int]]]:
    """Group bursts that are temporally close (same transaction).

    Useful when one button-press produces many retransmission bursts.
    """
    if not bursts:
        return []
    gap = int(cluster_gap_ms * 1e-3 * fs)
    out: List[List[Tuple[int, int]]] = [[bursts[0]]]
    for b in bursts[1:]:
        if b[0] - out[-1][-1][1] > gap:
            out.append([])
        out[-1].append(b)
    return out
