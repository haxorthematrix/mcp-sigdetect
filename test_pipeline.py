#!/usr/bin/env python3
"""Run run_pipeline() against an IQ capture and pretty-print the result.

Usage:
    python test_pipeline.py path/to/capture.cs16
    python test_pipeline.py path/to/capture.cs16 --sample-rate 2000000 \
                                                 --center-freq-hz 433920000
"""
import argparse
import json
import sys
from sigdetect.server import run_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="IQ capture file")
    ap.add_argument("--sample-rate", type=float, default=None,
                    help="override sample rate in Hz")
    ap.add_argument("--center-freq-hz", type=float, default=None,
                    help="override center frequency in Hz")
    ap.add_argument("--format", default=None,
                    help="cs16, cu8, cf32, cs8 (else inferred from extension)")
    ap.add_argument("--json", action="store_true", help="raw JSON output")
    args = ap.parse_args()

    result = run_pipeline(path=args.path,
                          sample_rate=args.sample_rate,
                          center_freq_hz=args.center_freq_hz,
                          fmt=args.format)

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    print(f"\n{'=' * 78}")
    print(f"FILE: {result['file']}")
    print(f"  fs={result['sample_rate_hz']:.0f} Hz, "
          f"center={result.get('center_freq_hz')}, "
          f"duration={result['duration_s']:.2f}s")
    print(f"{'=' * 78}")
    for stage in result.get("stages", []):
        sn = stage["stage"]
        if sn == "find_bursts":
            print(f"\n[find_bursts] {stage['n_bursts']} bursts in "
                  f"{stage['n_clusters']} clusters")
        elif sn == "identify_modulation":
            r = stage["result"]
            print(f"\n[identify_modulation] {r['modulation']} "
                  f"(conf {r['confidence']:.2f})")
            for n in r.get("notes", []):
                print(f"  - {n}")
        elif sn == "demod_decode":
            print(f"\n[demod_decode]")
            for b in stage["bursts"]:
                print(f"  burst {b['index']} @ {b['start_s']:.4f}s "
                      f"({b['modulation_used']}):")
                for k, v in b.items():
                    if k in ("index", "start_s", "end_s", "modulation_used"):
                        continue
                    if isinstance(v, str) and len(v) > 120:
                        v = v[:120] + "…"
                    print(f"    {k}: {v}")
        elif sn == "identify_protocol":
            print(f"\n[identify_protocol]")
            for c in stage["candidates"][:3]:
                print(f"  [{c['confidence']:.2f}] {c['name']}")
                for n in c.get("notes", [])[:2]:
                    print(f"    - {n}")


if __name__ == "__main__":
    main()
