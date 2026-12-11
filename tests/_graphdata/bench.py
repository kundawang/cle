#!/usr/bin/env python
"""Acceptance benchmark + equivalence check for relocation graph snapshots (gates 1 and 2)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

from cle import Loader
from cle.relocation_graph import RelocationGraphBuilder, extract_edges

logging.disable(logging.CRITICAL)

HERE = Path(__file__).resolve().parent


def _rollup(pid: int) -> dict[str, int] | None:
    try:
        out: dict[str, int] = {}
        with open(f"/proc/{pid}/smaps_rollup") as fp:
            for line in fp:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    try:
                        out[parts[0][:-1]] = int(parts[1])
                    except ValueError:
                        pass
        return out
    except OSError:
        return None


def family_pss_rss() -> tuple[int, int]:
    me = os.getpid()
    pids = [me]
    for child in os.listdir("/proc"):
        if child.isdigit():
            try:
                if int(open(f"/proc/{child}/stat").read().split()[3]) == me:
                    pids.append(int(child))
            except OSError:
                pass
    pss = rss = 0
    for pid in pids:
        data = _rollup(pid)
        if data:
            pss += data["Pss"]
            rss += data["Rss"]
    return pss, rss


class MemorySampler:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._baseline = family_pss_rss()
        self._peak = self._baseline
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        # Coarse sampling: /proc smaps reads contend for the GIL and would distort the timing
        # measurement itself. Sequential layer processing produces smooth memory plateaus, so a
        # 100ms interval captures the peak without inflating build time.
        while not self._stop.is_set():
            pss, rss = family_pss_rss()
            self._peak = (max(self._peak[0], pss), max(self._peak[1], rss))
            time.sleep(0.1)

    def __enter__(self) -> MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def extra_mib(self) -> tuple[float, float]:
        return (
            max(0.0, (self._peak[0] - self._baseline[0]) / 1024.0),
            max(0.0, (self._peak[1] - self._baseline[1]) / 1024.0),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers-dir", required=True)
    ap.add_argument("--executor", default="thread")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--checkpoint")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    paths = sorted(str(p) for p in Path(args.layers_dir).glob("*.so"))
    assert len(paths) == 350, len(paths)

    # Gate 1 baseline: independent, layer-by-layer Loader loads.
    reference: dict[str, tuple] = {}
    t0 = time.perf_counter()
    for path in paths:
        obj = Loader(path, auto_load_libs=False).main_object
        layer_hash = hashlib.sha256(open(path, "rb").read()).hexdigest()
        reference[layer_hash] = extract_edges(obj, layer_hash)
    reference_seconds = time.perf_counter() - t0

    timings: list[float] = []
    extra_pss: list[float] = []
    extra_rss: list[float] = []
    snapshot = None
    for run in range(args.runs):
        gc.collect()
        ckpt = None if args.checkpoint is None else f"{args.checkpoint}-{run}"
        if ckpt:
            os.makedirs(ckpt, exist_ok=True)
        builder = RelocationGraphBuilder(
            paths,
            max_workers=args.workers,
            executor=args.executor,
            checkpoint_dir=ckpt,
        )
        gc.collect()
        with MemorySampler() as sampler:
            start = time.perf_counter()
            snapshot = builder.build()
            timings.append(time.perf_counter() - start)
        pss_mib, rss_mib = sampler.extra_mib()
        extra_pss.append(pss_mib)
        extra_rss.append(rss_mib)

    timings.sort()
    median = timings[len(timings) // 2]

    # Gate 1: exact equivalence with independent layer-by-layer loads.
    assert len(snapshot.layers) == len(paths)
    mismatches = 0
    for layer_hash, edges in reference.items():
        got = snapshot.edges_for(layer_hash)
        if sorted(e.to_dict().items() for e in got) != sorted(e.to_dict().items() for e in edges):
            mismatches += 1
    total_edges = sum(len(v) for v in reference.values())

    result = {
        "executor": args.executor,
        "workers": args.workers or (1 if args.executor == "thread" else 2),
        "layers": len(paths),
        "total_edges": total_edges,
        "reference_sequential_seconds": round(reference_seconds, 3),
        "build_seconds": [round(t, 3) for t in timings],
        "median_seconds": round(median, 3),
        "median_under_8s": median <= 8.0,
        "extra_peak_pss_mib": [round(m, 2) for m in extra_pss],
        "max_extra_peak_pss_mib": round(max(extra_pss), 2),
        "max_extra_peak_rss_mib": round(max(extra_rss), 2),
        "pss_under_64mib": max(extra_pss) <= 64.0,
        "equivalence_mismatches": mismatches,
    }
    print(json.dumps(result, indent=2))
    if mismatches or median > 8.0 or max(extra_pss) > 64.0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
