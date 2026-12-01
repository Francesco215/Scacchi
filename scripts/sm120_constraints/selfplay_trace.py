"""Where one traced Go9 self-play iteration goes: kernel time by name, GPU idle time, and the search step
between two network calls.

    nsys profile --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \\
        --sample=none --cpuctxsw=none -o selfplay python -m scripts.bench_go9_training --training int8_fused \\
        --inference int8_fused --checkpoint <dir>/1099 --iterations 1 --capture-selfplay
    nsys export --type sqlite -o selfplay.sqlite selfplay.nsys-rep
    python scripts/sm120_constraints/selfplay_trace.py selfplay.sqlite [--network net_fwd_kernel]

Node tracing costs time per kernel (a traced iteration takes about 2.4 s against 2.0 s), so use the
trace to attribute time, not to compare two variants whose kernel counts differ.
"""
import argparse
import sqlite3

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("traces", nargs="+", help="sqlite exports of nsys traces")
parser.add_argument("--network", default="net_fwd_kernel", help="name of the network kernel that marks a search step")
parser.add_argument("--top", type=int, default=12)
args = parser.parse_args()

for path in args.traces:
    db = sqlite3.connect(path)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = db.execute("SELECT start, end, shortName, gridX, blockX, registersPerThread, dynamicSharedMemory "
                      "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    start = np.array([r[0] for r in rows], np.int64)
    end = np.array([r[1] for r in rows], np.int64)
    name = np.array([names[r[2]] for r in rows])
    duration = end - start
    run_end = np.maximum.accumulate(end)
    gaps = (start[1:] - run_end[:-1]) / 1e3
    gaps = gaps[gaps > 0]
    span = (end.max() - start[0]) / 1e9
    print(f"{path}: {span:.3f} s, {len(rows)} kernels; sum of kernel times {duration.sum() / 1e9:.3f} s; "
          f"GPU idle {gaps.sum() / 1e6:.3f} s in {len(gaps)} gaps ({gaps[gaps > 20].sum() / 1e6:.3f} s of it in {int((gaps > 20).sum())} gaps over 20 us)")
    totals = {}
    for n, d in zip(name, duration, strict=True):
        c = totals.setdefault(n, [0, 0])
        c[0] += 1
        c[1] += d
    for n, (count, t) in sorted(totals.items(), key=lambda kv: -kv[1][1])[: args.top]:
        r = rows[int(np.nonzero(name == n)[0][0])]
        print(f"  {t / 1e9:7.3f} s  {count:7d} x {t / count / 1e3:9.1f} us  grid {r[3]:5d} x {r[4]:4d} threads, {r[5]:3d} registers  {n[:70]}")
    net = np.nonzero(name == args.network)[0]
    if len(net) < 2:
        continue
    step = np.diff(start[net]) / 1e3
    between = (start[net][1:] - end[net][:-1]) / 1e3
    inside = np.zeros(len(net) - 1)
    per_name = {}
    for i in range(len(net) - 1):
        seg = slice(net[i] + 1, net[i + 1])
        inside[i] = duration[seg].sum() / 1e3
        for n, d in zip(name[seg], duration[seg], strict=True):
            per_name[n] = per_name.get(n, 0) + d
    print(f"  search step ({len(step)}): median {np.median(step):.0f} us = network {np.median(duration[net]) / 1e3:.0f} us "
          f"+ {np.median(between):.0f} us between calls ({np.median(np.diff(net) - 1):.0f} kernels, {np.median(inside):.0f} us of kernel time)")
    for n, t in sorted(per_name.items(), key=lambda kv: -kv[1])[:6]:
        print(f"     {t / 1e3 / (len(net) - 1):7.1f} us per step  {n[:70]}")
