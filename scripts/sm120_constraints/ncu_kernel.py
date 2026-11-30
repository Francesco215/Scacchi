"""One Nsight Compute row per kernel: where its time goes.

    python scripts/sm120_constraints/ncu_kernel.py <kernel regex> <launches to skip> -- <binary> <args...>

Prints time under the profiler, warp instructions, the tensor share, issue slots used, the main stall
reasons (percent of warp time), and bytes moved through DRAM and L2. Instruction counts and ratios are
reliable under the profiler; take wall-clock time from the unprofiled binary.
"""
import csv
import io
import subprocess
import sys

NCU = "/opt/nvidia/nsight-compute/2025.4.1/ncu"
METRICS = {
    "gpu__time_duration.sum": "time",
    "sm__inst_executed.sum": "inst",
    "sm__inst_executed_pipe_tensor.sum": "tensor",
    "smsp__issue_active.avg.per_cycle_active": "issue",
    "smsp__warps_eligible.avg.per_cycle_active": "eligible",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": "long_sb",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct": "short_sb",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct": "barrier",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct": "wait",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct": "math",
    "dram__bytes.sum": "dram",
    "lts__t_bytes.sum": "l2",
    "sm__cycles_active.avg": "cycles",
}


def profile(kernel, skip, command, env=None):
    out = subprocess.run([NCU, "--csv", "--kernel-name", f"regex:{kernel}", "--launch-skip", str(skip), "--launch-count", "1",
                          "--metrics", ",".join(METRICS), *command], capture_output=True, text=True, env=env).stdout
    start = out.find('"ID"')
    if start < 0:
        raise RuntimeError(out[-2000:])
    row = {}
    for r in csv.DictReader(io.StringIO(out[start:])):
        name = METRICS.get(r["Metric Name"])
        if name:
            value = float(r["Metric Value"].replace(",", ""))
            unit = r["Metric Unit"]
            scale = {"ns": 1e-3, "nsecond": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6,
                     "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3, "byte": 1e-6}.get(unit, 1.0)
            if name == "time" and unit not in ("ns", "nsecond", "us", "usecond", "ms", "msecond", "s", "second"):
                raise RuntimeError(f"unexpected time unit {unit!r}")
            row[name] = value * scale
            row["kernel"] = r["Kernel Name"]
    return row


def show(label, row):
    print(f"{label:26s} {row['time']:7.1f} us  inst {row['inst'] / 1e6:6.1f}M  tensor {100 * row['tensor'] / row['inst']:4.1f}%  "
          f"issue {row['issue']:.2f}  stalls: memory {row['long_sb']:4.1f} smem/math {row['short_sb']:4.1f} barrier {row['barrier']:4.1f} "
          f"wait {row['wait']:4.1f} tensor-pipe {row['math']:4.1f}  DRAM {row['dram']:6.1f} MB  L2 {row['l2']:6.1f} MB  "
          f"cycles/SM {row.get('cycles', 0) / 1e3:6.1f}k", flush=True)


if __name__ == "__main__":
    split = sys.argv.index("--")
    show(sys.argv[1], profile(sys.argv[1], int(sys.argv[2]), sys.argv[split + 1:]))
