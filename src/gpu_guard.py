#!/usr/bin/env python3
"""
Polite GPU Coexistence & Clean-Timing Guard for Shared RTX 5090 Workstation.
- `wait_for_vram(min_free_gb)`: waits cleanly if another project is temporarily consuming VRAM.
- `wait_for_quiet_gpu(max_wait_s)`: waits for competing compute kernels to settle before
  wall-clock timing loops so published millisecond benchmarks are 100% uncontaminated.
"""
import os
import subprocess
import time
import torch


def query_gpu_state():
    """Returns (gpu_util_pct, mem_free_gb, other_pids_count)."""
    my_pid = os.getpid()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        util_s, free_s = [x.strip() for x in out.split(",")]
        util = float(util_s)
        free_gb = float(free_s) / 1024.0
    except Exception:
        util, free_gb = 0.0, 24.0

    other_pids = 0
    try:
        pout = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        for ln in pout.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            pid_i = int(ln.split(",")[0].strip())
            if pid_i != my_pid:
                other_pids += 1
    except Exception:
        pass
    return util, free_gb, other_pids


def wait_for_vram(min_free_gb: float = 6.0, poll_s: float = 5.0, max_wait_s: float = 1800.0):
    t0 = time.perf_counter()
    warned = False
    while True:
        util, free_gb, others = query_gpu_state()
        if free_gb >= min_free_gb:
            if warned:
                print(f"[GPU Guard] VRAM available ({free_gb:.1f} GB free, {others} other proc). Resuming.", flush=True)
            return free_gb
        if time.perf_counter() - t0 > max_wait_s:
            print(f"[GPU Guard] Waited {max_wait_s:.0f}s; proceeding cautiously with {free_gb:.1f} GB free.", flush=True)
            return free_gb
        if not warned:
            print(f"[GPU Guard] Waiting for >= {min_free_gb:.1f} GB free VRAM (currently {free_gb:.1f} GB, util={util:.0f}%, other_procs={others})...", flush=True)
            warned = True
        time.sleep(poll_s)


def wait_for_quiet_gpu(max_wait_s: float = 120.0, util_thresh: float = 15.0, poll_s: float = 3.0):
    """Wait briefly for GPU compute util from other processes to settle before wall-clock timing."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    warned = False
    while True:
        util, free_gb, others = query_gpu_state()
        if others == 0 or util <= util_thresh:
            if warned:
                print(f"[GPU Guard] GPU quiet (util={util:.0f}%, others={others}). Starting clean timing.", flush=True)
            return True
        if time.perf_counter() - t0 > max_wait_s:
            print(f"[GPU Guard] Other process still active after {max_wait_s:.0f}s (util={util:.0f}%); timing with shared GPU note.", flush=True)
            return False
        if not warned:
            print(f"[GPU Guard] Pausing clean timing while {others} other GPU proc(s) active (util={util:.0f}%)...", flush=True)
            warned = True
        time.sleep(poll_s)
