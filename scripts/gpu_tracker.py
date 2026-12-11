#!/usr/bin/env python3
"""Persistent, append-only GPU & compute usage ledger for MARS-RL on 172.30.1.73.

Usage:
  1. Backfill historical records:
     python3 scripts/gpu_tracker.py --backfill
  2. Print usage summary:
     python3 scripts/gpu_tracker.py --summary
  3. Run any command with automatic GPU/time/wait tracking:
     python3 scripts/gpu_tracker.py -- python3 scripts/task4_partB.py
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "tracking" / "gpu_usage_ledger.csv"
HOST = "172.30.1.73"

COLUMNS = [
    "run_id",
    "date",
    "start_time",
    "end_time",
    "wait_seconds",
    "run_seconds",
    "total_seconds",
    "host",
    "gpu_model",
    "gpu_count",
    "device_used",
    "vram_peak_mb",
    "process_name",
    "command",
    "status",
    "source",
    "notes",
]


def _get_gpu_info() -> tuple[str, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()
        if out:
            return out[0].strip(), len(out)
    except Exception:
        pass
    return "NVIDIA A100-PCIE-40GB", 5


def _query_vram_used_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()
        vals = [float(x.strip()) for x in out if x.strip()]
        return max(vals) if vals else 0.0
    except Exception:
        return 0.0


def _ensure_ledger() -> set[str]:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not LEDGER_PATH.exists():
        with open(LEDGER_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
        return set()
    df = pd.read_csv(LEDGER_PATH)
    return set(df["run_id"].astype(str).tolist()) if "run_id" in df.columns else set()


def append_row(row: dict) -> None:
    existing = _ensure_ledger()
    if str(row["run_id"]) in existing:
        return
    with open(LEDGER_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writerow({k: row.get(k, "") for k in COLUMNS})


def backfill() -> int:
    existing = _ensure_ledger()
    gpu_model, gpu_count = _get_gpu_info()
    added = 0

    # 1. Backfill from logs/*.log
    log_dir = ROOT / "logs"
    if log_dir.exists():
        for lp in sorted(log_dir.glob("*.log")):
            rid = f"log_{lp.stem}"
            if rid in existing:
                continue
            st = lp.stat()
            end_dt = dt.datetime.fromtimestamp(st.st_mtime)
            # Estimate start from ctime or mtime
            start_dt = dt.datetime.fromtimestamp(min(st.st_ctime, st.st_mtime))
            dur = max(1, int((end_dt - start_dt).total_seconds()))
            append_row({
                "run_id": rid,
                "date": end_dt.strftime("%Y-%m-%d"),
                "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "wait_seconds": 0,
                "run_seconds": dur,
                "total_seconds": dur,
                "host": HOST,
                "gpu_model": gpu_model,
                "gpu_count": gpu_count,
                "device_used": "cuda/cpu",
                "vram_peak_mb": "unknown",
                "process_name": lp.stem,
                "command": f"log:{lp.name}",
                "status": "COMPLETED",
                "source": "backfill_logs",
                "notes": f"size_bytes={st.st_size}",
            })
            added += 1

    # 2. Backfill from models/**/*.zip grouped by parent directory
    models_dir = ROOT / "models"
    if models_dir.exists():
        groups: dict[Path, list[Path]] = {}
        for zp in models_dir.rglob("*.zip"):
            groups.setdefault(zp.parent, []).append(zp)
        for parent, files in sorted(groups.items()):
            rel = parent.relative_to(ROOT)
            rid = f"ckpt_{str(rel).replace('/', '_')}"
            if rid in existing:
                continue
            mtimes = [p.stat().st_mtime for p in files]
            start_dt = dt.datetime.fromtimestamp(min(mtimes))
            end_dt = dt.datetime.fromtimestamp(max(mtimes))
            dur = max(1, int(end_dt.timestamp() - start_dt.timestamp()))
            append_row({
                "run_id": rid,
                "date": end_dt.strftime("%Y-%m-%d"),
                "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "wait_seconds": 0,
                "run_seconds": dur,
                "total_seconds": dur,
                "host": HOST,
                "gpu_model": gpu_model,
                "gpu_count": gpu_count,
                "device_used": "cpu/cuda",
                "vram_peak_mb": "unknown",
                "process_name": str(rel),
                "command": f"checkpoints:{len(files)}_files",
                "status": "COMPLETED",
                "source": "backfill_models",
                "notes": f"n_checkpoints={len(files)}",
            })
            added += 1

    print(f"Backfill complete: added {added} historical records to {LEDGER_PATH}")
    return added


def run_and_track(cmd: list[str], wait_seconds: float = 0.0) -> int:
    gpu_model, gpu_count = _get_gpu_info()
    t0 = time.time()
    start_dt = dt.datetime.now()
    peak_vram = [0.0]
    stop_flag = threading.Event()

    def _poll():
        while not stop_flag.is_set():
            v = _query_vram_used_mb()
            if v > peak_vram[0]:
                peak_vram[0] = v
            stop_flag.wait(2.0)

    poller = threading.Thread(target=_poll, daemon=True)
    poller.start()
    proc = subprocess.run(cmd)
    stop_flag.set()
    poller.join(timeout=2.0)

    t1 = time.time()
    end_dt = dt.datetime.now()
    run_sec = round(t1 - t0, 2)
    tot_sec = round(run_sec + wait_seconds, 2)
    rid = f"run_{start_dt.strftime('%Y%m%d_%H%M%S')}"
    append_row({
        "run_id": rid,
        "date": start_dt.strftime("%Y-%m-%d"),
        "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "wait_seconds": round(wait_seconds, 2),
        "run_seconds": run_sec,
        "total_seconds": tot_sec,
        "host": HOST,
        "gpu_model": gpu_model,
        "gpu_count": gpu_count,
        "device_used": "cuda" if peak_vram[0] > 50.0 else "cpu",
        "vram_peak_mb": round(peak_vram[0], 1),
        "process_name": Path(cmd[1]).name if len(cmd) > 1 else Path(cmd[0]).name,
        "command": " ".join(cmd),
        "status": "COMPLETED" if proc.returncode == 0 else f"FAILED({proc.returncode})",
        "source": "auto_tracker",
        "notes": "",
    })
    print(f"[gpu_tracker] Logged {rid}: run={run_sec}s, wait={wait_seconds}s, peak_vram={peak_vram[0]:.1f}MB -> {LEDGER_PATH}")
    return proc.returncode


def print_summary() -> None:
    _ensure_ledger()
    df = pd.read_csv(LEDGER_PATH)
    print("=" * 80)
    print(f"GPU & COMPUTE USAGE LEDGER SUMMARY ({LEDGER_PATH})")
    print("=" * 80)
    print(f"Total records: {len(df)}")
    if len(df) > 0:
        tot_h = pd.to_numeric(df["run_seconds"], errors="coerce").fillna(0).sum() / 3600.0
        wait_h = pd.to_numeric(df["wait_seconds"], errors="coerce").fillna(0).sum() / 3600.0
        print(f"Total tracked run time : {tot_h:.2f} hours")
        print(f"Total tracked wait time: {wait_h:.2f} hours")
        cols = ["run_id", "date", "run_seconds", "wait_seconds", "device_used", "vram_peak_mb", "process_name", "status", "source"]
        print("\nLatest / Backfilled Records:")
        print(df[cols].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--wait-seconds", type=float, default=0.0)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.backfill:
        backfill()
    if args.summary:
        print_summary()
    if args.cmd:
        cmd = args.cmd[1:] if args.cmd[0] == "--" else args.cmd
        if cmd:
            sys.exit(run_and_track(cmd, wait_seconds=args.wait_seconds))


if __name__ == "__main__":
    main()
