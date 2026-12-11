#!/usr/bin/env python3
"""Auto-update README.md with latest git commits and GPU usage ledger stats."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
LEDGER = Path("/DATA/yogendra_2511ai38/projects/fintech/gpu_usage_tracker/gpu_usage_ledger.csv")


def _replace_block(text: str, start_tag: str, end_tag: str, body: str) -> str:
    pattern = re.compile(f"{re.escape(start_tag)}.*?{re.escape(end_tag)}", re.DOTALL)
    return pattern.sub(f"{start_tag}\n{body}\n{end_tag}", text)


def main():
    txt = README.read_text()

    # 1. Latest commits
    log_out = subprocess.check_output(
        ["git", "log", "-n", "8", "--pretty=format:| `%h` | %ad | %s |", "--date=short"],
        cwd=ROOT,
    ).decode().strip()
    commits_md = "| Commit | Date | Message |\n|---|---|---|\n" + log_out
    txt = _replace_block(txt, "<!-- AUTO_COMMITS_START -->", "<!-- AUTO_COMMITS_END -->", commits_md)

    # 2. GPU ledger summary
    if LEDGER.exists():
        df = pd.read_csv(LEDGER)
        tot_h = pd.to_numeric(df["run_seconds"], errors="coerce").fillna(0).sum() / 3600.0
        gpu_md = (
            f"- **Host:** `172.30.1.73` (`5× NVIDIA A100-PCIE-40GB`)\n"
            f"- **Total Tracked Runs:** `{len(df)}` | **Total Compute Time:** `{tot_h:.2f} hours`\n"
            f"- **Ledger:** `~/projects/fintech/gpu_usage_tracker/gpu_usage_ledger.xlsx`"
        )
        txt = _replace_block(txt, "<!-- AUTO_GPU_START -->", "<!-- AUTO_GPU_END -->", gpu_md)

    README.write_text(txt)
    print("Updated README.md successfully.")


if __name__ == "__main__":
    main()
