"""Exact standardized performance metrics for Task 1B."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute exact daily equity metrics:
    AnnRet = (1 + AccRet) ** (252 / n_days) - 1
    Vol = std(daily) * sqrt(252)
    Sharpe = mean(daily) / std(daily) * sqrt(252)
    MDD = min((eq - peak) / peak) on daily equity
    Calmar = AnnRet / |MDD|
    """
    eq = df["equity"].values.astype(float)
    daily = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
    n_days = max(len(daily), 1)
    acc_ret = float(eq[-1] / eq[0] - 1.0)
    ann_ret = float((1.0 + acc_ret) ** (ANN / n_days) - 1.0) if eq[-1] > 0 else -1.0
    std_d = float(np.std(daily, ddof=1)) if n_days > 1 else 0.0
    mean_d = float(np.mean(daily))
    vol = float(std_d * np.sqrt(ANN))
    sharpe = float((mean_d / (std_d + 1e-12)) * np.sqrt(ANN))
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min((eq - peak) / np.maximum(peak, 1e-12)))
    calmar = float(ann_ret / abs(mdd)) if mdd < 0 else float("nan")
    return {
        "acc_return": acc_ret,
        "ann_return": ann_ret,
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
    }
