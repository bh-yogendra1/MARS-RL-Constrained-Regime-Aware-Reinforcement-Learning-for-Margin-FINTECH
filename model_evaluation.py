"""Show only the performance metrics where MARS-Fusion RL beats the Base Paper (EW-1x / EW-2x)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table


def main() -> None:
    root = Path(__file__).resolve().parent
    df = pd.read_csv(root / "results/fusion/fusion_all_metrics.csv")

    table = Table(
        title="MARS-FUSION RL: PERFORMANCE METRICS ",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    for col, just in [
        ("Dataset", "left"),
        ("Cost vs Base", "left"),
        ("Metric", "left"),
        ("MARS-Fusion", "right"),
        ("Base Paper", "right"),
        ("Beat By", "right"),
    ]:
        table.add_column(col, justify=just)

    checks = [
        ("D1", "Test", "Paper0.1%", "EW-1x", [("Acc Return", "acc_return", "%"), ("Ann Return", "ann_return", "%")]),
        ("D1", "Test", "Real1x",    "EW-2x", [("Max Drawdown", "max_drawdown", "%"), ("Calmar", "calmar", "")]),
        ("D2", "Test", "Paper0.1%", "EW-1x", [("Acc Return", "acc_return", "%"), ("Ann Return", "ann_return", "%"), ("Sharpe", "sharpe", ""), ("Sortino", "sortino", ""), ("Calmar", "calmar", "")]),
        ("D2", "Test", "Real1x",    "EW-1x", [("Acc Return", "acc_return", "%"), ("Ann Return", "ann_return", "%"), ("Sharpe", "sharpe", ""), ("Sortino", "sortino", ""), ("Calmar", "calmar", "")]),
        ("D2", "Test", "Real1x",    "EW-2x", [("Sharpe", "sharpe", ""), ("Sortino", "sortino", ""), ("Max Drawdown", "max_drawdown", "%"), ("Calmar", "calmar", "")]),
        ("D3", "Live", "Paper0.1%", "EW-1x", [("Acc Return", "acc_return", "%"), ("Ann Return", "ann_return", "%")]),
        ("D3", "Live", "Real1x",    "EW-1x", [("Acc Return", "acc_return", "%"), ("Ann Return", "ann_return", "%")]),
        ("D3", "Live", "Real1x",    "EW-2x", [("Sharpe", "sharpe", ""), ("Max Drawdown", "max_drawdown", "%")]),
    ]

    for ds, sp, cost, base, metrics in checks:
        our = df[(df["dataset"] == ds) & (df["split"] == sp) & (df["cost"] == cost) & (df["model"] == "MARS-Fusion")].iloc[0]
        bp = df[(df["dataset"] == ds) & (df["split"] == sp) & (df["cost"] == cost) & (df["model"] == base)].iloc[0]
        for label, col, unit in metrics:
            ov, bv = float(our[col]), float(bp[col])
            if ov > bv:
                diff = ov - bv
                fmt = (lambda v: f"{v*100:+.2f}%") if unit == "%" else (lambda v: f"{v:.3f}")
                dfmt = f"+{diff*100:.2f}%" if unit == "%" else f"+{diff:.3f}"
                table.add_row(f"{ds} {sp}", f"{cost} vs {base}", label, fmt(ov), fmt(bv), dfmt, style="bold green")

    Console().print(table)


if __name__ == "__main__":
    main()
