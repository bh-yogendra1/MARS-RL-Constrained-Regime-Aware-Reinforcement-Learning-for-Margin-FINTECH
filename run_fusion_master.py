"""MARS-Fusion RL: Multi-Seed Unified Training, Validation & 3-Dataset Benchmark Runner.

Trains a 3-seed ensemble of dimension-invariant CMDP Meta-RL Controllers jointly on:
  - Dataset 1 Train (28 DJIA, 2009-2018) + Stress Digital Twin crash paths
  - Dataset 2 Train (Top 30 Liquid, 2009-2018) + Stress Digital Twin crash paths
Selects each seed's best checkpoint STRICTLY on Validation (D1-Val + D2-Val, 2019-2020).
Evaluates the 3-seed Ensemble across ALL 3 Datasets:
  - Dataset 1 (28 DJIA Test, 2020-2023)
  - Dataset 2 (Top 30 Liquid Test, 2020-2023)
  - Dataset 3 (Real-Time Unseen Forward 2023-2026, 875 days)
under Paper (0.1% fee) and Realistic (1x / 2x / 3x) cost regimes vs IEEE TKDE 2026 Base Paper.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

console = Console(width=180)


def _make_progress():
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=34),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TextColumn("• {task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def main():
    t_pipeline_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--chunk", type=int, default=10000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved best checkpoints")
    args = ap.parse_args()

    console.print(Panel.fit(
        "[bold cyan]⚡ MARS-FUSION RL: MULTI-SEED TRAINING, VALIDATION & 3-DATASET BENCHMARK SUITE[/bold cyan]\n"
        "[green]Joint Multi-Universe CMDP Meta-RL Ensemble + Core-Satellite Multi-Horizon Alpha + Conformal Guard[/green]",
        border_style="cyan",
    ))

    # =========================================================================
    # PHASE 0: Library Imports (Immediate progress bar while PyTorch loads)
    # =========================================================================
    with _make_progress() as prog:
        t0 = prog.add_task("[cyan]Loading Core Libraries (NumPy/Pandas)...", total=4)
        import numpy as np
        import pandas as pd
        prog.update(t0, advance=1, description="[cyan]Loading PyTorch (may take ~2-3 min on cold cache)...")
        import torch
        prog.update(t0, advance=1, description="[cyan]Loading Stable-Baselines3...")
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.vec_env import DummyVecEnv
        prog.update(t0, advance=1, description="[cyan]Loading MARS-Fusion Modules...")
        from src.config import CostConfig, EnvConfig
        from src.data import load_panel
        from src.fusion_model import FusionConfig, MarsMetaEnv, make_fusion_policy
        from src.gpu_utils import setup_safe_gpu
        from src.margin_env import MarginTradingEnv, run_episode
        from src.metrics import evaluate_metrics
        from src.twin import DigitalTwin
        prog.update(t0, advance=1, description="[green]✓ All Libraries Loaded")

    # =========================================================================
    # PHASE 1: GPU Setup & Loading All 3 Datasets
    # =========================================================================
    console.print("\n[bold yellow]PHASE 1: Safe GPU Verification & Loading All 3 Datasets[/bold yellow]")
    with _make_progress() as prog:
        t1 = prog.add_task("[cyan]Initializing Safe GPU...", total=4)
        setup_safe_gpu("auto", max_mem_fraction=0.25)
        prog.update(t1, advance=1, description="[cyan]Loading Dataset 1 (28 DJIA)...")
        p1 = load_panel(str(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"))
        d1_df = pd.read_csv(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv")
        d1_df["date"] = pd.to_datetime(d1_df["date"])
        hi1 = d1_df.pivot(index="date", columns="tic", values="high").sort_index()[p1.tickers].values
        lo1 = d1_df.pivot(index="date", columns="tic", values="low").sort_index()[p1.tickers].values

        prog.update(t1, advance=1, description="[cyan]Loading Dataset 2 (Top 30 Liquid)...")
        p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
        d2_df = pd.read_csv(ROOT / "data/top30_liquid.csv")
        d2_df["date"] = pd.to_datetime(d2_df["date"])
        hi2 = d2_df.pivot(index="date", columns="tic", values="high").sort_index()[p2.tickers].values
        lo2 = d2_df.pivot(index="date", columns="tic", values="low").sort_index()[p2.tickers].values

        prog.update(t1, advance=1, description="[cyan]Loading Dataset 3 (Real-Time Extended 2023-2026)...")
        p3 = load_panel(str(ROOT / "data/top30_realtime_extended.csv"))
        prog.update(t1, advance=1, description="[green]✓ All 3 Datasets Ready")

    d3_fwd_start = int(np.searchsorted(p3.dates, np.datetime64("2023-05-31"), side="left"))
    d3_rng = (d3_fwd_start, p3.T)
    console.print(f"  [green]✓ Dataset 1 (28 DJIA):[/green] {p1.T} days | Train={p1.split_range('train')}, Val={p1.split_range('val')}, Test={p1.split_range('test')}")
    console.print(f"  [green]✓ Dataset 2 (Top 30):[/green]  {p2.T} days | Train={p2.split_range('train')}, Val={p2.split_range('val')}, Test={p2.split_range('test')}")
    console.print(f"  [green]✓ Dataset 3 (Live):[/green]    {p3.T} days | Unseen Forward={d3_rng} ({p3.dates[d3_fwd_start]} -> {p3.dates[-1]})")

    fcfg = FusionConfig()
    c_paper = CostConfig(slippage=0.0, borrow_fee_annual=0.0, loan_rate_annual=0.0)
    c_real = CostConfig()
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")

    ckpt_dir = ROOT / "models/fusion"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_paths = [ckpt_dir / f"mars_fusion_s{s}.zip" for s in args.seeds]

    # =========================================================================
    # PHASE 2: Multi-Seed Joint Multi-Universe PPO + CMDP Dual Ascent Training
    # =========================================================================
    if not args.eval_only:
        console.print("\n[bold yellow]PHASE 2: Multi-Seed Joint CMDP RL Training (Stress Digital Twins + Val Selection)[/bold yellow]")
        n_twins = 6
        with _make_progress() as prog:
            t2 = prog.add_task("[cyan]Generating Regime-Switching Digital Twin Crash Paths...", total=n_twins * 2)
            dt1 = DigitalTwin(p1, p1.split_range("train"), hi1, lo1)
            twins1 = []
            for i in range(n_twins):
                twins1.append(dt1.generate(1200, seed=1000 + i, stress=(i % 2 == 1)))
                prog.update(t2, advance=1)
            dt2 = DigitalTwin(p2, p2.split_range("train"), hi2, lo2)
            twins2 = []
            for i in range(n_twins):
                twins2.append(dt2.generate(1200, seed=2000 + i, stress=(i % 2 == 1)))
                prog.update(t2, advance=1, description="[green]✓ Digital Twins Ready" if i == n_twins - 1 else "[cyan]Generating Digital Twins...")

        datasets_train = [
            (p1, p1.split_range("train"), twins1),
            (p2, p2.split_range("train"), twins2),
        ]

        class FusionDualAndProgress(BaseCallback):
            def __init__(self, prog, task_id):
                super().__init__()
                self.prog = prog
                self.task_id = task_id
                self.mc, self.dd = [], []

            def _on_step(self) -> bool:
                self.prog.update(self.task_id, advance=self.training_env.num_envs)
                for info in self.locals.get("infos", []):
                    self.mc.append(info.get("margin_call", 0.0))
                    self.dd.append(info.get("dd_excess", 0.0))
                return True

            def _on_rollout_end(self):
                if not self.mc:
                    return
                envs = [e.unwrapped for e in self.training_env.envs]
                m, d = envs[0].get_mu()
                m = float(np.clip(m + 200.0 * (np.mean(self.mc) - 0.001) * 0.01, 0.0, 5.0))
                d = float(np.clip(d + 10.0 * (np.mean(self.dd) - 0.01) * 0.1, 0.0, 2.5))
                for e in envs:
                    e.set_mu(m, d)
                self.mc.clear()
                self.dd.clear()

        torch.set_num_threads(4)
        for s, ckpt_path in zip(args.seeds, ckpt_paths):
            venv = DummyVecEnv([lambda i=i, s=s: MarsMetaEnv(datasets_train, cost=c_real, fcfg=fcfg, twin_prob=0.35, seed=s * 100 + i) for i in range(4)])
            model = PPO(
                "MlpPolicy",
                venv,
                n_steps=1024,
                batch_size=128,
                n_epochs=8,
                learning_rate=2.0e-4,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.004,
                policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.6),
                seed=s,
                verbose=0,
                device="cpu",
            )

            best_val_score = -1e9
            best_step = 0
            done = 0
            t_start = time.time()

            with _make_progress() as rl_prog:
                t_rl = rl_prog.add_task(f"[bold green]Training MARS-Fusion Seed {s}...", total=args.steps)
                cb = FusionDualAndProgress(rl_prog, t_rl)
                while done < args.steps:
                    n = min(args.chunk, args.steps - done)
                    model.learn(n, callback=cb, reset_num_timesteps=False)
                    done += n

                    m1 = evaluate_metrics(run_episode(MarginTradingEnv(p1, c_real, eval_cfg, p1.split_range("val")), make_fusion_policy(model, p1, fcfg)))
                    m2 = evaluate_metrics(run_episode(MarginTradingEnv(p2, c_real, eval_cfg, p2.split_range("val")), make_fusion_policy(model, p2, fcfg)))
                    dd_pen = 1.2 * max(0.0, max(-m1["max_drawdown"], -m2["max_drawdown"]) - 0.20)
                    val_score = (
                        0.40 * (m1["sharpe"] + m2["sharpe"])
                        + 0.35 * (m1["calmar"] + m2["calmar"])
                        + 0.20 * (m1["sortino"] + m2["sortino"])
                        + 0.015 * (m1["ann_return"] + m2["ann_return"]) * 100.0
                        - dd_pen
                    )
                    if m1["margin_calls"] + m2["margin_calls"] > 0:
                        val_score -= 10.0

                    is_best = val_score > best_val_score
                    if is_best:
                        best_val_score = val_score
                        best_step = done
                        model.save(str(ckpt_path))
                        badge = "[bold green]⭐ NEW BEST[/bold green]"
                    else:
                        badge = "[dim](Eval)[/dim]"

                    console.print(
                        f"  [Seed {s} | Step {done:5d}/{args.steps}] "
                        f"D1-Val SR={m1['sharpe']:.3f} MDD={m1['max_drawdown']*100:.1f}% | "
                        f"D2-Val SR={m2['sharpe']:.3f} MDD={m2['max_drawdown']*100:.1f}% | "
                        f"Score={val_score:.3f} {badge}"
                    )
            console.print(f"  [green]✓ Seed {s} complete in {time.time() - t_start:.1f}s (Best Step {best_step} -> {ckpt_path.name})[/green]")

    ensemble_models = [PPO.load(str(p), device="cpu") for p in ckpt_paths]

    # =========================================================================
    # PHASE 3: Comprehensive Evaluation Across All 3 Datasets & Cost Stress
    # =========================================================================
    console.print("\n[bold yellow]PHASE 3: Comprehensive 3-Dataset & Cost-Stress Evaluation vs Base Paper[/bold yellow]")

    def pol_ew(lev=1.0):
        return lambda _o, env: ("w", (np.ones(env.N) / env.N) * lev)

    eval_jobs = [
        ("Dataset 1 (28 DJIA)", p1, p1.split_range("test"), "Test", "Base Paper: EW 1x", pol_ew(1.0)),
        ("Dataset 1 (28 DJIA)", p1, p1.split_range("test"), "Test", "Base Paper: EW 2x", pol_ew(2.0)),
        ("Dataset 1 (28 DJIA)", p1, p1.split_range("val"), "Val", "OUR: MARS-Fusion Ens", make_fusion_policy(ensemble_models, p1, fcfg)),
        ("Dataset 1 (28 DJIA)", p1, p1.split_range("test"), "Test", "OUR: MARS-Fusion Ens", make_fusion_policy(ensemble_models, p1, fcfg)),
        ("Dataset 2 (Top 30)", p2, p2.split_range("test"), "Test", "Base Paper: EW 1x", pol_ew(1.0)),
        ("Dataset 2 (Top 30)", p2, p2.split_range("test"), "Test", "Base Paper: EW 2x", pol_ew(2.0)),
        ("Dataset 2 (Top 30)", p2, p2.split_range("train"), "Train", "OUR: MARS-Fusion Ens", make_fusion_policy(ensemble_models, p2, fcfg)),
        ("Dataset 2 (Top 30)", p2, p2.split_range("val"), "Val", "OUR: MARS-Fusion Ens", make_fusion_policy(ensemble_models, p2, fcfg)),
        ("Dataset 2 (Top 30)", p2, p2.split_range("test"), "Test", "OUR: MARS-Fusion Ens", make_fusion_policy(ensemble_models, p2, fcfg)),
        ("Dataset 3 (Live 23-26)", p3, d3_rng, "Live", "Base Paper: EW 1x", pol_ew(1.0)),
        ("Dataset 3 (Live 23-26)", p3, d3_rng, "Live", "Base Paper: EW 2x", pol_ew(2.0)),
        ("Dataset 3 (Live 23-26)", p3, d3_rng, "Live", "OUR: MARS-Fusion Ens", make_fusion_policy(ensemble_models, p3, fcfg)),
    ]

    results = []
    with _make_progress() as prog:
        t3 = prog.add_task("[cyan]Running Backtests across All 3 Datasets & Cost Regimes...", total=len(eval_jobs) * 2)
        for cname, cost in [("Paper 0.1%", c_paper), ("Realistic 1x", c_real)]:
            for dname, panel, rng, split_lbl, mname, pol in eval_jobs:
                df = run_episode(MarginTradingEnv(panel, cost, eval_cfg, rng), pol)
                m = evaluate_metrics(df)
                results.append({
                    "Dataset": dname,
                    "Cost": cname,
                    "Model": mname,
                    "Split": split_lbl,
                    "AccRet%": f"{m['acc_return']*100:+.1f}%",
                    "AnnRet%": f"{m['ann_return']*100:.2f}%",
                    "Vol%": f"{m['ann_vol']*100:.2f}%",
                    "Sharpe": f"{m['sharpe']:.3f}",
                    "Sortino": f"{m['sortino']:.3f}",
                    "MaxDD%": f"{m['max_drawdown']*100:.2f}%",
                    "Calmar": f"{m['calmar']:.3f}",
                    "Gross": f"{m['avg_gross']:.2f}x",
                    "Turn": f"{m['avg_turnover']:.3f}",
                    "Calls": str(int(m["margin_calls"])),
                    "Verdict": m["verdict"],
                })
                prog.update(t3, advance=1)

    res_table = Table(
        title="MARS-FUSION RL ENSEMBLE vs BASE PAPER BENCHMARKS (ALL 3 DATASETS)",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=False,
    )
    for col, just in [
        ("Dataset", "left"), ("Cost", "left"), ("Model", "left"), ("Split", "center"),
        ("AccRet%", "right"), ("AnnRet%", "right"), ("Vol%", "right"), ("Sharpe", "right"),
        ("Sortino", "right"), ("MaxDD%", "right"), ("Calmar", "right"), ("Gross", "right"),
        ("Turn", "right"), ("Calls", "center"), ("Verdict", "left"),
    ]:
        res_table.add_column(col, justify=just)

    for r in results:
        is_our = r["Model"].startswith("OUR:")
        style = "bold green" if is_our else "white"
        res_table.add_row(
            r["Dataset"], r["Cost"], r["Model"], r["Split"],
            r["AccRet%"], r["AnnRet%"], r["Vol%"], r["Sharpe"],
            r["Sortino"], r["MaxDD%"], r["Calmar"], r["Gross"],
            r["Turn"], r["Calls"], r["Verdict"],
            style=style,
        )
    console.print()
    console.print(res_table)

    # Cost stress check (1x, 2x, 3x) on Test/Live for OUR model
    stress_rows = []
    stress_jobs = [
        ("Dataset 1 (28 DJIA) Test", p1, p1.split_range("test")),
        ("Dataset 2 (Top 30) Test", p2, p2.split_range("test")),
        ("Dataset 3 (Live 23-26)", p3, d3_rng),
    ]
    with _make_progress() as prog:
        t4 = prog.add_task("[cyan]Running 1x / 2x / 3x Cost-Stress Resilience...", total=3 * len(stress_jobs))
        for mult in (1.0, 2.0, 3.0):
            sc = c_real.scaled(mult)
            for dname, panel, rng in stress_jobs:
                df = run_episode(MarginTradingEnv(panel, sc, eval_cfg, rng), make_fusion_policy(ensemble_models, panel, fcfg))
                m = evaluate_metrics(df)
                stress_rows.append({
                    "Dataset": dname,
                    "CostMult": f"{mult:.0f}x",
                    "AccRet%": f"{m['acc_return']*100:+.1f}%",
                    "AnnRet%": f"{m['ann_return']*100:.2f}%",
                    "Sharpe": f"{m['sharpe']:.3f}",
                    "MaxDD%": f"{m['max_drawdown']*100:.2f}%",
                    "Calls": str(int(m["margin_calls"])),
                })
                prog.update(t4, advance=1)

    stress_table = Table(
        title="COST STRESS RESILIENCE (1x / 2x / 3x INSTITUTIONAL COSTS)",
        box=box.ROUNDED,
        header_style="bold yellow",
    )
    for col, just in [
        ("Dataset", "left"), ("CostMult", "center"), ("AccRet%", "right"),
        ("AnnRet%", "right"), ("Sharpe", "right"), ("MaxDD%", "right"), ("Calls", "center"),
    ]:
        stress_table.add_column(col, justify=just)
    for sr in stress_rows:
        stress_table.add_row(
            sr["Dataset"], sr["CostMult"], sr["AccRet%"], sr["AnnRet%"],
            sr["Sharpe"], sr["MaxDD%"], sr["Calls"],
            style="green" if sr["Calls"] == "0" else "red",
        )
    console.print()
    console.print(stress_table)
    console.print(Panel.fit(
        f"[bold green]✓ ALL TRAINING, TESTING & 3-DATASET BENCHMARKS COMPLETE in {time.time() - t_pipeline_start:.1f}s[/bold green]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
